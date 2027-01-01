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

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <windows.h>
#include <malloc.h>
#else
#include <sys/sysinfo.h>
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
#include "optc/disk_kv_dma.hpp"
#include "optc/nemochonk_fast_loader.hpp"
#include "optc/paged_kv_pool.hpp"
#include "optc/radix_prefix_pool.hpp"
#include "optc/runner_factory.hpp"
#include "optc/session_sam.hpp"
#include "optc/thinkingless.hpp"
#include "optc/tier_c_codesign.hpp"
#include "optc/tokenizer.hpp"
#include "optc/vmm_kv_arena.hpp"
#include "optc/fsm_gpu_runtime.hpp"
#include "optc/hydra_drafter_runtime.hpp"
#include "optc/l2_persist_window.hpp"

#include "nemochonk_launchers.hpp"
#include "nemochonk_batch_launchers.hpp"

// PR #64 Nano Ops internal extern launchers (implemented in `nemochonk_ops_kernels.cu`;
// declared here to preserve strict file ownership of `nemochonk_launchers.hpp`).
namespace optc::nemo_launch {
extern void launch_vb1_embed_to_bf16(
    const VocabBlockV1Handle* vb1, const int32_t* tok_ids, __nv_bfloat16* y_out,
    int T, cudaStream_t stream);
extern void wide_residual_write_then_read_rmsnorm_had(
    const float* streams_in, float* streams_out, const __half* update,
    const float* write_logit, const float* retention_logit,
    const float* read_logit, const float* rmsnorm_weight, __half* out,
    const __half* had_suh_a, __half* out_a_had,
    int T, int H, float max_forget, float eps, const __half* update_add,
    cudaStream_t stream,
    __nv_bfloat16* tap_out, const float* tap_read_logit, int tap_slot, int tap_n_taps);
extern void launch_set_t1_inputs(
    int32_t* d_tok_in, int32_t* d_pos_ids,
    SampleParamsDevice* d_sp, int32_t* d_use_pen,
    int32_t in_tok, int32_t pos,
    SampleParamsDevice sp_val, int32_t use_pen,
    cudaStream_t stream);
extern void launch_unpack_sam_inputs(
    const int32_t* mapped_toks, const int32_t* mapped_poss,
    int32_t* d_tok_in, int32_t* d_pos_ids,
    SampleParamsDevice* d_sp, int32_t* d_use_pen,
    SampleParamsDevice sp_val, int32_t use_pen,
    int count, cudaStream_t stream);
} // namespace optc::nemo_launch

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
        if (!v || !*v) return 4096; // Auto-shrinks to 2048/1024/512 in compute_arena_need when VRAM is tight!
        const int parsed = std::atoi(v);
        if (parsed < 32) return 32;
        if (parsed > 4096) return 4096;
        return parsed;
    }();
    return val;
}

inline int optc_nemo_mxfp4_prefill_mode() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_MXFP4_PREFILL_MODE");
        if (!v || !*v) return 0; // 0 = 1-Term MXFP4 (823 TF), 1 = 2-Term Residual, 2 = W4A8 (FP8xFP4)
        if (v[0] == '1' || v[0] == 'r' || v[0] == 'R') return 1;
        if (v[0] == '2' || v[0] == 'w' || v[0] == 'W' || v[0] == 'f' || v[0] == 'F') return 2;
        return 0;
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

inline bool optc_nemo_hydra_overlap() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_HYDRA_OVERLAP", true);
    return enabled;
}

// PR #64 Paired A/B Env Flags (ALL strictly TVD=0, defaulting to 1)
inline bool optc_nemo_hydra_vb1() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_HYDRA_VB1", true);
    return enabled;
}

inline bool optc_nemo_n5_outgraph() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N5_OUTGRAPH", true);
    return enabled;
}

inline bool optc_nemo_n1_batch_ffn() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N1_BATCH_FFN", true);
    return enabled;
}

inline bool optc_nemo_fuse_wr_had() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_FUSE_WR_HAD", true);
    return enabled;
}

inline int optc_nemo_hydra_copy_window() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_HYDRA_COPY_WINDOW");
        if (!v || !*v) return 512;
        const int parsed = std::atoi(v);
        if (parsed < 32) return 32;
        if (parsed > 4096) return 4096;
        return parsed;
    }();
    return val;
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

// Wave N6: Tri-state DSA Graph If control (`-1`=auto: OFF when !cold_kv && stride<=1, ON otherwise; `0`=OFF, `1`=ON)
inline int optc_nemo_dsa_graph_if_mode() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_DSA_GRAPH_IF");
        if (!v || !*v) return -1;
        if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
            std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
            return 0;
        }
        return 1;
    }();
    return val;
}

// Wave N6-2: Zero-VRAM MoE W2 prefill mode (`2`=L2-hot tile-windowed `can_win_pq` in existing 24 MiB ws —
// Wave N6 Iter 1 silicon winner +5.22% PP / -93 ms / GREEDY_EQ=True -> default ON!; `-1`/`0`/`1` overridable).
inline int optc_nemo_exl3_w2_prefill_mode() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_EXL3_W2_PREFILL_MODE");
        if (!v || !*v) return 2;
        const int parsed = std::atoi(v);
        if (parsed == -1 || parsed == 0 || parsed == 1 || parsed == 2) return parsed;
        return 2;
    }();
    return val;
}

// Wave N6-6a: Allow SAM T=33..64 to use PrefillMode::AUTO (batched INT8-TC / decode_t64, matching prefill
// precision) instead of unbatched FP16_TC fallback (+1.89% SAM / +0.46% PP / GREEDY_EQ=True -> default ON;
// set `OPTC_NANO_SAM_T64_I8TC=0` for strict FP16_TC SAM verify parity vs T=1 decode).
inline bool optc_nemo_sam_t64_i8tc() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_SAM_T64_I8TC", true);
    return enabled;
}

// Wave N6-6b: O(1) Long-Context DFlash-2 Layer-4 Sparse Attention (`SWA-2048 U Layer-36 QSA Top-2048`,
// eliminates 268.4 MB full-64K BF16 KV read, diff_bits=0 at <=2K; Wave N6 Iter 2 silicon winner
// +2.78% / -145 us/r @ 65K Decode, 0.00% tax @ 1K, GREEDY_EQ=True -> default ON, overridable via =0!).
inline bool optc_nemo_dflash_l4_sparse() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_DFLASH_L4_SPARSE", true);
    return enabled;
}

// ============================================================================
// Wave N7 Cold Prefill + Cold-KV Row-Major `layer_prefill` Env Toggles
// (Every lever independently toggleable for paired A/B benchmarking on 5090!)
// ============================================================================
// N7-1a: Fused Block-128 INT8 MoE W1 -> W2 prefill (0 B extra VRAM, 2x less W1->W2 HBM traffic,
// 32x finer INT8 quant precision than Wave N6, 0 atomicMax, 0 quant_tile_win, single W2 launch!)
inline bool optc_nemo_n7_moe_blk128_i8() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N7_MOE_BLK128_I8", false);
    return enabled;
}

// Wave N7-BM128: Pure INT8-TC BM=128 MoE W1 -> W2 prefill (1.67x fewer tiles at T=4096, 0-bit exact INT8 -> default ON!)
inline bool optc_nemo_n7_moe_i8tc_bm128() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N7_MOE_I8TC_BM128", true);
    return enabled;
}

// N7-1b: Optional BM=128 hot-expert W1 dedup inside N7-1 (default OFF -> paired A/B toggle!)
inline bool optc_nemo_n7_moe_w1_bm128() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N7_MOE_W1_BM128", false);
    return enabled;
}

// N7-2: 2-Stage cp.async BK=32 K8V8 Flash-MQA prefill (VRAM & Cold-KV layer_prefill; verified cos=1.0000000 vs FP64 CPU!)
inline bool optc_nemo_n7_mqa_prefill_v2() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N7_MQA_PREFILL_V2", true);
    return enabled;
}

// N7-3a: 2-Stage cp.async BQ=64, BK=32 FP8 DSA scorer (opt-in; paired 5090 A/B showed -0.6% & eq=False)
inline bool optc_nemo_n7_dsa_score_bq64() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N7_DSA_SCORE_BQ64", false);
    return enabled;
}

// N7-3b: Optional FP16 DSA prefill score buffer + 16-bit 3-CTA/SM radix top-k (2x less score HBM & 2x batch_pf;
// default OFF for strict 0-bit FP32 parity -> toggle =1 for paired A/B!)
inline bool optc_nemo_n7_dsa_fp16_scores() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N7_DSA_FP16_SCORES", false);
    return enabled;
}

// N7-4 (+ E2c): 3-Stage cp.async FP16-TC prefill GEMMs for Router (bit0=1), GDP beta+decay (bit1=2), DSA triple (bit2=4)!
// Env `OPTC_NANO_N7_SMALL_PROJ_PF`: 0/false/no/off = OFF rollback, 1/true/yes/on = all 7, or explicit bitmask 2..7 (default 7).
inline int optc_nemo_n7_small_proj_pf_mask() noexcept {
    static const int mask = []() -> int {
        const char* v = std::getenv("OPTC_NANO_N7_SMALL_PROJ_PF");
        if (!v || !*v) return 7;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
            std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
            return 0;
        }
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
            std::strcmp(v, "yes") == 0 || std::strcmp(v, "YES") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0) {
            return 7;
        }
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0') return 7;
        if (parsed <= 0) return 0;
        if (parsed == 1) return 7;
        return static_cast<int>(parsed) & 7;
    }();
    return mask;
}

// N7-5a: 0-bit exact DFlash-2 dead-ring-overwrite pruning during multi-chunk prefill!
inline bool optc_nemo_n7_dflash_prune_prefill() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N7_DFLASH_PRUNE_PREFILL", true);
    return enabled;
}

// N7-5b: 0-bit exact narrow-N (N<=1536, e.g. latent_down) BM=64 dense EXL3 prefill (192 CTAs vs 96!)
inline bool optc_nemo_n7_exl3_narrow_bm64() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N7_EXL3_NARROW_BM64", true);
    return enabled;
}

// N7-6a: Tri-state Cold-KV Row-Major `layer_prefill` override (`-1`=auto default, `0`=OFF, `1`=ON)
inline int optc_nemo_layer_prefill_mode() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_LAYER_PREFILL");
        if (!v || !*v) return -1;
        if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
            std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
            return 0;
        }
        return 1;
    }();
    return val;
}

// N7-6b: Opt-in Cold-KV `layer_prefill` BF16 host residual staging (`0`=strict FP32 default,
// `1`=explicit opt-in BF16 for 2x less host RAM & 2x less PCIe D2H/H2D!)
inline int optc_nemo_layer_prefill_res_bf16_mode() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_NANO_LAYER_PREFILL_RES_BF16");
        if (!v || !*v) return 0;
        if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
            std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
            return 0;
        }
        return 1;
    }();
    return val;
}

inline int optc_nemo_kv_retrieve_stride() noexcept {
    static const int val = []() -> int {
        const char* v = std::getenv("OPTC_KV_RETRIEVE_STRIDE");
        if (!v || !*v) return 1;
        const int parsed = std::atoi(v);
        return (parsed > 1) ? parsed : 1;
    }();
    return val;
}

inline float optc_nemo_cold_kv_residency_base_scale() noexcept {
    static const float val = []() -> float {
        const char* v = std::getenv("OPTC_COLD_KV_BASE_SCALE");
        if (!v || !*v) return 0.05f;
        const float parsed = std::strtof(v, nullptr);
        return (parsed >= 0.0f && parsed <= 2.0f) ? parsed : 0.05f;
    }();
    return val;
}

inline void* nemo_alloc_aligned(size_t bytes, size_t align = 64) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    void* p = _aligned_malloc(bytes, align);
    if (!p) throw std::bad_alloc();
    return p;
#else
    const size_t sz = (bytes + align - 1) & ~(align - 1);
    void* p = std::aligned_alloc(align, sz);
    if (!p) throw std::bad_alloc();
    return p;
#endif
}

inline void nemo_free_aligned(void* p) noexcept {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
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

// Wave N8-P2: Disjoint main-stream phase scratch union (`GDP_2048 | QSA+DSA | dense_inter | dflash_ctx`)
// + intra-GDP `raw | ws` union (saves ~698 MiB @ T_max=4096 with ZERO `st_moe_` aliasing -> keeps `pf_chunk=4096`
// + `N7-BM128` alive on 512K K8V8!). Default ON (`1`), `=0` opt-out.
inline bool optc_nemo_n8_phase_scratch_union() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N8_PHASE_SCRATCH_UNION", true);
    return enabled;
}

// Wave N8-D4: Propagate coherent `d_active_T` (`d_tree_plan_->size`) into dense EXL3 decode + LM-head (`T in [2..16]`)
// to skip dead `t >= eff_T` rows in cooperative `had_128`, `A` loads, Cluster/FSK reductions & logit writes! Default ON (`1`), `=0` opt-out.
inline bool optc_nemo_n8_exl3_active_t() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N8_EXL3_ACTIVE_T", true);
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

// Wave N8-D1 (`OPTC_NANO_N8_DEDC_PROPAGATE`, default ON, `=0` opt-out):
// Propagates dynamic `d_tree_plan_->size` via zero-tax templated `HAS_ACTIVE_T` into Nano's hottest decode stages.
inline bool optc_nemo_n8_dedc_propagate() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_N8_DEDC_PROPAGATE", true);
    return enabled;
}

// Optional greedy-graph DEDC guard (`OPTC_DFLASH_TREE_DEDC_GREEDY`, default 1 preserving existing Nano baseline!).
inline bool optc_nemo_dflash_tree_dedc_greedy() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_DFLASH_TREE_DEDC_GREEDY", true);
    return enabled;
}

inline nemo_launch::DFlash2TreeDedcParamsPod optc_nemo_dflash_tree_dedc_params(
    int B_verify, bool is_greedy = false
) noexcept {
    nemo_launch::DFlash2TreeDedcParamsPod p{};
    if (!optc_nemo_env_flag("OPTC_DFLASH_TREE_DEDC", true) || B_verify <= 2) return p;
    if (is_greedy && !optc_nemo_dflash_tree_dedc_greedy()) return p;
    int32_t min_nodes = 3;
    {
        int32_t parsed = 0;
        if (optc::tier_c::detail::parse_env_int32_strict("OPTC_DFLASH_TREE_DEDC_MIN_NODES", parsed)) {
            min_nodes = parsed;
        }
    }
    if (min_nodes < 2) min_nodes = 2;
    if (min_nodes > B_verify) min_nodes = B_verify;
    float c0_ms = 2.1f;
    {
        float parsed = 0.0f;
        if (optc::tier_c::detail::parse_env_float_strict("OPTC_DFLASH_TREE_DEDC_C0_MS", parsed) && parsed > 0.0f) {
            c0_ms = parsed;
        }
    }
    float slope_ms = 0.24f;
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

inline bool optc_nemo_tree_geom_can_short(int S, int B_verify, int max_depth, int max_fanout) noexcept {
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

inline nemo_launch::MoeRouterPrunePod optc_nemo_moe_prune_from_env() noexcept {
    const auto cfg = optc::tier_c::moe_router_prune_config_from_env();
    nemo_launch::MoeRouterPrunePod p{};
    p.topp      = cfg.topp;
    p.min_rel_w = cfg.min_rel_w;
    p.min_k     = cfg.min_k;
    p.min_t     = cfg.min_t;
    return p;
}

inline bool optc_nemo_sticky_router_telemetry() noexcept {
    static const bool en = optc_nemo_env_flag("OPTC_STICKY_ROUTER_TELEMETRY", false);
    return en;
}

inline bool optc_nemo_sticky_router_telemetry_per_req() noexcept {
    static const bool en = optc_nemo_env_flag("OPTC_STICKY_ROUTER_TELEMETRY_PER_REQ", true);
    return en;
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

// Phase 4a ABI Parity Checks: `PagedKvDeviceView` <-> `nemo_batch::NemoBatchKvPoolDesc`
static_assert(std::is_trivially_copyable_v<PagedKvDeviceView>,
              "PagedKvDeviceView must be trivially copyable");
static_assert(std::is_trivially_copyable_v<nemo_batch::NemoBatchKvPoolDesc>,
              "NemoBatchKvPoolDesc must be trivially copyable");
static_assert(sizeof(PagedKvDeviceView) == sizeof(nemo_batch::NemoBatchKvPoolDesc),
              "PagedKvDeviceView and NemoBatchKvPoolDesc size mismatch");
static_assert(alignof(PagedKvDeviceView) == alignof(nemo_batch::NemoBatchKvPoolDesc),
              "PagedKvDeviceView and NemoBatchKvPoolDesc alignment mismatch");
static_assert(offsetof(PagedKvDeviceView, pool_base) == offsetof(nemo_batch::NemoBatchKvPoolDesc, pool_base));
static_assert(offsetof(PagedKvDeviceView, d_block_tables) == offsetof(nemo_batch::NemoBatchKvPoolDesc, d_block_tables));
static_assert(offsetof(PagedKvDeviceView, bt_stride) == offsetof(nemo_batch::NemoBatchKvPoolDesc, bt_stride));
static_assert(offsetof(PagedKvDeviceView, max_slots) == offsetof(nemo_batch::NemoBatchKvPoolDesc, max_slots));
static_assert(offsetof(PagedKvDeviceView, num_layers) == offsetof(nemo_batch::NemoBatchKvPoolDesc, num_layers));
static_assert(offsetof(PagedKvDeviceView, page_tokens) == offsetof(nemo_batch::NemoBatchKvPoolDesc, page_tokens));
static_assert(offsetof(PagedKvDeviceView, num_sub_tensors) == offsetof(nemo_batch::NemoBatchKvPoolDesc, num_sub_tensors));
static_assert(offsetof(PagedKvDeviceView, page_stride_bytes) == offsetof(nemo_batch::NemoBatchKvPoolDesc, page_stride_bytes));
static_assert(offsetof(PagedKvDeviceView, layer_stride_bytes) == offsetof(nemo_batch::NemoBatchKvPoolDesc, layer_stride_bytes));
static_assert(offsetof(PagedKvDeviceView, sub_offsets) == offsetof(nemo_batch::NemoBatchKvPoolDesc, sub_offsets));
static_assert(offsetof(PagedKvDeviceView, sub_bytes) == offsetof(nemo_batch::NemoBatchKvPoolDesc, sub_bytes));
static_assert(kNumBatchGraphBuckets == nemo_batch::kNemoBatchNumBuckets,
              "kNumBatchGraphBuckets must match kNemoBatchNumBuckets");
static_assert(kMaxBatchSlots == nemo_batch::kNemoBatchMaxSlots,
              "kMaxBatchSlots must match kNemoBatchMaxSlots");
static_assert(kKvPageTokens == nemo_batch::kNemoBatchKvPageTokens,
              "kKvPageTokens must match kNemoBatchKvPageTokens");

inline nemo_batch::NemoBatchKvPoolDesc to_nemo_kv_desc(const PagedKvDeviceView& v) noexcept {
    nemo_batch::NemoBatchKvPoolDesc d{};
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

inline size_t optc_nemo_cow_gdp_max_bytes() noexcept {
    static const size_t val = []() -> size_t {
        const size_t avail_ram = probe_host_avail_ram_bytes();
        const size_t ram_cap   = (avail_ram > 0ULL) ? (avail_ram / 4ULL) : (2ULL << 30);
        const char* v = std::getenv("OPTC_NANO_BATCH_COW_GDP_MB");
        if (v && *v) {
            const long long mb = std::strtoll(v, nullptr, 10);
            if (mb <= 0) return 0ULL;
            const size_t req_bytes = static_cast<size_t>(std::min<long long>(mb, 65536LL)) << 20;
            return std::min(req_bytes, ram_cap);
        }
        constexpr size_t kDefaultBytes = 1024ULL << 20; // 1024 MiB default, clamped <= 25% avail RAM
        return std::min(kDefaultBytes, ram_cap);
    }();
    return val;
}

inline bool optc_nemo_batch_enabled() noexcept {
    static const bool enabled =
        optc_nemo_env_flag("OPTC_NANO_BATCH", true) && !optc_nemo_env_flag("OPTC_NO_BATCH", false);
    return enabled;
}

inline bool optc_nemo_batch_no_graph() noexcept {
    static const bool disabled = optc_nemo_env_flag("OPTC_NANO_BATCH_NO_GRAPH", false);
    return disabled;
}

inline bool optc_nemo_batch_draft_graph() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_BATCH_DRAFT_GRAPH", true);
    return enabled;
}

inline bool optc_nemo_batch_spec_graph() noexcept {
    static const bool enabled = optc_nemo_env_flag("OPTC_NANO_BATCH_SPEC_GRAPH", true);
    return enabled;
}

// Async checkpoint H2D restore (`OPTC_NANO_Z8_ASYNC_RESTORE`, default ON; set =0/false/off/no to opt out):
// Offload warm prefix-snapshot / in-place-checkpoint H2D restore onto dedicated non-blocking DMA
// stream `st_snap_` with staged GPU event fences (`d_logits_` -> target state -> drafter rings).
inline bool optc_nemo_z8_async_restore() noexcept {
    static const bool enabled = optc::optc_env_bool_flag("OPTC_NANO_Z8_ASYNC_RESTORE", true);
    return enabled;
}

// Auto-mode batch-spec slot cap (`OPTC_NANO_BATCH_SPEC_AUTO_MAX_SLOTS`, default 1 = draining straggler
// K=7/T=8 active by default; set 4 or 8 — or OPTC_BATCH_SPEC=1 — to probe steady c=2..8 batch-spec).
inline int32_t optc_nemo_batch_spec_auto_max_slots() noexcept {
    static const int32_t val = []() -> int32_t {
        const char* v = std::getenv("OPTC_NANO_BATCH_SPEC_AUTO_MAX_SLOTS");
        if (!v) return 1;
        while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
        if (*v == '\0') return 1;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v) return 1;
        while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
        if (*end != '\0' || parsed < 1) return 1;
        return static_cast<int32_t>(std::min<long>(parsed, static_cast<long>(nemo_batch::kNemoBatchSpecMaxSlots)));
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
    FP16   = 0,
    K8V8   = 1,
    K4V4   = 2,
    DEFECT = 3,
    NVFP4  = 4,
    K6V4   = 5,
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

enum class WeightKind : uint8_t {
    EXL3  = 0,
    MXFP4 = 1,
    BF16  = 2,
};

struct Exl3LinearW {
    WeightKind            kind         = WeightKind::EXL3;
    const uint16_t*       trellis      = nullptr;
    const __half*         suh          = nullptr;
    const __half*         svh          = nullptr;
    const uint32_t*       mxfp4_q4     = nullptr;
    const uint8_t*        mxfp4_scales = nullptr;
    const __nv_bfloat16*  bf16_w       = nullptr;
    int K       = 0;
    int N       = 0;
    int bits_x2 = 0;

    bool is_exl3()  const noexcept { return kind == WeightKind::EXL3; }
    bool is_mxfp4() const noexcept { return kind == WeightKind::MXFP4; }
    bool is_bf16()  const noexcept { return kind == WeightKind::BF16; }
};

struct Exl3ExpertBankW {
    WeightKind      kind         = WeightKind::EXL3;
    const uint16_t* trellis      = nullptr; // [E, K/16, N/16, 8*bits_x2]
    const __half*   suh          = nullptr; // [E, K]
    const __half*   svh          = nullptr; // [E, N]
    const uint32_t* mxfp4_q4     = nullptr; // [E, N, K/8] packed E2M1
    const uint8_t*  mxfp4_scales = nullptr; // [E, N, K/32] UE8M0
    int E       = 0;
    int K       = 0;
    int N       = 0;
    int bits_x2 = 0;
    size_t trellis_expert_stride_u16 = 0;

    bool is_exl3()  const noexcept { return kind == WeightKind::EXL3; }
    bool is_mxfp4() const noexcept { return kind == WeightKind::MXFP4; }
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

    // Optional Zero-Tax Inline FP16 Rank-1 Thinkingless Steering vectors (nullptr when unused)
    const float* tl_o_a    = nullptr;
    const float* tl_o_b    = nullptr;
    const float* tl_gate_a = nullptr;
    const float* tl_gate_b = nullptr;
    const float* tl_res_a  = nullptr;
    const float* tl_res_b  = nullptr;

    bool has_tl_o()    const noexcept { return tl_o_a != nullptr && tl_o_b != nullptr; }
    bool has_tl_gate() const noexcept { return tl_gate_a != nullptr && tl_gate_b != nullptr; }
    bool has_tl_res()  const noexcept { return tl_res_a != nullptr && tl_res_b != nullptr; }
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
    uint8_t* K_pages_u4  = nullptr; // [P, 512, B_k] (K4V4=128, DEFECT=64, NVFP4=144, K6V4=192)
    uint8_t* V_pages_u4  = nullptr; // [P, 512, B_v] (K4V4=128, DEFECT=64, NVFP4=144, K6V4=128)
    float*   K_scales    = nullptr; // [P, 512] (K8V8, K4V4, DEFECT, NVFP4, K6V4)
    float*   V_scales    = nullptr; // [P, 512] (K8V8, K4V4, DEFECT, NVFP4, K6V4)
    __half*  K_idx_pages        = nullptr; // [P, 512, 128] FP16 (legacy fallback when OPTC_NANO_FP8_DSA=0)
    uint8_t* K_idx_pages_fp8    = nullptr; // [P, 512, 128] FP8 E4M3 (default OPTC_NANO_FP8_DSA=1)
    uint8_t* K_idx_scales_ue8m0 = nullptr; // [P, 512] UE8M0 (default OPTC_NANO_FP8_DSA=1)
    const __half2* defect_cb_k  = nullptr; // optional [128, 16] __half2 (NoPE DEFECT Mode 1 DKM1)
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

struct PinnedCowSlab {
    PinnedHostBuf buf;
    cudaEvent_t   ev = nullptr;

    PinnedCowSlab() = default;
    ~PinnedCowSlab() { reset(); }
    PinnedCowSlab(const PinnedCowSlab&) = delete;
    PinnedCowSlab& operator=(const PinnedCowSlab&) = delete;
    PinnedCowSlab(PinnedCowSlab&& o) noexcept : buf(std::move(o.buf)), ev(o.ev) {
        o.ev = nullptr;
    }
    PinnedCowSlab& operator=(PinnedCowSlab&& o) noexcept {
        if (this != &o) {
            reset();
            buf  = std::move(o.buf);
            ev   = o.ev;
            o.ev = nullptr;
        }
        return *this;
    }
    bool init(size_t nbytes) {
        reset();
        if (!buf.alloc(nbytes)) return false;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            buf.reset();
            ev = nullptr;
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }
    void sync_event() const noexcept {
        if (ev != nullptr) {
            (void)cudaEventSynchronize(ev);
        }
    }
    void reset() noexcept {
        if (ev != nullptr) {
            (void)cudaEventSynchronize(ev);
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
        buf.reset();
    }
};

struct BatchCowGdpEntry {
    uint64_t      block_hash = 0;
    int32_t       seq_len    = 0;
    uint64_t      lru_tick   = 0;
    uint32_t      hit_count  = 0;
    PinnedCowSlab slab;
};

struct NemoBatchSlotState {
    bool                                    active             = false;
    int32_t                                 slot_id            = -1;
    uint64_t                                req_id             = 0;
    int32_t                                 prompt_n           = 0;
    int32_t                                 cur_pos            = 0;
    int32_t                                 num_qsa_pages      = 0;
    uint64_t                                lease_id           = 0;
    int32_t                                 lease_reserved     = 0;
    int32_t                                 lease_materialized = 0;
    int32_t                                 hashed_blocks      = 0;
    int32_t                                 registered_blocks  = 0;
    uint64_t                                last_block_hash    = 0;
    float                                   tl_scale           = 0.0f;
    uint64_t                                steering_salt      = 0;
    nemo_batch::NemoBatchSampleParamsDevice sample_params{};
    bool                                    use_pen            = false;
    bool                                    pen_overflow       = false;
    std::map<int32_t, int32_t>              pen_counts;
    std::vector<int32_t>                    prompt_tokens;

    // Thinking answer-room wrap & loop detection state (matches solo `generate()`)
    bool                 use_think_wrap   = false;
    bool                 in_think         = false;
    bool                 wrap_triggered   = false;
    int32_t              max_gen          = 0;
    int32_t              gen_n            = 0;
    int32_t              think_budget     = 0;
    std::string          think_tail_text;
    std::vector<int32_t> think_gen_ids;
    std::vector<int32_t> pending_wrap_ids;
    size_t               pending_wrap_pos = 0;

    // PR #39 Batched Speculation (`c=2..8`) per-slot DFlash-2 KV slab state
    bool                 draft_kv_valid    = false;
    int8_t               draft_kv_slab_id  = -1; // [0..7] inside lazy `draft_kv_slab_`, or -1
    int32_t              draft_kv_pos_base = 0;
    int32_t              draft_kv_len      = 0;

    // Track D5 TVD=0 JSON Schema FSM (nullptr when response_format == Text -> 0% overhead)
    std::unique_ptr<JsonSchemaFsm> fsm;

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
        steering_salt      = 0;
        sample_params      = nemo_batch::NemoBatchSampleParamsDevice{};
        use_pen            = false;
        pen_overflow       = false;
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
        draft_kv_valid     = false;
        draft_kv_slab_id   = -1;
        draft_kv_pos_base  = 0;
        draft_kv_len       = 0;
    }
};

inline nemo_batch::NemoBatchKvMode to_nemo_batch_kv_mode(KvMode m) noexcept {
    if (m == KvMode::FP16) return nemo_batch::NEMO_KV_FP16;
    if (m == KvMode::K8V8) return nemo_batch::NEMO_KV_K8V8;
    return nemo_batch::NEMO_KV_K4V4;
}

struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    int                  prefix_len = 0;
    int32_t              greedy_next_tok = 0;
    bool                 has_greedy_next_tok = false;
    bool                 has_drafter = false;
    bool                 fp8_dsa = true;
    KvMode               kv_mode = KvMode::K8V8;
    uint64_t             steering_salt = 0ULL; // KV prefix namespace isolation salt (0 = unsteered)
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
    size_t               qsa_k_bytes_per_layer = 0;
    size_t               qsa_v_bytes_per_layer = 0;
    size_t               qsa_idx_bytes_per_layer = 0;

    // DFlash-2 ctx KV rings (when drafter attached):
    //   - SWA layers store full [Hkv, ring_cap, D]
    //   - FULL layers store compact [Hkv, min(prefix_len, ring_cap), D]
    std::vector<size_t>  off_dflash_k;
    std::vector<size_t>  off_dflash_v;
    std::vector<int>     dflash_saved_slots;
    std::vector<int32_t> dflash_l4_topk; // Wave N6-6b: optional 8 KiB Layer-36 top-K for round-0 prefix-hit recall
};

// O(1) In-Place VRAM Prefix Checkpoint (Phase 1 only: GDP recurrent state + logits + non-append-only
// DFlash-2 SWA rings). Leaves QSA KV + Indexer + append-only drafter KV untouched in VRAM so 256K-1M
// multi-turn sessions get instant warm prefix hits even when full host KV copy exceeds 1024 MiB!
struct InplacePrefixCheckpoint {
    bool                 valid = false;
    std::vector<int32_t> tokens;
    int                  prefix_len = 0;
    int32_t              greedy_next_tok = 0;
    bool                 has_greedy_next_tok = false;
    bool                 has_drafter = false;
    bool                 fp8_dsa = true;
    KvMode               kv_mode = KvMode::K8V8;
    uint64_t             steering_salt = 0ULL; // KV prefix namespace isolation salt (0 = unsteered)
    PinnedHostBuf        buf;
    size_t               off_last_logits = 0;
    std::vector<size_t>  off_gdp_S;
    std::vector<size_t>  off_gdp_conv;
    std::vector<size_t>  off_dflash_k;
    std::vector<size_t>  off_dflash_v;
    std::vector<int>     dflash_saved_slots;
    std::vector<int32_t> dflash_l4_topk; // Wave N6-6b: 8 KiB Layer-36 top-K for round-0 prefix-hit recall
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

        const RequestedKvMode req_kv = effective_requested_kv_mode(cfg_);
        if (req_kv == RequestedKvMode::Defect) {
            kv_mode_ = KvMode::DEFECT;
        } else if (req_kv == RequestedKvMode::Nvfp4) {
            kv_mode_ = KvMode::NVFP4;
        } else if (req_kv == RequestedKvMode::K6v4) {
            kv_mode_ = KvMode::K6V4;
        } else if (req_kv == RequestedKvMode::K4v4) {
            kv_mode_ = KvMode::K4V4;
        } else if (req_kv == RequestedKvMode::Fp16 || req_kv == RequestedKvMode::Bf16 ||
                   (req_kv == RequestedKvMode::Auto && cfg_.k8v8_only_explicit_off)) {
            kv_mode_ = KvMode::FP16;
        } else {
            kv_mode_ = KvMode::K8V8;
        }
        if (!cfg_.defect_kv_codebook_path.empty() && kv_mode_ != KvMode::DEFECT) {
            fprintf(stderr,
                    "[nemochonk] Warning: --defect-kv-codebook ignored because --kv-mode defect is not active.\n");
        }
        use_fp8_dsa_ = optc_nemo_fp8_dsa();
        use_vmm_kv_  = optc_nemo_env_flag("OPTC_VMM_KV", true);
        moe_w2_prefill_mode_ = optc_nemo_exl3_w2_prefill_mode();
        vocab_block_embed_ = cfg_.vocab_block_embed || optc_nemo_env_flag("OPTC_VOCAB_BLOCK", false);
        kv_retrieve_stride_ = (cfg_.kv_retrieve_stride > 1)
            ? cfg_.kv_retrieve_stride
            : optc_nemo_kv_retrieve_stride();
        const bool want_cold_prefetch = cfg_.cold_kv_prefetch || optc_nemo_env_flag("OPTC_COLD_KV_PREFETCH", false);
        const bool want_cold_kv       = cfg_.cold_kv_enabled || want_cold_prefetch;
        if (want_cold_kv && kv_mode_ != KvMode::K8V8 && kv_mode_ != KvMode::K4V4) {
            fprintf(stderr,
                    "[nemochonk] Warning: Cold-KV on Mistral 5 Nano requires K8V8 or K4V4 KV mode (use --kv-mode k8v8 or k4v4); disabling Cold-KV.\n");
        }
        cold_kv_enabled_ = want_cold_kv &&
            (kv_mode_ == KvMode::K8V8 || kv_mode_ == KvMode::K4V4);
        cold_kv_prefetch_ = cold_kv_enabled_ &&
            (want_cold_prefetch || optc_nemo_env_flag("OPTC_COLD_KV_PREFETCH", true));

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
            ? std::max(32, std::min(cfg_.prefill_chunk_override, 4096))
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

        moe_prune_cfg_ = optc_nemo_moe_prune_from_env();
#ifdef OPTC_SERVER_CONFIG_HAS_MOE_PRUNE
        if (cfg_.moe_topp_explicit || (cfg_.moe_topp > 0.0f && cfg_.moe_topp < 1.0f)) {
            moe_prune_cfg_.topp = cfg_.moe_topp;
        }
        if (cfg_.moe_min_rel_w_explicit || (cfg_.moe_min_rel_w > 0.0f && cfg_.moe_min_rel_w < 1.0f)) {
            moe_prune_cfg_.min_rel_w = cfg_.moe_min_rel_w;
        }
        if (cfg_.moe_min_k_explicit || cfg_.moe_min_k > 0) {
            moe_prune_cfg_.min_k = std::max(0, std::min(cfg_.moe_min_k, 64));
        }
        if (cfg_.moe_prune_min_t_explicit || cfg_.moe_prune_min_t != 2) {
            moe_prune_cfg_.min_t = std::max(1, std::min(cfg_.moe_prune_min_t, 64));
        }
#endif
        sticky_router_tel_enabled_ = optc_nemo_sticky_router_telemetry();
        sticky_router_tel_per_req_ = optc_nemo_sticky_router_telemetry_per_req();
        if (sticky_router_tel_enabled_) {
            OPTC_CK(cudaMalloc(&d_sticky_accum_, sizeof(nemo_launch::Exl3StickyRouterAccumPod)));
            OPTC_CK(cudaMemset(d_sticky_accum_, 0, sizeof(nemo_launch::Exl3StickyRouterAccumPod)));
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
        if (vocab_block_embed_ && tgt_contig && target_rd.has("embed_tokens.weight") &&
            (H_ % 64) == 0 && (H_ / 64) <= 64) {
            const auto& ee = target_rd.entry("embed_tokens.weight");
            if (ee.data_offset == tgt_fstart) {
                tgt_fstart = align_up(ee.data_offset + ee.nbytes, kOptcAlign);
            }
        }
        const uint64_t tgt_payload = (tgt_contig && tgt_fend > tgt_fstart) ? (tgt_fend - tgt_fstart) : 0ULL;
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
        if (optc_nemo_n5_outgraph()) {
            int low_prio = 0, high_prio = 0;
            if (cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio) == cudaSuccess && high_prio != low_prio) {
                OPTC_CK(cudaStreamCreateWithPriority(&st_main_,   cudaStreamNonBlocking, high_prio));
                OPTC_CK(cudaStreamCreateWithPriority(&st_moe_,    cudaStreamNonBlocking, high_prio));
                OPTC_CK(cudaStreamCreateWithPriority(&st_dsa_,    cudaStreamNonBlocking, high_prio));
                OPTC_CK(cudaStreamCreateWithPriority(&st_rtr_,    cudaStreamNonBlocking, high_prio));
                OPTC_CK(cudaStreamCreateWithPriority(&st_hydra_,  cudaStreamNonBlocking, high_prio));
            } else {
                OPTC_CK(cudaStreamCreateWithFlags(&st_main_,   cudaStreamNonBlocking));
                OPTC_CK(cudaStreamCreateWithFlags(&st_moe_,    cudaStreamNonBlocking));
                OPTC_CK(cudaStreamCreateWithFlags(&st_dsa_,    cudaStreamNonBlocking));
                OPTC_CK(cudaStreamCreateWithFlags(&st_rtr_,    cudaStreamNonBlocking));
                OPTC_CK(cudaStreamCreateWithFlags(&st_hydra_,  cudaStreamNonBlocking));
            }
            OPTC_CK(cudaStreamCreateWithFlags(&st_if_cap_, cudaStreamNonBlocking));
            OPTC_CK(cudaStreamCreateWithFlags(&st_snap_,   cudaStreamNonBlocking));
        } else {
            OPTC_CK(cudaStreamCreateWithFlags(&st_main_,   cudaStreamNonBlocking));
            OPTC_CK(cudaStreamCreateWithFlags(&st_moe_,    cudaStreamNonBlocking));
            OPTC_CK(cudaStreamCreateWithFlags(&st_dsa_,    cudaStreamNonBlocking));
            OPTC_CK(cudaStreamCreateWithFlags(&st_rtr_,    cudaStreamNonBlocking));
            OPTC_CK(cudaStreamCreateWithFlags(&st_if_cap_, cudaStreamNonBlocking));
            OPTC_CK(cudaStreamCreateWithFlags(&st_snap_,   cudaStreamNonBlocking));
            OPTC_CK(cudaStreamCreateWithFlags(&st_hydra_,  cudaStreamNonBlocking));
        }
        OPTC_CK(cudaEventCreateWithFlags(&ev_done_,          cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_fork_,          cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_join_,          cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_dsa_fork_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_dsa_read_done_, cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_dsa_join_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_rtr_fork_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_rtr_join_,      cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_fork_,   cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_commit_join_,   cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_start_,           cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_gdp_done_,        cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_snap_all_done_,        cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_restore_target_done_,  cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_restore_all_done_,     cudaEventDisableTiming));
        OPTC_CK(cudaEventCreateWithFlags(&ev_hydra_h0_done_,        cudaEventDisableTiming));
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
                load_drafter_weights(*draft_rd, d_drf_base, drf_fstart, static_cast<size_t>(drf_payload));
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
        nemo_launch::launch_n7_warmup_prefill_maxshared();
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
        const std::string d3b_tag =
            std::string(cold_kv_enabled_
                ? (cold_kv_tier3_active()
                    ? (cold_kv_prefetch_ ? " + ColdKV-v2(8tok,L-3/4,Tier3-NVMe)" : " + ColdKV-v2(8tok,Tier3-NVMe)")
                    : (cold_kv_prefetch_ ? " + ColdKV-v2(8tok,L-3/4)" : " + ColdKV-v2(8tok)"))
                : "") +
            ((kv_retrieve_stride_ > 1) ? (" + StrideKV(s=" + std::to_string(kv_retrieve_stride_) + ")") : "");
        info_.kv_label      = ((kv_mode_ == KvMode::DEFECT)
                                ? (std::string(d_defect_kv_cb_ != nullptr ? "DEFECT-544 DKM1 (2.13 BPE, 8L NoPE Sparse MQA " : "DEFECT-544 (2.13 BPE, 8L NoPE Sparse MQA ") + dsa_tag + " + 32L GDP P=3)")
                            : (kv_mode_ == KvMode::NVFP4)
                                ? (std::string("NVFP4 block-16 (8L NoPE Sparse MQA ") + dsa_tag + " + 32L GDP P=3)")
                            : (kv_mode_ == KvMode::K6V4)
                                ? (std::string("K6V4 asymmetric 6bK/4bV (8L NoPE Sparse MQA ") + dsa_tag + " + 32L GDP P=3)")
                            : (kv_mode_ == KvMode::K8V8)
                                ? (std::string("K8V8-only (8L NoPE Sparse MQA ") + dsa_tag + " + 32L GDP P=3)")
                            : (kv_mode_ == KvMode::K4V4)
                                ? (std::string("K4V4-only (8L NoPE Sparse MQA ") + dsa_tag + " + 32L GDP P=3)")
                                : (std::string("FP16 (8L NoPE Sparse MQA ") + dsa_tag + " + 32L GDP P=3)")) + d3b_tag;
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
            : (hydra_enabled_
                ? (hydra_.label() + (sam_enabled_ ? (" + SAM K=" + std::to_string(sam_max_k_)) : ""))
                : (sam_enabled_ ? ("SessionSam K=" + std::to_string(sam_max_k_)) : "OFF"));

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
            std::string defect_cb_tag;
            if (kv_mode_ == KvMode::DEFECT && defect_kv_cb_hash_ != 0ULL) {
                char hbuf[32];
                std::snprintf(hbuf, sizeof(hbuf), "_dkm1_%08x",
                              static_cast<uint32_t>(defect_kv_cb_hash_ & 0xFFFFFFFFu));
                defect_cb_tag = hbuf;
            }
            disk_kv_mode_ = std::string(
                                kv_mode_ == KvMode::DEFECT ? "defect"
                              : kv_mode_ == KvMode::NVFP4  ? "nvfp4"
                              : kv_mode_ == KvMode::K6V4   ? "k6v4"
                              : kv_mode_ == KvMode::K8V8   ? "k8v8"
                              : kv_mode_ == KvMode::K4V4   ? "k4v4"
                                                           : "fp16")
                          + defect_cb_tag
                          + (use_fp8_dsa_ ? "_fp8dsa" : "_fp16dsa")
                          + (drafter_enabled_ ? ("_df2_" + std::to_string(dflash_cfg_.n_layers) + "l") : "_nodf2");
            if (!cfg_.kv_cache_dir.empty()) {
                const uint64_t eff_gb = static_cast<uint64_t>(std::max<size_t>(1, cfg_.kv_cache_max_gb));
                disk_kv_cache_ = std::make_unique<DiskKvCache>(
                    std::filesystem::path(cfg_.kv_cache_dir), eff_gb * 1024ULL * 1024ULL * 1024ULL);
            }
        }

        // Phase 4a Continuous Batching (`c=2..64`) VMM Pools & Lazy GDP Slabs (0 B committed at boot!)
        max_cow_gdp_bytes_ = optc_nemo_cow_gdp_max_bytes();
        init_batch_resources();

        auto t_boot1 = std::chrono::steady_clock::now();
        boot_ms_ = std::chrono::duration<double, std::milli>(t_boot1 - t_boot0).count();

        // Opt-in Zero-Tax Inline FP16 Rank-1 Thinkingless Steering adapter (0 B when unused)
        if (!cfg_.thinkingless_path.empty()) {
            load_thinkingless_adapter_locked();
        }
        if (cfg_.mid_edit_heal_enabled) {
            std::fprintf(stderr,
                "[NEMOCHONK] Note: --mid-edit-heal is not yet wired for Mistral-5-Nano (GDP+Sparse-MQA parity path pending); "
                "using exact prefix cache.\n");
        }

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
            (kv_mode_ == KvMode::DEFECT ? (d_defect_kv_cb_ != nullptr ? "DEFECT-544(DKM1)" : "DEFECT-544")
             : kv_mode_ == KvMode::NVFP4 ? "NVFP4"
             : kv_mode_ == KvMode::K6V4  ? "K6V4"
             : kv_mode_ == KvMode::K8V8  ? "K8V8"
             : kv_mode_ == KvMode::K4V4  ? "K4V4"
                                         : "FP16"),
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
        sync_pending_restore_host_nothrow_locked();
        prefix_pool_.clear();
        disk_kv_dma_ring_.release();
        snap_pool_buf_.reset();
        snap_small_pool_buf_.reset();
        if (st_hydra_) (void)cudaStreamSynchronize(st_hydra_);
        if (st_main_) (void)cudaStreamSynchronize(st_main_);
        if (optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
        destroy_graphs();
        release_batch_spec_resources_locked();
        destroy_batch_scratch_locked();
        destroy_logprobs_scratch_locked();
        clear_cow_gdp_cache_and_pool_locked();
        qsa_kv_pool_.reset();
        state_slab_.reset();
        draft_kv_slab_.reset();
        cold_kv_.reset();
        batch_cold_kv_.reset();
        if (h_tl_batch_row_scales_pinned_) cudaFreeHost(h_tl_batch_row_scales_pinned_);
        if (d_tl_batch_row_scales_) cudaFree(d_tl_batch_row_scales_);
        if (d_tl_solo_scale_) cudaFree(d_tl_solo_scale_);
        if (d_tl_weights_buf_) cudaFree(d_tl_weights_buf_);
        if (st_hydra_) (void)cudaStreamSynchronize(st_hydra_);
        if (st_main_) (void)cudaStreamSynchronize(st_main_);
        qsa_vmm_.clear();
        if (h_mapped_io_) cudaFreeHost(h_mapped_io_);
        if (h_while_io_) cudaFreeHost(h_while_io_);
        if (h_spec_while_io_) cudaFreeHost(h_spec_while_io_);
        if (h_sam_stage_) cudaFreeHost(h_sam_stage_);
        if (d_sticky_accum_) cudaFree(d_sticky_accum_);
        if (ev_hydra_h0_done_) cudaEventDestroy(ev_hydra_h0_done_);
        if (ev_restore_all_done_) cudaEventDestroy(ev_restore_all_done_);
        if (ev_restore_target_done_) cudaEventDestroy(ev_restore_target_done_);
        if (ev_snap_all_done_) cudaEventDestroy(ev_snap_all_done_);
        if (ev_snap_gdp_done_) cudaEventDestroy(ev_snap_gdp_done_);
        if (ev_snap_start_) cudaEventDestroy(ev_snap_start_);
        if (ev_commit_join_) cudaEventDestroy(ev_commit_join_);
        if (ev_commit_fork_) cudaEventDestroy(ev_commit_fork_);
        if (ev_rtr_join_) cudaEventDestroy(ev_rtr_join_);
        if (ev_rtr_fork_) cudaEventDestroy(ev_rtr_fork_);
        if (ev_dsa_join_) cudaEventDestroy(ev_dsa_join_);
        if (ev_dsa_read_done_) cudaEventDestroy(ev_dsa_read_done_);
        if (ev_dsa_fork_) cudaEventDestroy(ev_dsa_fork_);
        if (ev_join_) cudaEventDestroy(ev_join_);
        if (ev_fork_) cudaEventDestroy(ev_fork_);
        if (ev_done_) cudaEventDestroy(ev_done_);
        if (st_hydra_) cudaStreamDestroy(st_hydra_);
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

    std::string router_telemetry_json_fragment() const {
        if (!sticky_router_tel_enabled_) return {};
        nemo_launch::Exl3StickyRouterAccumPod acc{};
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
            drafter_enabled_ ? "nemochonk_dflash2" : (hydra_enabled_ ? "hydra_eagle_archc_v1" : "none"),
            drafter_enabled_ ? (use_tree_dflash_ ? dflash_tree_verify_size_ : dflash_cfg_.block_size)
                             : (hydra_enabled_ ? hydra_.block_size() : 1),
            sam_enabled_ ? sam_max_k_ : 0,
            boot_ms_,
            vmm_kv_active_ ? "true" : "false",
            bayesian_spec_.config().bayesian_enabled ? "true" : "false",
            bayesian_spec_.config().sam_short_hit_enabled ? "true" : "false",
            disk_kv_cache_ ? "true" : "false");
        std::string out(buf);
        out += router_telemetry_json_fragment();
        return out;
    }

    std::string telemetry_extra_json() const override {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const double used_mib = static_cast<double>(tot_b - free_b) / 1048576.0;
        const double tot_mib  = static_cast<double>(tot_b) / 1048576.0;
        size_t vmm_res_b = 0, vmm_com_b = 0;
        vmm_kv_stats_bytes(vmm_res_b, vmm_com_b);
        const size_t batch_slab_com_b = state_slab_.is_valid() ? state_slab_.stats().committed_bytes : 0ULL;
        const size_t batch_kv_com_b   = qsa_kv_pool_.is_valid() ? qsa_kv_pool_.stats().committed_bytes : 0ULL;
        char buf[1280];
        std::snprintf(buf, sizeof(buf),
            "\"gpu_name\":\"%s\",\"kv_mode\":\"%s\",\"drafter_mode\":\"%s\",\"max_ctx\":%d,"
            "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,\"boot_ms\":%.1f,"
            "\"vmm_kv_active\":%s,\"vmm_kv_reserved_mib\":%.1f,\"vmm_kv_committed_mib\":%.1f,"
            "\"bayesian_spec_decisions\":%llu,\"bayesian_sam_short_rounds\":%llu,\"bayesian_sam_burst_rounds\":%llu,"
            "\"disk_kv_enabled\":%s,\"disk_kv_hits\":%llu,\"disk_kv_writes\":%llu,"
            "\"radix_prefix_nodes\":%zu,\"radix_prefix_ram_mib\":%.1f,\"cold_kv_tier3\":%s,"
            "\"layer_prefill_passes\":%d,\"layer_prefill_width\":%d,\"layer_prefill_readbacks\":%llu,"
            "\"batch_ready\":%s,\"batch_max_slots\":%d,\"batch_slab_vmm_mib\":%.1f,"
            "\"batch_kv_vmm_mib\":%.1f,\"batch_cow_gdp_mib\":%.1f",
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
            static_cast<unsigned long long>(disk_kv_writes_),
            prefix_pool_.node_count(),
            static_cast<double>(prefix_pool_.total_ram_bytes()) / 1048576.0,
            cold_kv_tier3_active() ? "true" : "false",
            last_layer_prefill_passes_,
            last_layer_prefill_width_,
            static_cast<unsigned long long>(last_layer_prefill_readbacks_),
            batch_ready_ ? "true" : "false",
            batch_max_slots_configured_,
            static_cast<double>(batch_slab_com_b) / 1048576.0,
            static_cast<double>(batch_kv_com_b) / 1048576.0,
            static_cast<double>(batch_cow_gdp_bytes_) / 1048576.0);
        std::string out(buf);
        out += router_telemetry_json_fragment();
        return out;
    }

    void clear_caches_and_reset_sampling() override {
        std::lock_guard<std::mutex> lk(mu_);
        sync_pending_snapshot_locked();
        prefix_pool_.clear();
        inplace_prefix_.valid = false;
        inplace_prefix_.tokens.clear();
        inplace_prefix_.buf.reset();
        live_tokens_.clear();
        live_valid_ = false;
        live_has_logits_ = false;
        live_has_next_tok_ = false;
        if (session_sam_) session_sam_->reset();
        bayesian_spec_.reset();
        clear_solo_promote_cancel();
        solo_promoted_pending_ = false;
        pending_solo_think_.reset();
        pending_solo_pen_counts_.clear();
        pending_solo_pen_overflow_ = false;
        if (!any_batch_slot_active_locked()) {
            reset_live_state_locked();
            OPTC_CK(cudaStreamSynchronize(st_main_));
            release_batch_spec_resources_locked();
            recycle_all_cow_gdp_cache_locked();
            if (state_slab_.is_valid()) {
                (void)state_slab_.trim_unused_tail();
            }
            if (qsa_kv_pool_.is_valid()) {
                qsa_kv_pool_.evict_all_prefix_cache();
                (void)qsa_kv_pool_.trim_unused_vmm_tail();
            }
            trim_qsa_kv_vmm_locked(nemo_launch::kKvPageSize);
            if (optc::l2::persist_window_enabled()) {
                optc::l2::reset_persisting_l2_and_limit();
            }
        } else {
            sync_hydra_h0_to_main_locked();
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
    }

    RunnerDiagnostics diagnostics() override {
        RunnerDiagnostics d{};
        d.k8v8_or_k4v4_only = (kv_mode_ != KvMode::FP16);
        d.leaked_bf16_snapshot_bytes = 0;
        return d;
    }

    void start_background_warmup() override {
        stop_background_warmup();
        if ((!sam_enabled_ && !hydra_enabled_) || !optc_nemo_sam_graphs_enabled() || max_ctx_ > 131072 || cold_kv_tier3_active()) return;
        bg_warmup_stop_.store(false, std::memory_order_relaxed);
        bg_warmup_thread_ = std::thread([this]() {
            if (cudaSetDevice(0) != cudaSuccess) return;
            const int raw_cap = std::max(
                sam_enabled_ ? (sam_max_k_ + 1) : 0,
                hydra_enabled_ ? hydra_.block_size() : 0);
            const int b_hi = (raw_cap > 0) ? choose_sam_bucket(std::min(raw_cap, nemo_launch::kMaxSamTokens)) : -1;
            const int warmup_cap = (b_hi >= 0) ? sam_bucket_size(b_hi) : 0;
            for (int b = 0; b < kNumSamBuckets; ++b) {
                if (sam_bucket_size(b) > warmup_cap) continue;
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
        const size_t cap = prefix_pool_.arena_capacity();
        for (size_t i = 1; i < cap; ++i) {
            const auto nid = static_cast<RadixPrefixPool<PrefixSnapshot>::NodeId>(i);
            PrefixSnapshot* snap = prefix_pool_.get_payload(nid);
            if (!snap || snap->prefix_len <= 0 || snap->tokens.empty() || !snap->buf.raw()) continue;
            const std::string pfx_hash = DiskKvCache::hash_tokens_hex(snap->tokens);
            const std::string fp = disk_kv_fp_for_salt(snap->steering_salt);
            std::error_code ec;
            const bool on_disk = snap->disk_persisted &&
                std::filesystem::exists(disk_kv_cache_->entry_path(fp, pfx_hash), ec);
            if (on_disk) {
                (void)prefix_pool_.set_disk_hash(nid, pfx_hash);
                ++flushed;
                continue;
            }
            if (persist_snapshot_to_disk_locked(*snap)) {
                (void)prefix_pool_.set_disk_hash(nid, pfx_hash);
                ++flushed;
            }
        }
        return flushed;
    }

    // Runner-locked elastic solo VRAM yielding (non-blocking try_lock).
    size_t yield_idle_vram_for_pressure(size_t target_reclaim_bytes) override {
        if (target_reclaim_bytes == 0 || !use_vmm_kv_ || qsa_vmm_.empty() || n_qsa_layers_ <= 0) {
            return 0;
        }
        std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
        if (!lk.owns_lock() || solo_promoted_pending_) {
            return 0; // Busy with active request or pending solo->batch promotion — never block or race!
        }
        sync_pending_snapshot_locked();
        sync_pending_restore_host_nothrow_locked();
        if (st_hydra_) (void)cudaStreamSynchronize(st_hydra_);
        if (st_main_)  (void)cudaStreamSynchronize(st_main_);
        if (st_moe_)   (void)cudaStreamSynchronize(st_moe_);
        if (st_dsa_)   (void)cudaStreamSynchronize(st_dsa_);
        if (st_snap_)  (void)cudaStreamSynchronize(st_snap_);

        size_t total_reclaimed = 0;
        size_t remaining = target_reclaim_bytes;
        auto reclaim_one = [&](VmmLazyKvArena& a) {
            if (remaining == 0 || !a.is_valid()) return;
            const size_t got = a.yield_to_reclaimed_bytes(0, remaining);
            total_reclaimed += got;
            remaining = (got >= remaining) ? 0 : (remaining - got);
        };
        for (int q = 0; q < n_qsa_layers_ && remaining > 0; ++q) {
            QsaVmmLayerArenas& va = qsa_vmm_[static_cast<size_t>(q)];
            reclaim_one(va.k_data);
            reclaim_one(va.v_data);
            reclaim_one(va.k_idx);
            reclaim_one(va.k_scales);
            reclaim_one(va.v_scales);
            reclaim_one(va.k_idx_scales);
        }
        if (total_reclaimed > 0) {
            vmm_committed_slots_     = 0;
            live_valid_              = false;
            live_tokens_.clear();
            live_has_logits_         = false;
            live_has_next_tok_       = false;
            inplace_prefix_.valid    = false;
            inplace_prefix_.tokens.clear();
            hydra_.invalidate_h0();
        }
        if (!any_batch_slot_active_locked() && optc::l2::persist_window_enabled()) {
            optc::l2::reset_persisting_l2_and_limit();
        }
        return total_reclaimed;
    }

    size_t warm_prefix_cache_from_disk() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!disk_kv_cache_) return 0;
        sync_pending_snapshot_locked();
        const size_t max_snap_ram = effective_prefix_snap_max_bytes();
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
            if (prefix_pool_.total_ram_bytes() + est_bytes > max_snap_ram) break;

            uint64_t tok_count = 0;
            uint32_t flags = 0;
            const DiskKvStatus st = disk_kv_cache_->get(
                disk_model_fp_, entry.prefix_hash_hex, disk_kv_mode_, payload, &tok_count, &flags);
            if (st != DiskKvStatus::kOk) continue;

            PrefixSnapshot snap{};
            if (!deserialize_prefix_snapshot_locked(payload, snap)) continue;
            const auto existing = prefix_pool_.match_longest(snap.tokens);
            if (existing.matched_payload_tokens == snap.tokens.size()) {
                const PrefixSnapshot* ep = prefix_pool_.get_payload(existing.deepest_with_payload_node);
                if (ep && ep->has_drafter == snap.has_drafter &&
                    ep->fp8_dsa == snap.fp8_dsa && ep->kv_mode == snap.kv_mode) {
                    continue;
                }
            }
            const size_t ram_b = snap.host_bytes;
            std::vector<int32_t> tok_copy = snap.tokens;
            const auto nid = prefix_pool_.insert(
                tok_copy, std::optional<PrefixSnapshot>(std::move(snap)),
                ram_b, /*vram_bytes=*/0, /*kv_page_id=*/-1, entry.prefix_hash_hex);
            if (nid != RadixPrefixPool<PrefixSnapshot>::kInvalidNode) {
                ++warmed;
            }
        }
        return warmed;
    }

private:
    static constexpr int kNumSamBuckets = 7; // Exact {4, 8, 16, 24, 32, 48, 64} verify buckets (SS-2)

    struct LocalGraphGuard {
        cudaGraph_t g = nullptr;
        ~LocalGraphGuard() noexcept {
            if (g != nullptr) {
                (void)cudaGraphDestroy(g);
                g = nullptr;
            }
        }
    };

    size_t kv_k_bytes_per_tok() const noexcept {
        switch (kv_mode_) {
            case KvMode::FP16:   return static_cast<size_t>(qsa_d_) * sizeof(__half);
            case KvMode::K8V8:   return static_cast<size_t>(qsa_d_) * sizeof(int8_t);
            case KvMode::DEFECT: return static_cast<size_t>(qsa_d_ / 4);
            case KvMode::NVFP4:  return static_cast<size_t>(qsa_d_ / 2 + qsa_d_ / 16); // 144 B/tok (D=256)
            case KvMode::K6V4:   return static_cast<size_t>((qsa_d_ * 3) / 4);        // 192 B/tok (D=256)
            case KvMode::K4V4:
            default:             return static_cast<size_t>(qsa_d_ / 2);              // 128 B/tok (D=256)
        }
    }

    size_t kv_v_bytes_per_tok() const noexcept {
        switch (kv_mode_) {
            case KvMode::FP16:   return static_cast<size_t>(qsa_d_) * sizeof(__half);
            case KvMode::K8V8:   return static_cast<size_t>(qsa_d_) * sizeof(int8_t);
            case KvMode::DEFECT: return static_cast<size_t>(qsa_d_ / 4);
            case KvMode::NVFP4:  return static_cast<size_t>(qsa_d_ / 2 + qsa_d_ / 16); // 144 B/tok (D=256)
            case KvMode::K6V4:
            case KvMode::K4V4:
            default:             return static_cast<size_t>(qsa_d_ / 2);              // 128 B/tok (D=256)
        }
    }

    size_t effective_prefix_snap_max_bytes() const noexcept {
        if (cfg_.prefix_ram_mb > 0) {
            return cfg_.prefix_ram_mb << 20;
        }
        return optc_nemo_prefix_snap_max_bytes();
    }

    nemo_launch::ColdKvTier3Params make_cold_kv_tier3_params() const {
        nemo_launch::ColdKvTier3Params p{};
        const bool has_dir  = !cfg_.cold_kv_spill_dir.empty();
        const bool has_ram  = (cfg_.cold_kv_ram_gb > 0.0);
        const bool has_nvme = (cfg_.cold_kv_nvme_gb > 0.0);
        p.enabled           = has_dir || has_ram || has_nvme;
        p.spill_dir         = has_dir ? cfg_.cold_kv_spill_dir.c_str() : nullptr;
        p.ram_budget_bytes  = has_ram  ? static_cast<size_t>(cfg_.cold_kv_ram_gb  * 1073741824.0) : 0ULL;
        p.nvme_budget_bytes = has_nvme ? static_cast<size_t>(cfg_.cold_kv_nvme_gb * 1073741824.0) : 0ULL;
        return p;
    }

    bool cold_kv_tier3_active() const noexcept {
        return cold_kv_enabled_ && (cold_kv_ != nullptr) &&
               nemo_launch::cold_kv_v2_tier3_enabled(cold_kv_.get());
    }

    bool batch_cold_kv_tier3_active() const noexcept {
        return cold_kv_enabled_ && (batch_cold_kv_ != nullptr) &&
               nemo_launch::cold_kv_v2_tier3_enabled(batch_cold_kv_.get());
    }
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
        if (rd.has(t_name)) {
            w.kind = WeightKind::EXL3;
            const OptcTensorEntry& te = rd.entry(t_name);
            w.bits_x2 = infer_exl3_bits_x2(te);
            w.trellis = queue_tensor<uint16_t>(rd, arena, jobs, t_name, false, contiguous_base, contiguous_fstart);
            w.suh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".suh", /*optional=*/true, contiguous_base, contiguous_fstart);
            w.svh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".svh", /*optional=*/true, contiguous_base, contiguous_fstart);
        } else if (rd.has(prefix + ".q4") && rd.has(prefix + ".scales")) {
            const OptcTensorEntry& eq = rd.entry(prefix + ".q4");
            const OptcTensorEntry& es = rd.entry(prefix + ".scales");
            const size_t exp_q = static_cast<size_t>(N) * static_cast<size_t>(K >> 1);
            const size_t exp_s = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
            if (eq.format != static_cast<uint8_t>(QuantFormat::MXFP4_UE8M0_G32) ||
                eq.nbytes != exp_q || es.nbytes != exp_s) {
                throw std::runtime_error("NemoChonkRunner: invalid MXFP4 format/nbytes for " + prefix);
            }
            w.kind         = WeightKind::MXFP4;
            w.mxfp4_q4     = queue_tensor<uint32_t>(rd, arena, jobs, prefix + ".q4", false, contiguous_base, contiguous_fstart);
            w.mxfp4_scales = queue_tensor<uint8_t>(rd, arena, jobs, prefix + ".scales", false, contiguous_base, contiguous_fstart);
            has_mxfp4_weights_ = true;
        } else if (rd.has(prefix + ".weight")) {
            const OptcTensorEntry& ew = rd.entry(prefix + ".weight");
            const size_t exp_w = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(__nv_bfloat16);
            if (ew.format != static_cast<uint8_t>(QuantFormat::BF16) || ew.nbytes != exp_w) {
                throw std::runtime_error("NemoChonkRunner: invalid BF16 format/nbytes for " + prefix);
            }
            w.kind   = WeightKind::BF16;
            w.bf16_w = queue_tensor<__nv_bfloat16>(rd, arena, jobs, prefix + ".weight", false, contiguous_base, contiguous_fstart);
            has_non_exl3_weights_ = true;
        } else {
            throw std::runtime_error("NemoChonkRunner: missing weight tensor for prefix " + prefix);
        }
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
        if (rd.has(t_name)) {
            w.kind = WeightKind::EXL3;
            const OptcTensorEntry& te = rd.entry(t_name);
            w.bits_x2 = infer_exl3_bits_x2(te);
            w.trellis = queue_tensor<uint16_t>(rd, arena, jobs, t_name, false, contiguous_base, contiguous_fstart);
            w.suh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".suh", /*optional=*/true, contiguous_base, contiguous_fstart);
            w.svh     = queue_tensor<__half>(rd, arena, jobs, prefix + ".svh", /*optional=*/true, contiguous_base, contiguous_fstart);
            w.trellis_expert_stride_u16 =
                static_cast<size_t>(K >> 4) * static_cast<size_t>(N >> 4) * static_cast<size_t>(8 * w.bits_x2);
        } else if (rd.has(prefix + ".q4") && rd.has(prefix + ".scales")) {
            const OptcTensorEntry& eq = rd.entry(prefix + ".q4");
            const OptcTensorEntry& es = rd.entry(prefix + ".scales");
            const size_t exp_q = static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(K >> 1);
            const size_t exp_s = static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
            if (eq.format != static_cast<uint8_t>(QuantFormat::MXFP4_UE8M0_G32) ||
                eq.nbytes != exp_q || es.nbytes != exp_s) {
                throw std::runtime_error("NemoChonkRunner: invalid MXFP4 expert bank format/nbytes for " + prefix);
            }
            w.kind         = WeightKind::MXFP4;
            w.mxfp4_q4     = queue_tensor<uint32_t>(rd, arena, jobs, prefix + ".q4", false, contiguous_base, contiguous_fstart);
            w.mxfp4_scales = queue_tensor<uint8_t>(rd, arena, jobs, prefix + ".scales", false, contiguous_base, contiguous_fstart);
            has_mxfp4_weights_ = true;
        } else {
            throw std::runtime_error("NemoChonkRunner: missing expert bank for prefix " + prefix);
        }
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

        const bool vb1_can_skip = (contiguous_base == nullptr) ||
            (rd.has("embed_tokens.weight") && rd.entry("embed_tokens.weight").data_offset < contiguous_fstart);
        if (vocab_block_embed_ && rd.has("embed_tokens.weight") && (H_ % 64) == 0 && (H_ / 64) <= 64 && vb1_can_skip) {
            d_embed_w_ = nullptr;
            const auto& ee = rd.entry("embed_tokens.weight");
            __nv_bfloat16* d_tmp_emb = nullptr;
            OPTC_CK(cudaMalloc(&d_tmp_emb, static_cast<size_t>(ee.nbytes)));
            try {
                nemo_launch::TensorUploadJobPod job{ee.data_offset, ee.nbytes, d_tmp_emb, ee.fnv1a_64, "embed_tokens.weight"};
                nemo_launch::bulk_upload_tensors(rd, &job, 1, optc_nemo_verify_checksum(), st_main_);
                auto tv0 = std::chrono::steady_clock::now();
                size_t cmp_bytes = 0;
                vb1_embed_.reset(nemo_launch::create_vocab_block_v1_from_bf16(d_tmp_emb, V_, H_, st_main_, &cmp_bytes));
                auto tv1 = std::chrono::steady_clock::now();
                const double pack_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
                const double raw_mb  = static_cast<double>(ee.nbytes) / (1024.0 * 1024.0);
                const double cmp_mb  = static_cast<double>(cmp_bytes) / (1024.0 * 1024.0);
                std::fprintf(stderr,
                    "[nemochonk] vocab-block-v1 embed_tokens ACTIVE (0-bit exact): %.1f MiB -> %.1f MiB (saved %.1f MiB in %.1f ms)\n",
                    raw_mb, cmp_mb, raw_mb - cmp_mb, pack_ms);
            } catch (...) {
                cudaFree(d_tmp_emb);
                throw;
            }
            OPTC_CK(cudaFree(d_tmp_emb));
        } else {
            d_embed_w_       = qt.template operator()<__nv_bfloat16>("embed_tokens.weight");
        }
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
                if (L.experts_w1.kind != L.experts_w2.kind) {
                    throw std::runtime_error("NemoChonkRunner: mismatched W1/W2 expert bank WeightKind at " + pfx);
                }
            }
        }

        // Track D3b (`A7-v2`): Build dynamic L-3/L-4 WideResidual tap schedule (`L_tap -> next QSA L`).
        // On 40L Nano-95B (`QSA L in {3,7,12,17,22,27,32,36}`), resolves to `{0,4,8,13,18,23,28,33}`!
        early_tap_target_layer_.assign(static_cast<size_t>(n_layers_), -1);
        qsa_has_early_tap_.assign(static_cast<size_t>(n_qsa_layers_), false);
        early_dsa_handle_idx_.assign(static_cast<size_t>(n_qsa_layers_), -1);
        qsa_layer_indices_.clear();
        qsa_layer_indices_.reserve(static_cast<size_t>(std::max(0, n_qsa_layers_)));
        n_early_tap_layers_ = 0;
        if (n_qsa_layers_ > 0) {
            int prev_qsa_l = -1;
            for (int l = 0; l < n_layers_; ++l) {
                const NemoChonkLayerW& L = layers_[static_cast<size_t>(l)];
                if (L.mixer == MixerKind::SPARSE_MQA) {
                    qsa_layer_indices_.push_back(l);
                    const int cand_tap = prev_qsa_l + 1;
                    if (cand_tap >= 0 && cand_tap < l &&
                        layers_[static_cast<size_t>(cand_tap)].ffn != FfnKind::NONE &&
                        early_tap_target_layer_[static_cast<size_t>(cand_tap)] < 0) {
                        early_tap_target_layer_[static_cast<size_t>(cand_tap)] = l;
                        qsa_has_early_tap_[static_cast<size_t>(L.qsa_idx)] = true;
                        early_dsa_handle_idx_[static_cast<size_t>(L.qsa_idx)] = n_qsa_layers_ + n_early_tap_layers_;
                        ++n_early_tap_layers_;
                    }
                    prev_qsa_l = l;
                }
            }
        }
        if (n_qsa_layers_ <= 0) {
            cold_kv_enabled_  = false;
            cold_kv_prefetch_ = false;
        }

        if (contiguous_base == nullptr) {
            submit_bulk_upload(rd, jobs, optc_nemo_verify_checksum(), st_main_);
        }
    }

    void load_drafter_weights(
        const OptcReader& drd,
        uint8_t* contiguous_base = nullptr,
        uint64_t contiguous_fstart = 0ULL,
        size_t contiguous_payload_bytes = 0ULL
    ) {
        if (is_hydra_archc_metadata(drd.metadata_json())) {
            const bool have_embed = (d_embed_w_ != nullptr) || (vb1_embed_ && optc_nemo_hydra_vb1());
            if (!have_embed) {
                std::fprintf(stderr,
                    "[nemochonk] WARNING: Hydra-EAGLE Arch C requires dense BF16 or vocab-block-v1 embed_tokens "
                    "(set OPTC_NANO_HYDRA_VB1=1 or disable --vocab-block); disabling Hydra drafter\n");
                hydra_enabled_ = false;
                drafter_enabled_ = false;
                return;
            }
            if (d_embed_w_ == nullptr && vb1_embed_) {
                std::fprintf(stderr,
                    "[nemochonk] SS-4: Hydra-EAGLE Arch C wired to vocab-block-v1 decode_vb1_1tok (0-bit exact, ~500 MiB VRAM saved!)\n");
            }
            hydra_.load(drd, H_, V_, "block_readout", contiguous_base, contiguous_fstart, contiguous_payload_bytes, st_main_);
            hydra_enabled_ = true;
            drafter_enabled_ = false;
            return;
        }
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
        int sam_cap = std::max(
            sam_enabled_ ? (sam_max_k_ + 1) : 0,
            hydra_enabled_ ? hydra_.block_size() : 0);
        // Nano K=31 Pure-Bridge Bucket (default ON; opt-out via `OPTC_NANO_GRAMMAR_K31=0`):
        // Reserves 32-row tail in `gdp_sam_commit_cache_` (~18 MiB at very end of runtime_arena_)
        // so solo N5 structured JSON jumps up to `K=31` (`T=32`) in a single verify pass!
        if (sam_enabled_ && optc_env_bool_flag("OPTC_NANO_GRAMMAR_K31", true)) {
            sam_cap = std::max(sam_cap, 32);
        }
        if (sam_cap > 0) {
            const int sb = choose_sam_bucket(std::min(sam_cap, nemo_launch::kMaxSamTokens));
            if (sb >= 0) sam_cap = std::max(sam_cap, sam_bucket_size(sb));
        }
        const bool need_tree_gdp_commit = (n_gdp_layers_ > 0) && drafter_enabled_ && use_tree_dflash_;
        const bool need_sam_gdp_commit  = (n_gdp_layers_ > 0) && (sam_enabled_ || hydra_enabled_);
        const size_t kv_slots = static_cast<size_t>(num_kv_pages_) * nemo_launch::kKvPageSize;

        // Guarantee `out_logits_rows >= want_batch_logits_rows` even when `--no-sam` is passed!
        int want_batch_logits_rows = 1;
        if (optc_nemo_batch_enabled() && !(cfg_.max_slots_explicit && cfg_.max_slots <= 1)) {
            size_t probe_free = 0, probe_tot = 0;
            double vram_gib_probe = 32.0;
            if (cudaMemGetInfo(&probe_free, &probe_tot) == cudaSuccess && probe_tot > 0) {
                vram_gib_probe = static_cast<double>(probe_tot) / (1024.0 * 1024.0 * 1024.0);
            }
            const int auto_cap = default_auto_max_slots("nemochonk_latent_moe", vram_gib_probe);
            const int want_cap = (cfg_.max_slots > 0) ? cfg_.max_slots : auto_cap;
            want_batch_logits_rows = select_batch_graph_bucket(
                std::max(1, std::min(nemo_batch::kNemoBatchMaxSlots, want_cap)));
        }

        // Track E E8-1: Optional calibrated NoPE (`N_ROT=0`) DKM1 2D-VQ codebook (`--defect-kv-codebook` or `OPTC_DEFECT_KV_CODEBOOK`).
        // Fail closed on missing/malformed/mismatched codebook BEFORE allocating runtime VRAM!
        std::vector<__half2> h_defect_kv_cb;
        std::string defect_dkm_path;
        d_defect_kv_cb_    = nullptr;
        defect_kv_cb_hash_ = 0ULL;
        if (kv_mode_ == KvMode::DEFECT && n_qsa_layers_ > 0) {
            defect_dkm_path = cfg_.defect_kv_codebook_path;
            if (defect_dkm_path.empty()) {
                if (const char* env_dkm = std::getenv("OPTC_DEFECT_KV_CODEBOOK")) {
                    if (env_dkm[0] != '\0') defect_dkm_path = env_dkm;
                }
            }
            if (!defect_dkm_path.empty()) {
                std::ifstream f(defect_dkm_path, std::ios::binary);
                if (!f) {
                    throw std::runtime_error("NemoChonk DEFECT Main KV: cannot open DKM1 codebook: " + defect_dkm_path);
                }
                char magic[4] = {};
                uint32_t hdr_u[6] = {};
                float cb_theta = 0.0f;
                uint32_t res[4] = {};
                f.read(magic, 4);
                f.read(reinterpret_cast<char*>(hdr_u), sizeof(hdr_u));
                f.read(reinterpret_cast<char*>(&cb_theta), sizeof(float));
                f.read(reinterpret_cast<char*>(res), sizeof(res));
                if (!f || std::memcmp(magic, "DKM1", 4) != 0 ||
                    hdr_u[0] != 1u ||
                    hdr_u[1] != static_cast<uint32_t>(n_qsa_layers_) ||
                    hdr_u[2] != static_cast<uint32_t>(qsa_hkv_) ||
                    hdr_u[3] != 256u ||
                    hdr_u[4] != 0u ||
                    hdr_u[5] != 16u ||
                    !std::isfinite(cb_theta)) {
                    throw std::runtime_error(
                        "NemoChonk DEFECT Main KV: invalid or mismatched NoPE (n_rot=0) DKM1 codebook header in " +
                        defect_dkm_path + " (expected DKM1 v1, n_layers=" + std::to_string(n_qsa_layers_) +
                        ", Hkv=" + std::to_string(qsa_hkv_) + ", D=256, n_rot=0, K=16)");
                }
                constexpr size_t kElemsPerHkv = 128ULL * 16ULL; // 2,048 __half2 = 8 KiB
                const size_t n_h2 = static_cast<size_t>(n_qsa_layers_) * static_cast<size_t>(qsa_hkv_) * kElemsPerHkv;
                h_defect_kv_cb.resize(n_h2);
                f.read(reinterpret_cast<char*>(h_defect_kv_cb.data()),
                       static_cast<std::streamsize>(n_h2 * sizeof(__half2)));
                if (!f) {
                    throw std::runtime_error(
                        "NemoChonk DEFECT Main KV: truncated DKM1 centroid payload in " + defect_dkm_path);
                }
                for (size_t ci = 0; ci < n_h2; ++ci) {
                    const float2 fv = __half22float2(h_defect_kv_cb[ci]);
                    if (!std::isfinite(fv.x) || !std::isfinite(fv.y)) {
                        throw std::runtime_error(
                            "NemoChonk DEFECT Main KV: non-finite centroid entry in DKM1 codebook " + defect_dkm_path);
                    }
                }
                uint64_t h64 = 14695981039346656037ULL;
                const uint8_t* cb_bytes = reinterpret_cast<const uint8_t*>(h_defect_kv_cb.data());
                for (size_t bi = 0; bi < n_h2 * sizeof(__half2); ++bi) {
                    h64 ^= static_cast<uint64_t>(cb_bytes[bi]);
                    h64 *= 1099511628211ULL;
                }
                defect_kv_cb_hash_ = (h64 == 0ULL) ? 1ULL : h64;
            }
        }

        // Compute exact runtime VRAM budget for a given `pf_chunk`, auto-shrinking `prefill_chunk_`
        // (`2048 -> 1024 -> 512 -> 256`) at high context (`256K-1M`) to keep peak VRAM <= 30.8 GiB!
        const bool use_phase_union   = optc_nemo_n8_phase_scratch_union();
        const bool union_dsa_scratch = use_phase_union && !cold_kv_prefetch_;
        size_t phase_union_bytes = 0ULL;
        int    gdp_sub_cap       = 0;

        auto compute_arena_need = [&](int pf_chunk, int& out_T_max, int& out_dsa_batch,
                                      size_t& out_dsa_floats, size_t& out_gdp_ws,
                                      size_t& out_qsa_dec, size_t& out_rtr_ws,
                                      int& out_w2_xhad_slots, size_t& out_exl3_ws,
                                      size_t& out_exl3_ws_moe, int& out_logits_rows,
                                      size_t& out_phase_union_bytes, int& out_gdp_sub_cap) -> size_t {
            const int T_max = std::max(pf_chunk, std::max(std::max(B_spec, sam_cap), want_batch_logits_rows));
            out_T_max = T_max;
            size_t need = 0;
            auto add_sz = [&](size_t b) { need += align256(b); };

            const size_t s_layer_bytes    = align256(static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float));
            const size_t conv_layer_bytes = align256(static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16));
            if (n_gdp_layers_ > 0) {
                // Contiguous Solo GDP Slab: ALL S_live[0..G-1], then ALL conv_live[0..G-1] (Slot[0] zero-copy alias!)
                add_sz(static_cast<size_t>(n_gdp_layers_) * s_layer_bytes +
                       static_cast<size_t>(n_gdp_layers_) * conv_layer_bytes);
                if (drafter_enabled_ && !use_tree_dflash_) {
                    for (int g = 0; g < n_gdp_layers_; ++g) {
                        add_sz(static_cast<size_t>(B_spec) * s_layer_bytes);
                        add_sz(static_cast<size_t>(B_spec) * conv_layer_bytes);
                    }
                }
            }
            if ((drafter_enabled_ || sam_enabled_ || hydra_enabled_) && n_gdp_layers_ > 0) {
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
            const size_t kv_k_data_bytes = kv_slots * kv_k_bytes_per_tok();
            const size_t kv_v_data_bytes = kv_slots * kv_v_bytes_per_tok();
            const size_t kv_sc_bytes   = (kv_mode_ == KvMode::FP16) ? 0ULL : (kv_slots * sizeof(float));
            const size_t idx_data_bytes = use_fp8_dsa_ ? (kv_slots * idx_d_ * sizeof(uint8_t))
                                                       : (kv_slots * idx_d_ * sizeof(__half));
            const size_t idx_sc_bytes   = use_fp8_dsa_ ? (kv_slots * sizeof(uint8_t)) : 0ULL;
            const bool vmm_kv_scales  = use_vmm_kv_ && (kv_sc_bytes >= VmmLazyKvArena::kDefaultChunkBytes);
            const bool vmm_idx_scales = use_vmm_kv_ && (idx_sc_bytes >= VmmLazyKvArena::kDefaultChunkBytes);
            for (int q = 0; q < n_qsa_layers_; ++q) {
                if (!use_vmm_kv_) {
                    if (!cold_kv_enabled_) {
                        add_sz(kv_k_data_bytes);
                        add_sz(kv_v_data_bytes);
                    }
                    add_sz(idx_data_bytes);
                }
                if (!cold_kv_enabled_ && kv_sc_bytes > 0 && !vmm_kv_scales) {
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
            if (!h_defect_kv_cb.empty()) {
                add_sz(h_defect_kv_cb.size() * sizeof(__half2));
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

            // GDP scratch (Wave N8-P2: sub-chunk GDP <= 2048 + intra-GDP `raw | ws` union + main-stream phase union!)
            const int gdp_T = use_phase_union ? std::min(T_max, 2048) : T_max;
            out_gdp_sub_cap = gdp_T;
            out_gdp_ws = nemo_launch::gdp_prefill_workspace_bytes(gdp_T, gdp_h_, gdp_dk_, gdp_dv_, gdp_p_);
            size_t phase_gdp_b = 0ULL;
            if (use_phase_union) {
                const size_t gdp_conv_ctrl_b =
                    align256(static_cast<size_t>(gdp_T) * gdp_dq_ * sizeof(float)) +
                    align256(static_cast<size_t>(gdp_T) * gdp_dk_tot_ * sizeof(float)) +
                    align256(static_cast<size_t>(gdp_T) * gdp_dv_tot_ * sizeof(float)) +
                    align256(static_cast<size_t>(gdp_T) * gdp_h_ * gdp_dv_ * sizeof(__half)) +
                    align256(static_cast<size_t>(gdp_T) * gdp_h_ * gdp_p_ * sizeof(__half)) +
                    align256(static_cast<size_t>(gdp_T) * gdp_h_ * sizeof(__half)) +
                    align256(static_cast<size_t>(gdp_T) * gdp_h_ * gdp_dv_ * sizeof(__half));
                const size_t gdp_raw_b =
                    align256(static_cast<size_t>(gdp_T) * gdp_dq_ * sizeof(__half)) +
                    align256(static_cast<size_t>(gdp_T) * gdp_dk_tot_ * sizeof(__half)) +
                    align256(static_cast<size_t>(gdp_T) * gdp_dv_tot_ * sizeof(__half));
                phase_gdp_b = gdp_conv_ctrl_b + std::max(gdp_raw_b, align256(out_gdp_ws));
            } else {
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
                add_sz(out_gdp_ws);
            }

            // Sparse MQA & DSA scratch
            {
                const int eff_splits_hi = std::min(64, nemo_launch::kNopeMqaDecodeSplits);
                out_qsa_dec = std::max(
                    nemo_launch::nope_mqa_decode_scratch_bytes(
                        4, 16, qsa_d_, nemo_launch::kNopeMqaDecodeSplits),
                    nemo_launch::nope_mqa_decode_scratch_bytes(
                        std::max(16, B_spec), 16, qsa_d_, eff_splits_hi));
                const int max_b_check = std::max(sam_cap, want_batch_logits_rows);
                for (int bi = 0; bi < nemo_batch::kNemoBatchNumBuckets; ++bi) {
                    const int b = nemo_batch::kNemoBatchBuckets[bi];
                    if (b <= max_b_check) {
                        out_qsa_dec = std::max(
                            out_qsa_dec,
                            nemo_batch::nemo_batch_qsa_decode_scratch_bytes(
                                b, qsa_hq_, nemo_batch::nemo_batch_qsa_decode_splits(b)));
                    }
                }
            }
            {
                const size_t max_score_bytes = (max_ctx_ > 131072) ? (32ULL << 20) : (64ULL << 20);
                const size_t row_bytes = static_cast<size_t>(max_ctx_) * sizeof(float);
                int batch_fit = (row_bytes > 0) ? static_cast<int>(max_score_bytes / row_bytes) : T_max;
                if (batch_fit >= 32) batch_fit &= ~31;
                const int min_batch = (drafter_enabled_ && use_tree_dflash_) ? B_verify_cfg : 1;
                out_dsa_batch = std::max(min_batch, std::min(T_max, std::max(1, batch_fit)));
                out_dsa_floats = static_cast<size_t>(out_dsa_batch) * static_cast<size_t>(max_ctx_);
            }
            size_t phase_qsa_b = 0ULL;
            auto add_qsa_sz = [&](size_t b) {
                if (use_phase_union) phase_qsa_b += align256(b);
                else add_sz(b);
            };
            auto add_dsa_sz = [&](size_t b) {
                if (union_dsa_scratch) phase_qsa_b += align256(b);
                else add_sz(b);
            };
            add_qsa_sz(static_cast<size_t>(T_max) * qsa_hq_ * qsa_d_ * sizeof(__half));
            add_qsa_sz(static_cast<size_t>(T_max) * qsa_d_ * sizeof(__half));
            add_qsa_sz(static_cast<size_t>(T_max) * qsa_d_ * sizeof(__half));
            add_qsa_sz(static_cast<size_t>(T_max) * qsa_hq_ * qsa_d_ * sizeof(__half));
            if (qsa_hq_ != 16) {
                add_qsa_sz(static_cast<size_t>(T_max) * 16 * qsa_d_ * sizeof(__half));
                add_qsa_sz(static_cast<size_t>(T_max) * 16 * qsa_d_ * sizeof(__half));
            }
            add_qsa_sz(out_qsa_dec);
            add_dsa_sz(static_cast<size_t>(T_max) * idx_d_ * sizeof(__half));
            add_dsa_sz(static_cast<size_t>(T_max) * H_ * sizeof(__half));
            add_dsa_sz(static_cast<size_t>(T_max) * idx_h_ * idx_d_ * sizeof(__half));
            add_dsa_sz(static_cast<size_t>(T_max) * idx_h_ * sizeof(__half));
            add_dsa_sz(out_dsa_floats * sizeof(float));
            add_dsa_sz(static_cast<size_t>(T_max) * idx_budget_ * sizeof(int32_t));
            add_sz(static_cast<size_t>(idx_budget_) * sizeof(int32_t)); // Wave N6-6b d_dflash_l4_topk_ (8 KiB)
            if (kv_retrieve_stride_ > 1 && n_qsa_layers_ > 0) {
                const int s_cap = std::min(T_max, std::max(std::max(16, B_spec), want_batch_logits_rows));
                add_sz(static_cast<size_t>(n_qsa_layers_) * static_cast<size_t>(s_cap) * idx_budget_ * sizeof(int32_t));
                add_sz(static_cast<size_t>(2 + nemo_batch::kNemoBatchMaxSlots + 1) * sizeof(int32_t));
            }
            if (cold_kv_prefetch_ && n_qsa_layers_ > 0) {
                const int e_cap = std::min(T_max, std::max(std::max(16, B_spec), want_batch_logits_rows));
                add_sz(static_cast<size_t>(e_cap) * H_ * sizeof(__half));
                add_sz(static_cast<size_t>(n_qsa_layers_) * static_cast<size_t>(e_cap) * idx_h_ * idx_d_ * sizeof(__half));
                add_sz(static_cast<size_t>(n_qsa_layers_) * sizeof(uint8_t));
            }

            // Dense / MoE scratch (d_dense_inter_ runs strictly sequentially on `stream`, never on `st_moe_`!)
            const int max_slots = T_max * top_k_;
            size_t phase_dense_b = 0ULL;
            if (use_phase_union) {
                phase_dense_b = align256(static_cast<size_t>(T_max) * std::max(dense_inter_, shared_inter_) * sizeof(__half));
            } else {
                add_sz(static_cast<size_t>(T_max) * std::max(dense_inter_, shared_inter_) * sizeof(__half));
            }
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
            if (T_max >= 4096 && H_ >= 2048) {
                // Keep W1 PREQUANT_A=true active at T_max=4096 (40,960 * 768 + scales + worklist = ~34 MiB -> 48 MiB)
                out_exl3_ws_moe = std::max(out_exl3_ws_moe, static_cast<size_t>(48ULL << 20));
            }
            if (has_mxfp4_weights_) {
                const size_t mxfp4_moe_need =
                    align256(static_cast<size_t>(T_max) * latent_dim_ * 4ULL) +
                    align256(static_cast<size_t>(max_slots) * (static_cast<size_t>(moe_inter_ >> 1) + static_cast<size_t>(moe_inter_ >> 5))) +
                    align256(static_cast<size_t>(max_slots) * latent_dim_ * sizeof(__nv_bfloat16)) + (4ULL << 20);
                out_exl3_ws_moe = std::max(out_exl3_ws_moe, mxfp4_moe_need);
            }
            if (optc_nemo_moe_fused_w2_had_t_min() > T_max) {
                const size_t min_moe_w2_ws =
                    align256(static_cast<size_t>(max_slots) * moe_inter_ * sizeof(__half)) + (16ULL << 20);
                out_exl3_ws_moe = std::max(out_exl3_ws_moe, min_moe_w2_ws);
            }
            add_sz(out_exl3_ws);
            add_sz(out_exl3_ws_moe);
            add_sz(256ULL * 32ULL * sizeof(uint32_t)); // d_fsk_done_main_ (32 KiB, 128B-padded)
            add_sz(256ULL * 32ULL * sizeof(uint32_t)); // d_fsk_done_moe_  (32 KiB, 128B-padded)

            // Logits & sampler scratch (covers SAM K=63 -> 64 rows AND batch max_slots even with --no-sam!)
            out_logits_rows = std::max(std::max(16, B_spec), std::max(sam_cap, want_batch_logits_rows));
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

            size_t phase_dflash_ctx_b = 0ULL;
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
                const size_t ctx_kv_rows = std::max(
                    static_cast<size_t>(T_max),
                    static_cast<size_t>(dflash_cfg_.n_layers) * static_cast<size_t>(B_spec));
                if (use_phase_union) {
                    phase_dflash_ctx_b =
                        align256(static_cast<size_t>(T_max) * H_ * sizeof(__nv_bfloat16)) +
                        align256(ctx_kv_rows * c_kv * sizeof(__nv_bfloat16));
                } else {
                    add_sz(static_cast<size_t>(T_max) * H_ * sizeof(__nv_bfloat16));
                    add_sz(ctx_kv_rows * c_kv * sizeof(__nv_bfloat16));
                }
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
            out_phase_union_bytes = use_phase_union
                ? std::max(std::max(phase_gdp_b, phase_qsa_b), std::max(phase_dense_b, phase_dflash_ctx_b))
                : 0ULL;
            if (use_phase_union && out_phase_union_bytes > 0ULL) {
                add_sz(out_phase_union_bytes);
            }
            need += (8ULL << 20);
            return need;
        };

        int T_max = 0;
        int logits_rows = 16;
        size_t need = compute_arena_need(
            prefill_chunk_, T_max, dsa_score_batch_, dsa_score_buf_floats_,
            gdp_ws_bytes_, qsa_dec_scratch_bytes_, router_ws_bytes_,
            moe_w2_xhad_slots_, exl3_ws_bytes_, exl3_ws_moe_bytes_, logits_rows,
            phase_union_bytes, gdp_sub_cap);

        if (!prefill_chunk_explicit_ && prefill_chunk_ > 256) {
            size_t free_b = 0, tot_b = 0;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
                // Account for lazy VMM KV reservations that commit later during long-context prefill (e.g. 1M K4V4 = 3.14 GiB!).
                // Round each VMM sub-arena UP to the exact 2 MiB VMM chunk granularity + compact 96 MiB WDDM/graph floor so
                // non-power-of-two contexts never under-count VMM commits while 1M preserves pf_chunk=1024 (~30.9 GiB <= 31.84 GiB)!
                size_t vmm_future_kv_bytes = 0ULL;
                if (use_vmm_kv_ && n_qsa_layers_ > 0) {
                    constexpr size_t kVmmGran = VmmLazyKvArena::kDefaultChunkBytes;
                    auto align_vmm = [](size_t b) -> size_t {
                        return (b == 0ULL) ? 0ULL : ((b + kVmmGran - 1ULL) & ~(kVmmGran - 1ULL));
                    };
                    const size_t kv_k_b  = kv_slots * kv_k_bytes_per_tok();
                    const size_t kv_v_b  = kv_slots * kv_v_bytes_per_tok();
                    const size_t kv_sc_b = (kv_mode_ == KvMode::FP16) ? 0ULL : (kv_slots * sizeof(float));
                    const size_t ix_b    = use_fp8_dsa_ ? (kv_slots * idx_d_ * sizeof(uint8_t))
                                                        : (kv_slots * idx_d_ * sizeof(__half));
                    const size_t ix_sc_b = use_fp8_dsa_ ? (kv_slots * sizeof(uint8_t)) : 0ULL;
                    size_t pl_b = align_vmm(ix_b);
                    if (!cold_kv_enabled_) {
                        pl_b += align_vmm(kv_k_b) + align_vmm(kv_v_b);
                        if (kv_sc_b >= kVmmGran) pl_b += 2ULL * align_vmm(kv_sc_b);
                    }
                    if (use_fp8_dsa_ && ix_sc_b >= kVmmGran) pl_b += align_vmm(ix_sc_b);
                    const size_t vmm_headroom = (tot_b >= (20ULL << 30)) ? (96ULL << 20) : (64ULL << 20);
                    vmm_future_kv_bytes = static_cast<size_t>(n_qsa_layers_) * pl_b + vmm_headroom;
                }
                // Keep >= 1.15 GiB reserve on >=24 GiB GPUs (or exact granularity-rounded VMM KV + 96 MiB WDDM/graph floor!)
                const size_t vram_reserve = (tot_b >= (20ULL << 30)) ? (1180ULL << 20) : (256ULL << 20);
                const size_t eff_reserve  = std::max(vram_reserve, vmm_future_kv_bytes);
                while (prefill_chunk_ > 256 && (need + eff_reserve > free_b)) {
                    prefill_chunk_ /= 2;
                    need = compute_arena_need(
                        prefill_chunk_, T_max, dsa_score_batch_, dsa_score_buf_floats_,
                        gdp_ws_bytes_, qsa_dec_scratch_bytes_, router_ws_bytes_,
                        moe_w2_xhad_slots_, exl3_ws_bytes_, exl3_ws_moe_bytes_, logits_rows,
                        phase_union_bytes, gdp_sub_cap);
                }
            }
        }
        const int max_slots = T_max * top_k_;
        T_max_       = T_max;
        gdp_sub_cap_ = gdp_sub_cap;
        logits_rows_ = logits_rows;
        runtime_arena_ = std::make_unique<StaticVramArena>(need);

        // Bind pointers: Contiguous Solo GDP Slab [S_live[0..G-1] | conv_live[0..G-1]] BEFORE any S_snap/conv_snap
        // so `LazySlotStateSlab` Slot[0] zero-copy aliases `solo_gdp_slab_base_` (27.09 MiB/slot on Nano-95B!).
        gdp_state_.resize(static_cast<size_t>(n_gdp_layers_));
        const size_t gdp_s_stride    = align256(static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float));
        const size_t gdp_conv_stride = align256(static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16));
        const size_t gdp_off_conv    = static_cast<size_t>(n_gdp_layers_) * gdp_s_stride;
        const size_t gdp_slab_total  = align256(gdp_off_conv + static_cast<size_t>(n_gdp_layers_) * gdp_conv_stride);
        solo_gdp_slab_base_          = nullptr;
        solo_gdp_slab_bytes_         = 0ULL;
        solo_gdp_s_stride_bytes_     = gdp_s_stride;
        solo_gdp_conv_stride_bytes_  = gdp_conv_stride;
        solo_gdp_off_conv_bytes_     = gdp_off_conv;

        if (n_gdp_layers_ > 0 && gdp_slab_total > 0) {
            solo_gdp_slab_base_  = runtime_arena_->alloc_typed<uint8_t>(gdp_slab_total);
            solo_gdp_slab_bytes_ = gdp_slab_total;
            for (int g = 0; g < n_gdp_layers_; ++g) {
                gdp_state_[static_cast<size_t>(g)].S_live = reinterpret_cast<float*>(
                    solo_gdp_slab_base_ + static_cast<size_t>(g) * gdp_s_stride);
            }
            for (int g = 0; g < n_gdp_layers_; ++g) {
                gdp_state_[static_cast<size_t>(g)].conv_live = reinterpret_cast<__nv_bfloat16*>(
                    solo_gdp_slab_base_ + gdp_off_conv + static_cast<size_t>(g) * gdp_conv_stride);
            }
            // Runtime contiguity invariant verification (Contract §2.1)
            for (int g = 0; g < n_gdp_layers_; ++g) {
                const uint8_t* expect_s = solo_gdp_slab_base_ + static_cast<size_t>(g) * gdp_s_stride;
                const uint8_t* expect_c = solo_gdp_slab_base_ + gdp_off_conv + static_cast<size_t>(g) * gdp_conv_stride;
                if (reinterpret_cast<uint8_t*>(gdp_state_[static_cast<size_t>(g)].S_live) != expect_s ||
                    reinterpret_cast<uint8_t*>(gdp_state_[static_cast<size_t>(g)].conv_live) != expect_c) {
                    throw std::runtime_error("NemoChonkRunner: solo GDP slab contiguity invariant violated");
                }
            }
        }
        if (drafter_enabled_ && !use_tree_dflash_) {
            for (int g = 0; g < n_gdp_layers_; ++g) {
                gdp_state_[static_cast<size_t>(g)].S_snap =
                    runtime_arena_->alloc_typed<float>(static_cast<size_t>(B_spec) * gdp_h_ * gdp_dv_ * gdp_dk_);
                gdp_state_[static_cast<size_t>(g)].conv_snap =
                    runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(B_spec) * 3 * gdp_d_tot_);
            }
        }
        if ((drafter_enabled_ || sam_enabled_ || hydra_enabled_) && n_gdp_layers_ > 0) {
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
            const size_t kv_k_data_bytes = kv_slots * kv_k_bytes_per_tok();
            const size_t kv_v_data_bytes = kv_slots * kv_v_bytes_per_tok();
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
                if (!cold_kv_enabled_) {
                    reserve_vmm(va.k_data, kv_k_data_bytes, "K_pages");
                    reserve_vmm(va.v_data, kv_v_data_bytes, "V_pages");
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
                if (!cold_kv_enabled_) {
                    if (kv_mode_ == KvMode::FP16) {
                        kv.K_pages_f16 = runtime_arena_->alloc_typed<__half>(kv_slots * qsa_d_);
                        kv.V_pages_f16 = runtime_arena_->alloc_typed<__half>(kv_slots * qsa_d_);
                    } else if (kv_mode_ == KvMode::K8V8) {
                        kv.K_pages_i8 = runtime_arena_->alloc_typed<int8_t>(kv_slots * qsa_d_);
                        kv.V_pages_i8 = runtime_arena_->alloc_typed<int8_t>(kv_slots * qsa_d_);
                        kv.K_scales   = runtime_arena_->alloc_typed<float>(kv_slots);
                        kv.V_scales   = runtime_arena_->alloc_typed<float>(kv_slots);
                    } else {
                        const size_t u_k_bpt = kv_k_bytes_per_tok();
                        const size_t u_v_bpt = kv_v_bytes_per_tok();
                        kv.K_pages_u4 = runtime_arena_->alloc_typed<uint8_t>(kv_slots * u_k_bpt);
                        kv.V_pages_u4 = runtime_arena_->alloc_typed<uint8_t>(kv_slots * u_v_bpt);
                        kv.K_scales   = runtime_arena_->alloc_typed<float>(kv_slots);
                        kv.V_scales   = runtime_arena_->alloc_typed<float>(kv_slots);
                    }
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

        if (!h_defect_kv_cb.empty() && n_qsa_layers_ > 0) {
            constexpr size_t kElemsPerHkv = 128ULL * 16ULL;
            d_defect_kv_cb_ = runtime_arena_->alloc_typed<__half2>(h_defect_kv_cb.size());
            OPTC_CK(cudaMemcpyAsync(
                d_defect_kv_cb_, h_defect_kv_cb.data(),
                h_defect_kv_cb.size() * sizeof(__half2), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaStreamSynchronize(st_main_));
            for (int q = 0; q < n_qsa_layers_; ++q) {
                qsa_kv_[static_cast<size_t>(q)].defect_cb_k =
                    d_defect_kv_cb_ + static_cast<size_t>(q) * static_cast<size_t>(qsa_hkv_) * kElemsPerHkv;
            }
            std::fprintf(stderr,
                "[nemochonk] DEFECT Track 2 Main KV (NoPE N_ROT=0, 136 B/tok) loaded calibrated DKM1 codebook: %s (%.1f KiB, hash=%08x)\n",
                defect_dkm_path.c_str(),
                static_cast<double>(h_defect_kv_cb.size() * sizeof(__half2)) / 1024.0,
                static_cast<uint32_t>(defect_kv_cb_hash_ & 0xFFFFFFFFu));
        }

        // Track D3b (`A7-v2`) + D3a-3 Tier-3 NVMe Spill: Initialize solo 8-token micro-page Cold-KV
        if (cold_kv_enabled_ && n_qsa_layers_ > 0) {
            const int total_blks = std::max(64, (max_ctx_ + 7) / 8);
            const int default_hot = std::min(total_blks, 32768);
            const int hot_blks = (cfg_.cold_kv_hot_blocks > 0)
                ? std::min(total_blks, std::max(64, cfg_.cold_kv_hot_blocks))
                : default_hot;
            const int cold_max_bs = std::min(64, std::max(16, B_spec));
            const auto t3_params = make_cold_kv_tier3_params();
            size_t cold_vram_b = 0, cold_host_b = 0;
            cold_kv_.reset(nemo_launch::create_cold_kv_v2(
                n_qsa_layers_, (kv_mode_ == KvMode::K4V4),
                total_blks, hot_blks, cold_max_bs, idx_budget_,
                /*io_depth=*/256, kv_retrieve_stride_, /*max_scatter_T=*/T_max,
                &cold_vram_b, &cold_host_b, &t3_params));
            std::fprintf(stderr,
                "[nemochonk] ColdKV-v2 8-tok micro-page store ACTIVE (%s, %dL x %d/%d hot/total blks, VRAM=%.1f MiB, HostUVA=%.2f GiB, tier3=%s(ram_blks=%d), prefetch=%d, stride=%d)\n",
                (kv_mode_ == KvMode::K4V4 ? "NANO_K4V4_8TOK_H1" : "NANO_K8V8_8TOK_H1"),
                n_qsa_layers_, nemo_launch::cold_kv_v2_hot_cap(cold_kv_.get()), total_blks,
                static_cast<double>(cold_vram_b) / 1048576.0,
                static_cast<double>(cold_host_b) / 1073741824.0,
                nemo_launch::cold_kv_v2_tier3_enabled(cold_kv_.get()) ? "ON" : "OFF",
                nemo_launch::cold_kv_v2_tier3_ram_blocks(cold_kv_.get()),
                cold_kv_prefetch_ ? 1 : 0, kv_retrieve_stride_);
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

        uint8_t* const phase_union_base = (use_phase_union && phase_union_bytes > 0ULL)
            ? runtime_arena_->alloc_typed<uint8_t>(phase_union_bytes)
            : nullptr;
        auto union_bump = [&]<typename ElemT>(size_t& off, size_t count) -> ElemT* {
            const size_t bytes = align256(count * sizeof(ElemT));
            if (off + bytes > phase_union_bytes) {
                throw std::runtime_error("NemoChonkRunner: phase_union_base overflow");
            }
            ElemT* ptr = reinterpret_cast<ElemT*>(phase_union_base + off);
            off += bytes;
            return ptr;
        };

        if (use_phase_union) {
            // Phase A: GDP (`gdp_sub_cap_ <= 2048` + intra-GDP `raw | ws` union!)
            size_t uoff = 0ULL;
            d_gdp_q_conv_ = union_bump.template operator()<float>(uoff, static_cast<size_t>(gdp_sub_cap_) * gdp_dq_);
            d_gdp_k_conv_ = union_bump.template operator()<float>(uoff, static_cast<size_t>(gdp_sub_cap_) * gdp_dk_tot_);
            d_gdp_v_conv_ = union_bump.template operator()<float>(uoff, static_cast<size_t>(gdp_sub_cap_) * gdp_dv_tot_);
            d_gdp_z_      = union_bump.template operator()<__half>(uoff, static_cast<size_t>(gdp_sub_cap_) * gdp_h_ * gdp_dv_);
            d_gdp_b_      = union_bump.template operator()<__half>(uoff, static_cast<size_t>(gdp_sub_cap_) * gdp_h_ * gdp_p_);
            d_gdp_a_      = union_bump.template operator()<__half>(uoff, static_cast<size_t>(gdp_sub_cap_) * gdp_h_);
            d_gdp_o_in_   = union_bump.template operator()<__half>(uoff, static_cast<size_t>(gdp_sub_cap_) * gdp_h_ * gdp_dv_);
            const size_t uoff_raw_ws = uoff;
            d_gdp_q_raw_  = union_bump.template operator()<__half>(uoff, static_cast<size_t>(gdp_sub_cap_) * gdp_dq_);
            d_gdp_k_raw_  = union_bump.template operator()<__half>(uoff, static_cast<size_t>(gdp_sub_cap_) * gdp_dk_tot_);
            d_gdp_v_raw_  = union_bump.template operator()<__half>(uoff, static_cast<size_t>(gdp_sub_cap_) * gdp_dv_tot_);
            size_t uoff_ws = uoff_raw_ws;
            d_gdp_ws_     = static_cast<void*>(union_bump.template operator()<uint8_t>(uoff_ws, gdp_ws_bytes_));

            // Phase B: QSA (+ DSA when `!cold_kv_prefetch_`)
            uoff = 0ULL;
            d_qsa_q_ = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * qsa_hq_ * qsa_d_);
            d_qsa_k_ = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * qsa_d_);
            d_qsa_v_ = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * qsa_d_);
            d_qsa_o_ = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * qsa_hq_ * qsa_d_);
            if (qsa_hq_ != 16) {
                d_qsa_q_pad_ = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * 16 * qsa_d_);
                d_qsa_o_pad_ = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * 16 * qsa_d_);
            }
            d_qsa_dec_scratch_ = static_cast<void*>(union_bump.template operator()<uint8_t>(uoff, qsa_dec_scratch_bytes_));
            if (union_dsa_scratch) {
                d_idx_k_raw_  = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * idx_d_);
                d_idx_x_      = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * H_);
                d_idx_q_      = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * idx_h_ * idx_d_);
                d_idx_w_      = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * idx_h_);
                d_dsa_scores_ = union_bump.template operator()<float>(uoff, static_cast<size_t>(dsa_score_batch_) * max_ctx_);
                d_dsa_topk_   = union_bump.template operator()<int32_t>(uoff, static_cast<size_t>(T_max) * idx_budget_);
            } else {
                d_idx_k_raw_  = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * idx_d_);
                d_idx_x_      = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * H_);
                d_idx_q_      = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * idx_h_ * idx_d_);
                d_idx_w_      = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * idx_h_);
                d_dsa_scores_ = runtime_arena_->alloc_typed<float>(static_cast<size_t>(dsa_score_batch_) * max_ctx_);
                d_dsa_topk_   = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(T_max) * idx_budget_);
            }
        } else {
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
        }
        d_dflash_l4_topk_  = runtime_arena_->alloc_typed<int32_t>(static_cast<size_t>(idx_budget_));
        OPTC_CK(cudaMemsetAsync(d_dflash_l4_topk_, 0xFF, static_cast<size_t>(idx_budget_) * sizeof(int32_t), st_main_));
        if (kv_retrieve_stride_ > 1 && n_qsa_layers_ > 0) {
            stride_topk_cap_ = std::min(T_max, std::max(std::max(16, B_spec), want_batch_logits_rows));
            stride_topk_layer_elems_ = static_cast<size_t>(stride_topk_cap_) * static_cast<size_t>(idx_budget_);
            d_dsa_topk_prev_         = runtime_arena_->alloc_typed<int32_t>(
                static_cast<size_t>(n_qsa_layers_) * stride_topk_layer_elems_);
            d_stride_step_           = runtime_arena_->alloc_typed<int32_t>(1);
            d_stride_prev_pos_       = runtime_arena_->alloc_typed<int32_t>(1);
            d_batch_stride_step_     = runtime_arena_->alloc_typed<int32_t>(1);
            d_batch_stride_prev_pos_ = runtime_arena_->alloc_typed<int32_t>(nemo_batch::kNemoBatchMaxSlots);
            OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
            OPTC_CK(cudaMemsetAsync(d_stride_prev_pos_, 0xFF, sizeof(int32_t), st_main_));
            OPTC_CK(cudaMemsetAsync(d_batch_stride_step_, 0, sizeof(int32_t), st_main_));
            OPTC_CK(cudaMemsetAsync(d_batch_stride_prev_pos_, 0xFF, nemo_batch::kNemoBatchMaxSlots * sizeof(int32_t), st_main_));
        }
        if (cold_kv_prefetch_ && n_qsa_layers_ > 0) {
            cold_early_cap_    = std::min(T_max, std::max(std::max(16, B_spec), want_batch_logits_rows));
            d_idx_x_early_     = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(cold_early_cap_) * H_);
            d_idx_q_prev_      = runtime_arena_->alloc_typed<__half>(
                static_cast<size_t>(n_qsa_layers_) * static_cast<size_t>(cold_early_cap_) * idx_h_ * idx_d_);
            d_idx_q_prev_valid_= runtime_arena_->alloc_typed<uint8_t>(static_cast<size_t>(n_qsa_layers_));
            OPTC_CK(cudaMemsetAsync(d_idx_q_prev_valid_, 0, static_cast<size_t>(n_qsa_layers_) * sizeof(uint8_t), st_main_));
        }

        if (use_phase_union) {
            // Phase C: Dense/Shared FFN intermediate (runs strictly on `stream` after Mixer!)
            size_t uoff = 0ULL;
            d_dense_inter_ = union_bump.template operator()<__half>(uoff, static_cast<size_t>(T_max) * std::max(dense_inter_, shared_inter_));
        } else {
            d_dense_inter_ = runtime_arena_->alloc_typed<__half>(static_cast<size_t>(T_max) * std::max(dense_inter_, shared_inter_));
        }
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

        d_exl3_ws_       = runtime_arena_->alloc(exl3_ws_bytes_);
        d_exl3_ws_moe_   = runtime_arena_->alloc(exl3_ws_moe_bytes_);
        d_fsk_done_main_ = runtime_arena_->alloc_typed<uint32_t>(256ULL * 32ULL);
        d_fsk_done_moe_  = runtime_arena_->alloc_typed<uint32_t>(256ULL * 32ULL);
        OPTC_CK(cudaMemsetAsync(d_fsk_done_main_, 0, 256ULL * 32ULL * sizeof(uint32_t), st_main_));
        OPTC_CK(cudaMemsetAsync(d_fsk_done_moe_,  0, 256ULL * 32ULL * sizeof(uint32_t), st_main_));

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
            const size_t ctx_kv_rows = std::max(
                static_cast<size_t>(T_max),
                static_cast<size_t>(dflash_cfg_.n_layers) * static_cast<size_t>(B_spec));
            if (use_phase_union) {
                // Phase D: DFlash-2 context ingest scratch (runs strictly after forward_trunk / post-commit!)
                size_t uoff = 0ULL;
                d_ctx_proj_ = union_bump.template operator()<__nv_bfloat16>(uoff, static_cast<size_t>(T_max) * H_);
                d_ctx_kv_   = union_bump.template operator()<__nv_bfloat16>(uoff, ctx_kv_rows * c_kv);
            } else {
                d_ctx_proj_ = runtime_arena_->alloc_typed<__nv_bfloat16>(static_cast<size_t>(T_max) * H_);
                d_ctx_kv_   = runtime_arena_->alloc_typed<__nv_bfloat16>(ctx_kv_rows * c_kv);
            }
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
        const size_t kv_k_bytes = n * kv_k_bytes_per_tok();
        const size_t kv_v_bytes = n * kv_v_bytes_per_tok();
        const size_t sc_bytes  = (kv_mode_ == KvMode::FP16) ? 0ULL : (n * sizeof(float));
        const size_t idx_bytes = use_fp8_dsa_ ? (n * idx_d_ * sizeof(uint8_t))
                                              : (n * idx_d_ * sizeof(__half));
        const size_t idx_sc_bytes = use_fp8_dsa_ ? (n * sizeof(uint8_t)) : 0ULL;

        // Unified solo VMM growth guard: when 0 batch slots are active, evict/trim batch VMM & CoW caches
        // to 0 B so solo reaches full `max_ctx` (up to 1M); while batch slots are active, enforce VRAM ceiling.
        auto est_delta = [](const VmmLazyKvArena& a, size_t bytes) -> size_t {
            if (!a.is_valid() || bytes == 0) return 0ULL;
            const size_t cur = a.committed_bytes();
            if (bytes <= cur) return 0ULL;
            const size_t gran = a.is_vmm_active() ? a.granularity_bytes() : 1ULL;
            const size_t tgt  = std::min(a.reserved_bytes(), paged_kv_align_up_any(bytes, gran));
            return (tgt > cur) ? (tgt - cur) : 0ULL;
        };
        size_t total_delta = 0ULL;
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const QsaVmmLayerArenas& va = qsa_vmm_[static_cast<size_t>(q)];
            total_delta += est_delta(va.k_data,       kv_k_bytes);
            total_delta += est_delta(va.v_data,       kv_v_bytes);
            total_delta += est_delta(va.k_scales,     sc_bytes);
            total_delta += est_delta(va.v_scales,     sc_bytes);
            total_delta += est_delta(va.k_idx,        idx_bytes);
            total_delta += est_delta(va.k_idx_scales, idx_sc_bytes);
        }
        if (total_delta > 0ULL && !solo_vmm_growth_guard_locked(total_delta)) {
            throw std::runtime_error("NemoChonkRunner: solo VMM growth exceeds unified VRAM budget while batch slots active");
        }

        auto commit_one = [](VmmLazyKvArena& a, size_t bytes, const char* tag) {
            if (!a.is_valid() || bytes == 0) return;
            if (!a.ensure_committed(bytes)) {
                throw std::runtime_error(
                    std::string("NemoChonkRunner VMM commit failed (") + tag + "): " + a.last_error());
            }
        };

        for (int q = 0; q < n_qsa_layers_; ++q) {
            QsaVmmLayerArenas& va = qsa_vmm_[static_cast<size_t>(q)];
            commit_one(va.k_data,       kv_k_bytes,   "K_pages");
            commit_one(va.v_data,       kv_v_bytes,   "V_pages");
            commit_one(va.k_scales,     sc_bytes,     "K_scales");
            commit_one(va.v_scales,     sc_bytes,     "V_scales");
            commit_one(va.k_idx,        idx_bytes,    "K_idx");
            commit_one(va.k_idx_scales, idx_sc_bytes, "K_idx_scales");
        }
        vmm_committed_slots_ = aligned_slots;
    }

    // Release ALL solo QSA VMM physical memory (0 B committed; caller MUST synchronize streams first!).
    void trim_solo_vmm_kv_to_zero_locked() {
        if (!use_vmm_kv_ || qsa_vmm_.empty() || n_qsa_layers_ <= 0) return;
        for (int q = 0; q < n_qsa_layers_; ++q) {
            QsaVmmLayerArenas& va = qsa_vmm_[static_cast<size_t>(q)];
            if (va.k_data.is_valid())       (void)va.k_data.trim_to(0);
            if (va.v_data.is_valid())       (void)va.v_data.trim_to(0);
            if (va.k_scales.is_valid())     (void)va.k_scales.trim_to(0);
            if (va.v_scales.is_valid())     (void)va.v_scales.trim_to(0);
            if (va.k_idx.is_valid())        (void)va.k_idx.trim_to(0);
            if (va.k_idx_scales.is_valid()) (void)va.k_idx_scales.trim_to(0);
        }
        vmm_committed_slots_ = 0;
        inplace_prefix_.valid = false;
        inplace_prefix_.tokens.clear();
    }

    // Release trailing physical VMM segments above `keep_slots` (caller must sync streams first!).
    void trim_qsa_kv_vmm_locked(int keep_slots) {
        if (!use_vmm_kv_ || qsa_vmm_.empty() || n_qsa_layers_ <= 0) return;
        const int clamped = std::max(nemo_launch::kKvPageSize, std::min(keep_slots, max_ctx_));
        const int pages   = std::min(
            num_kv_pages_,
            (clamped + nemo_launch::kKvPageSize - 1) / nemo_launch::kKvPageSize);
        const size_t n = static_cast<size_t>(pages) * nemo_launch::kKvPageSize;
        const size_t kv_k_bytes = n * kv_k_bytes_per_tok();
        const size_t kv_v_bytes = n * kv_v_bytes_per_tok();
        const size_t sc_bytes  = (kv_mode_ == KvMode::FP16) ? 0ULL : (n * sizeof(float));
        const size_t idx_bytes = use_fp8_dsa_ ? (n * idx_d_ * sizeof(uint8_t))
                                              : (n * idx_d_ * sizeof(__half));
        const size_t idx_sc_bytes = use_fp8_dsa_ ? (n * sizeof(uint8_t)) : 0ULL;
        for (int q = 0; q < n_qsa_layers_; ++q) {
            QsaVmmLayerArenas& va = qsa_vmm_[static_cast<size_t>(q)];
            if (va.k_data.is_valid())       (void)va.k_data.trim_to(kv_k_bytes);
            if (va.v_data.is_valid())       (void)va.v_data.trim_to(kv_v_bytes);
            if (va.k_scales.is_valid())     (void)va.k_scales.trim_to(sc_bytes);
            if (va.v_scales.is_valid())     (void)va.v_scales.trim_to(sc_bytes);
            if (va.k_idx.is_valid())        (void)va.k_idx.trim_to(idx_bytes);
            if (va.k_idx_scales.is_valid()) (void)va.k_idx_scales.trim_to(idx_sc_bytes);
        }
        vmm_committed_slots_ = 0;
        if (inplace_prefix_.valid && static_cast<size_t>(inplace_prefix_.prefix_len) > n) {
            inplace_prefix_.valid = false;
            inplace_prefix_.tokens.clear();
        }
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

    size_t vmm_kv_committed_bytes() const noexcept {
        size_t res = 0, com = 0;
        vmm_kv_stats_bytes(res, com);
        return com;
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

    // Side-effect-free read-only check delegating directly to `BayesianSpecController::would_prefer_sam_const`
    // so mid-chunk SPEC_WHILE / WHILE polling NEVER mutates `decision_steps_` or interrupts prose!
    bool bayesian_would_prefer_sam_const(
        bool is_sampled,
        bool drafter_avail,
        int sam_avail_k,
        int sam_match_len,
        int budget
    ) const noexcept {
        if (!bayesian_spec_.config().bayesian_enabled || budget <= 0) return false;
        SpecStepQuery q{};
        q.is_sampled           = is_sampled;
        q.drafter_available    = drafter_avail;
        q.drafter_is_tree      = use_tree_dflash_;
        q.sam_available        = (sam_avail_k > 0);
        q.sam_available_k      = sam_avail_k;
        q.sam_match_len        = sam_match_len;
        q.max_tokens_remaining = budget;
        return bayesian_spec_.would_prefer_sam_const(q);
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

        OPTC_CK(cudaHostAlloc(&h_sam_stage_, sizeof(SamStageMapped), cudaHostAllocMapped));
        OPTC_CK(cudaHostGetDevicePointer(&d_sam_stage_, h_sam_stage_, 0));
        std::memset(h_sam_stage_, 0, sizeof(SamStageMapped));
    }

    void reset_track_d3b_step_state_locked() {
        if (d_stride_step_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
        }
        if (d_stride_prev_pos_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_stride_prev_pos_, 0xFF, sizeof(int32_t), st_main_));
        }
        if (d_idx_q_prev_valid_ != nullptr && n_qsa_layers_ > 0) {
            OPTC_CK(cudaMemsetAsync(d_idx_q_prev_valid_, 0, static_cast<size_t>(n_qsa_layers_) * sizeof(uint8_t), st_main_));
        }
        if (d_dflash_l4_topk_ != nullptr && idx_budget_ > 0) {
            OPTC_CK(cudaMemsetAsync(d_dflash_l4_topk_, 0xFF, static_cast<size_t>(idx_budget_) * sizeof(int32_t), st_main_));
        }
    }

    void sync_hydra_h0_to_main_locked() {
        if (hydra_h0_event_pending_) {
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_hydra_h0_done_, 0));
            hydra_h0_event_pending_ = false;
        }
    }

    void reset_live_state_locked() {
        sync_pending_restore_host_locked();
        sync_hydra_h0_to_main_locked();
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
        reset_track_d3b_step_state_locked();
        if (cold_kv_) {
            nemo_launch::reset_cold_kv_v2(cold_kv_.get(), st_main_, /*reset_step_idx=*/true);
        }
        cur_pos_ = 0;
        inplace_prefix_.valid = false;
        inplace_prefix_.tokens.clear();
        hydra_.invalidate_h0();
    }

    void destroy_graphs() {
        auto free_ge = [](cudaGraphExec_t& ge) {
            if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
        };
        free_ge(g_dec_greedy_exec_);
        free_ge(g_dec_sample_exec_);
        free_ge(g_while_greedy_exec_);
        free_ge(g_while_sample_exec_);
        free_ge(g_spec_greedy_exec_);
        free_ge(g_spec_sample_exec_);
        free_ge(g_spec_while_greedy_exec_);
        free_ge(g_spec_while_sample_exec_);
        for (int b = 0; b < kNumSamBuckets; ++b) {
            free_ge(g_sam_greedy_exec_[b]);
            free_ge(g_sam_sample_exec_[b]);
        }
        destroy_batch_graphs();
    }

    // ========================================================================
    // Core Forward Pass Helpers (Target EXL3 + DFlash-2 Drafter)
    // ========================================================================
    void run_exl3_linear_ws(
        const __half* X, const Exl3LinearW& W, __half* Y, int T,
        void* ws, size_t ws_bytes, cudaStream_t stream,
        nemo_launch::Exl3Epilogue epilogue = nemo_launch::Exl3Epilogue::NONE,
        float epilogue_param = 16.0f,
        bool force_decode_t64 = false,
        const int32_t* d_active_T = nullptr
    ) {
        if (W.is_mxfp4()) {
            OPTC_CK(nemo_launch::mxfp4_dense_gemm_f16_f16(
                X, W.mxfp4_q4, W.mxfp4_scales, Y, T, W.K, W.N,
                ws, ws_bytes, stream, epilogue, epilogue_param, optc_nemo_mxfp4_prefill_mode()));
            return;
        }
        if (W.is_bf16()) {
            OPTC_CK(nemo_launch::bf16_dense_gemm_f16_f16(
                X, W.bf16_w, Y, T, W.K, W.N,
                ws, ws_bytes, stream, epilogue, epilogue_param));
            return;
        }
        uint32_t* fsk_done = (ws == d_exl3_ws_moe_) ? d_fsk_done_moe_ : d_fsk_done_main_;
        const bool narrow_bm64 = !force_decode_t64 && (T > 64) && (W.N <= 1536) && optc_nemo_n7_exl3_narrow_bm64();
        cudaError_t err = nemo_launch::exl3_mul1_gemm_f16_f16(
            X, W.trellis, W.suh, W.svh, Y, T, W.K, W.N, W.bits_x2,
            ws, ws_bytes, stream, epilogue, epilogue_param, force_decode_t64, fsk_done, narrow_bm64, d_active_T);
        OPTC_CK(err);
    }

    void run_lm_head_f16_f32(const __half* X, float* Y, int T, cudaStream_t stream,
                             const int32_t* d_active_T = nullptr) {
        if (lm_head_.is_mxfp4()) {
            OPTC_CK(nemo_launch::mxfp4_dense_gemm_f16_f32(
                X, lm_head_.mxfp4_q4, lm_head_.mxfp4_scales, Y, T, H_, V_, d_exl3_ws_, exl3_ws_bytes_, stream));
        } else if (lm_head_.is_bf16()) {
            OPTC_CK(nemo_launch::bf16_dense_gemm_f16_f32(
                X, lm_head_.bf16_w, Y, T, H_, V_, d_exl3_ws_, exl3_ws_bytes_, stream));
        } else {
            OPTC_CK(nemo_launch::exl3_mul1_gemm_decode_f16_f32(
                X, lm_head_.trellis, lm_head_.suh, lm_head_.svh, Y, T, H_, V_,
                lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream, d_active_T));
        }
    }

    void run_lm_head_bf16_f32(const __nv_bfloat16* X, float* Y, int T, int K_in, cudaStream_t stream) {
        if (lm_head_.is_mxfp4()) {
            OPTC_CK(nemo_launch::mxfp4_dense_gemm_bf16_f32(
                X, lm_head_.mxfp4_q4, lm_head_.mxfp4_scales, Y, T, K_in, V_, d_exl3_ws_, exl3_ws_bytes_, stream));
        } else if (lm_head_.is_bf16()) {
            OPTC_CK(nemo_launch::bf16_dense_gemm_bf16_f32(
                X, lm_head_.bf16_w, Y, T, K_in, V_, d_exl3_ws_, exl3_ws_bytes_, stream));
        } else {
            OPTC_CK(nemo_launch::exl3_mul1_gemm_decode_bf16_f32(
                X, lm_head_.trellis, lm_head_.suh, lm_head_.svh, Y, T, K_in, V_,
                lm_head_.bits_x2, d_exl3_ws_, exl3_ws_bytes_, stream));
        }
    }

    void run_exl3_linear(
        const __half* X, const Exl3LinearW& W, __half* Y, int T, cudaStream_t stream,
        nemo_launch::Exl3Epilogue epilogue = nemo_launch::Exl3Epilogue::NONE,
        float epilogue_param = 16.0f,
        bool force_decode_t64 = false,
        const int32_t* d_active_T = nullptr
    ) {
        run_exl3_linear_ws(X, W, Y, T, d_exl3_ws_, exl3_ws_bytes_, stream, epilogue, epilogue_param, force_decode_t64, d_active_T);
    }

    enum class DsaIfKind : uint8_t {
        FULL_LAYER_L      = 0,
        EARLY_PREFETCH    = 1,
        RESIDENT_RESELECT = 2,
    };

    struct PendingDsaIfCapture {
        cudaGraph_t body_graph = nullptr;
        int         layer_idx  = 0;
        DsaIfKind   kind       = DsaIfKind::FULL_LAYER_L;
        bool        use_stride = false;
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
    void run_routed_moe_branch(
        const NemoChonkLayerW& L, int T, cudaStream_t moe_stream,
        bool skip_latent_down = false, const int32_t* d_active_T = nullptr,
        bool allow_i8reg = false
    ) {
        using namespace nemo_launch;

        const int  rtr_bit = (T == 1) ? 1 : (T <= 8 ? 2 : (T <= 16 ? 4 : 8));
        const bool use_async_router = !skip_latent_down && ((optc_nemo_async_router_mask() & rtr_bit) != 0);
        const bool use_n7_router_pf = (T >= 256) && ((optc_nemo_n7_small_proj_pf_mask() & 1) != 0);
        const __half* router_x = skip_latent_down ? d_x_norm_ : d_alt_resid_;

        if (use_async_router) {
            // Wave N5 Async #3: Overlap router_topk_csr (st_rtr_) || latent_down (moe_stream)
            // Both read ONLY d_alt_resid_ with completely disjoint scratch!
            OPTC_CK(cudaEventRecord(ev_rtr_fork_, moe_stream));
            OPTC_CK(cudaStreamWaitEvent(st_rtr_, ev_rtr_fork_, 0));
            if (use_n7_router_pf) {
                launch_n7_nemochonk_router_topk_csr_pf(
                    router_x, L.router_gate, L.router_biases, d_router_ws_,
                    d_moe_raw_exp_, d_moe_raw_w_, d_moe_U_active_,
                    d_moe_active_exp_, d_moe_tok_offsets_, d_moe_tok_ids_,
                    d_moe_tok_w_, d_moe_tok_slot_map_,
                    T, H_, E_, top_k_, RouterMode::DS3_SIGMOID_SCORE_BIAS, moe_routed_scale_, st_rtr_,
                    d_active_T, moe_prune_cfg_);
            } else {
                nemochonk_router_topk_csr(
                    router_x, L.router_gate, L.router_biases, d_router_ws_,
                    d_moe_raw_exp_, d_moe_raw_w_, d_moe_U_active_,
                    d_moe_active_exp_, d_moe_tok_offsets_, d_moe_tok_ids_,
                    d_moe_tok_w_, d_moe_tok_slot_map_,
                    T, H_, E_, top_k_, RouterMode::DS3_SIGMOID_SCORE_BIAS, moe_routed_scale_, st_rtr_,
                    d_active_T, moe_prune_cfg_);
            }
            if (d_sticky_accum_ != nullptr) {
                exl3_sticky_router_accum(d_moe_raw_exp_, T, top_k_, E_, d_active_T, d_sticky_accum_, st_rtr_);
            }
            OPTC_CK(cudaEventRecord(ev_rtr_join_, st_rtr_));

            const int32_t* exl3_at = (d_active_T != nullptr && optc_nemo_n8_dedc_propagate() && optc_nemo_n8_exl3_active_t()) ? d_active_T : nullptr;
            run_exl3_linear_ws(d_alt_resid_, L.latent_down, d_moe_lat_in_, T,
                               d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                               Exl3Epilogue::NONE, 16.0f, false, exl3_at);
            OPTC_CK(cudaStreamWaitEvent(moe_stream, ev_rtr_join_, 0));
        } else {
            if (use_n7_router_pf) {
                launch_n7_nemochonk_router_topk_csr_pf(
                    router_x, L.router_gate, L.router_biases, d_router_ws_,
                    d_moe_raw_exp_, d_moe_raw_w_, d_moe_U_active_,
                    d_moe_active_exp_, d_moe_tok_offsets_, d_moe_tok_ids_,
                    d_moe_tok_w_, d_moe_tok_slot_map_,
                    T, H_, E_, top_k_, RouterMode::DS3_SIGMOID_SCORE_BIAS, moe_routed_scale_, moe_stream,
                    d_active_T, moe_prune_cfg_);
            } else {
                nemochonk_router_topk_csr(
                    router_x, L.router_gate, L.router_biases, d_router_ws_,
                    d_moe_raw_exp_, d_moe_raw_w_, d_moe_U_active_,
                    d_moe_active_exp_, d_moe_tok_offsets_, d_moe_tok_ids_,
                    d_moe_tok_w_, d_moe_tok_slot_map_,
                    T, H_, E_, top_k_, RouterMode::DS3_SIGMOID_SCORE_BIAS, moe_routed_scale_, moe_stream,
                    d_active_T, moe_prune_cfg_);
            }
            if (d_sticky_accum_ != nullptr) {
                exl3_sticky_router_accum(d_moe_raw_exp_, T, top_k_, E_, d_active_T, d_sticky_accum_, moe_stream);
            }

            if (!skip_latent_down) {
                const int32_t* exl3_at = (d_active_T != nullptr && optc_nemo_n8_dedc_propagate() && optc_nemo_n8_exl3_active_t()) ? d_active_T : nullptr;
                run_exl3_linear_ws(d_alt_resid_, L.latent_down, d_moe_lat_in_, T,
                                   d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                                   Exl3Epilogue::NONE, 16.0f, false, exl3_at);
            }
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

        if (L.experts_w1.is_mxfp4() && L.experts_w2.is_mxfp4()) {
            const size_t w1_cap = static_cast<size_t>(T_max_) * static_cast<size_t>(top_k_) *
                                  static_cast<size_t>(moe_inter_) * sizeof(__half);
            OPTC_CK(mxfp4_moe_csr_w1_w2_f16(
                d_moe_lat_in_,
                L.experts_w1.mxfp4_q4, L.experts_w1.mxfp4_scales,
                L.experts_w2.mxfp4_q4, L.experts_w2.mxfp4_scales,
                csr_w1, d_moe_raw_exp_,
                d_moe_w1_out_, w1_cap, d_moe_w2_out_,
                T, top_k_, latent_dim_, moe_inter_,
                d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                relu2_clamp_scale_));
            latent_moe_reduce_rmsnorm(
                d_moe_w2_out_, d_moe_raw_w_, d_moe_tok_slot_map_,
                L.routed_expert_norm_w, d_moe_lat_out_,
                T, top_k_, latent_dim_, rms_norm_eps_, moe_stream,
                optc_nemo_n8_dedc_propagate() ? d_active_T : nullptr);
            run_exl3_linear_ws(d_moe_lat_out_, L.latent_up, d_ffn_out_, T,
                               d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream);
            return;
        }

        // Wave N5: Default OPTC_NANO_MOE_FUSED_W2_HAD_T_MIN=8 fuses W2.suh into W1 across B=8, B=16, and Prefill!
        const bool use_fused_w1_w2_had = (T >= optc_nemo_moe_fused_w2_had_t_min());
        const Exl3ExpertWeights* w1_next_suh = use_fused_w1_w2_had ? &w2_desc : nullptr;

        // Wave N7-BM128: Pure INT8-TC BM=128 MoE W1 -> W2 prefill (activates at T >= 2560 / >=24576 slots where avg tok/expert > 48!)
        bool n7_moe_ran = false;
        if ((T > 16) && use_fused_w1_w2_had && optc_nemo_n7_moe_i8tc_bm128() &&
            (d_moe_w1_row_amax_ != nullptr) && (max_slots_cur >= 24576) &&
            (L.experts_w1.bits_x2 >= 4 && L.experts_w1.bits_x2 <= 6) &&
            (L.experts_w2.bits_x2 >= 4 && L.experts_w2.bits_x2 <= 6)) {
            cudaError_t e_bm128 = exl3_mul1_moe_csr_i8tc_bm128_w1_w2_f16(
                d_moe_lat_in_, w1_desc, w2_desc, csr_w1,
                d_moe_w1_out_, d_moe_w1_row_amax_, d_moe_w2_out_,
                max_slots_cur, latent_dim_, moe_inter_,
                L.experts_w1.bits_x2, L.experts_w2.bits_x2,
                d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_);
            if (e_bm128 == cudaSuccess) {
                n7_moe_ran = true;
            } else if (e_bm128 != cudaErrorInvalidValue) {
                OPTC_CK(e_bm128);
            }
        }

        // Wave N7-1: Fused Block-128 INT8 MoE W1 -> W2 Prefill (0 B extra VRAM, 2x less W1->W2 HBM traffic,
        // 32x finer INT8 quant precision, 0 atomicMax, 0 quant_tile_win, single continuous W2 launch!)
        if (!n7_moe_ran && (T > 16) && use_fused_w1_w2_had && optc_nemo_n7_moe_blk128_i8() &&
            (max_slots_cur >= 2048) && (L.experts_w1.bits_x2 <= 10) && (L.experts_w2.bits_x2 <= 10)) {
            const size_t blk128_cap = static_cast<size_t>(T_max_) * static_cast<size_t>(top_k_) *
                                      static_cast<size_t>(moe_inter_) * sizeof(__half);
            cudaError_t e_n7 = exl3_mul1_moe_csr_w1_w2_blk128_i8_f16(
                d_moe_lat_in_, w1_desc, w2_desc, csr_w1,
                d_moe_w1_out_, blk128_cap, d_moe_w2_out_,
                max_slots_cur, latent_dim_, moe_inter_,
                L.experts_w1.bits_x2, L.experts_w2.bits_x2,
                d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_,
                optc_nemo_n7_moe_w1_bm128());
            if (e_n7 == cudaSuccess) {
                n7_moe_ran = true;
            } else if (e_n7 != cudaErrorInvalidValue) {
                OPTC_CK(e_n7);
            }
        }

        if (!n7_moe_ran) {
        // Zero-VRAM / 1-Pass MoE W2 row_amax handoff (prefill or batched-decode register-direct INT8-TC when W1 emits row_amax):
        const size_t w1_pq_need =
            align256(static_cast<size_t>(max_slots_cur) * static_cast<size_t>(latent_dim_)) +
            align256(static_cast<size_t>(max_slots_cur) * sizeof(float)) + (1ULL << 20);
        const bool w1_want_row_amax =
            use_fused_w1_w2_had && (d_moe_w1_row_amax_ != nullptr) &&
            (L.experts_w1.bits_x2 <= 10) && (L.experts_w2.bits_x2 <= 10) &&
            ((T > 16 && max_slots_cur >= 2048 && exl3_ws_moe_bytes_ >= w1_pq_need) ||
             (allow_i8reg && max_slots_cur <= 2048 && exl3_i8reg_active_for_slots(max_slots_cur)));
        float* const w1_out_amax = w1_want_row_amax ? d_moe_w1_row_amax_ : nullptr;
        bool w1_amax_emitted = false;

        {
            cudaError_t err = exl3_mul1_moe_csr_gemm_f16(
                d_moe_lat_in_, w1_desc, csr_w1, d_moe_w1_out_,
                max_slots_cur, latent_dim_, moe_inter_, L.experts_w1.bits_x2,
                d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_, /*x_is_pre_rotated=*/false,
                w1_next_suh, w1_out_amax, nullptr, moe_w2_prefill_mode_, &w1_amax_emitted, allow_i8reg);
            OPTC_CK(err);
        }
        const float* const w2_in_amax = w1_amax_emitted ? d_moe_w1_row_amax_ : nullptr;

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
                    nullptr, nullptr, w2_in_amax, moe_w2_prefill_mode_, nullptr, allow_i8reg);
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
                        nullptr, nullptr, nullptr, moe_w2_prefill_mode_, nullptr, allow_i8reg);
                    OPTC_CK(err);
                } else {
                    cudaError_t err = exl3_mul1_moe_csr_gemm_f16(
                        d_moe_w1_out_, w2_desc, csr_w2, d_moe_w2_out_,
                        max_slots_cur, moe_inter_, latent_dim_, L.experts_w2.bits_x2,
                        d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                        Exl3Epilogue::NONE, 16.0f, /*x_is_pre_rotated=*/false,
                        nullptr, nullptr, nullptr, moe_w2_prefill_mode_, nullptr, allow_i8reg);
                    OPTC_CK(err);
                }
            }
        }
        } // !n7_moe_ran

        latent_moe_reduce_rmsnorm(
            d_moe_w2_out_, d_moe_raw_w_, d_moe_tok_slot_map_,
            L.routed_expert_norm_w, d_moe_lat_out_,
            T, top_k_, latent_dim_, rms_norm_eps_, moe_stream,
            optc_nemo_n8_dedc_propagate() ? d_active_T : nullptr);

        const int32_t* exl3_at_up = (d_active_T != nullptr && optc_nemo_n8_dedc_propagate() && optc_nemo_n8_exl3_active_t()) ? d_active_T : nullptr;
        run_exl3_linear_ws(d_moe_lat_out_, L.latent_up, d_ffn_out_, T,
                           d_exl3_ws_moe_, exl3_ws_moe_bytes_, moe_stream,
                           Exl3Epilogue::NONE, 16.0f, false, exl3_at_up);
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
        bool is_sam_verify = false,
        int layer_beg = 0,
        int layer_end = -1,
        int cold_linear_pool_blks = 0,
        bool skip_embed = false,
        bool is_greedy_tree = false
    ) {
        using namespace nemo_launch;

        const int l_beg = std::max(0, layer_beg);
        const int l_end = (layer_end < 0 || layer_end > n_layers_) ? n_layers_ : layer_end;

        const bool sam_t64_i8tc   = optc_nemo_sam_t64_i8tc();
        const bool sam_exact_fp16 = is_sam_verify && (T <= 64) && !(sam_t64_i8tc && T > 32);
        const PrefillMode proj_pf_mode = (sam_exact_fp16 && T > 32) ? PrefillMode::FP16_TC : PrefillMode::AUTO;

        const bool use_taps = capture_taps && drafter_enabled_;
        const int  n_taps   = use_taps ? static_cast<int>(dflash_cfg_.target_layer_ids.size()) : 0;
        const NemoTapMode tap_mode = optc_nemo_tap_mode();
        const bool use_batched_proj = !has_mxfp4_weights_ && !has_non_exl3_weights_ &&
            optc_nemo_batched_proj() && (T <= 16 || optc_nemo_batched_proj_prefill());
        const int  m2s_bit = (T == 1) ? 1 : (T <= 8 ? 2 : (T <= 16 ? 4 : 8));
        const bool use_moe_2stream = (n_moe_layers_ > 0) && ((optc_nemo_moe_2stream_mask() & m2s_bit) != 0);
        const bool use_async_dsa   = ((optc_nemo_async_dsa_mask() & m2s_bit) != 0);
        const int32_t* scatter_pos_ptr  = is_tree_verify ? d_tree_plan_->kv_slot : d_pos_ids_;
        const int32_t* scatter_active_T = (is_tree_verify && d_tree_plan_ != nullptr)
                                              ? &d_tree_plan_->size : nullptr;
        const bool use_stride_kv   = (kv_retrieve_stride_ > 1) && (prefill_kv_len == 0) && !is_sam_verify &&
                                     (T <= stride_topk_cap_) && (d_dsa_topk_prev_ != nullptr);
        const bool use_cold_kv     = cold_kv_enabled_ && (cold_kv_ != nullptr);
        // NOTE: L-3/L-4 early `st_dsa_` tap reads `d_streams_` 3-4 layers before Layer L and blends
        // `0.5 * q_early + 0.5 * q_prev`. This is lossless ONLY under Cold-KV prefetch (`use_cold_kv && cold_kv_prefetch_`)
        // because early `st_dsa_` solely guides async PCIe prefetch (`st_io_`), while Layer L re-scores exact `q_L`
        // over all resident blocks (`score_resident_fp8`). Standalone VRAM-resident decode (`!use_cold_kv`) already
        // holds 100% of KV in VRAM and overlaps exact Layer-L `st_dsa_` with QSA QKV (`use_async_dsa`); enabling
        // approximate L-3/L-4 early `st_dsa_` without Layer-L rescoring would degrade VRAM-resident accuracy!
        const bool use_cold_prefetch = use_cold_kv && cold_kv_prefetch_ && use_fp8_dsa_ &&
                                       (prefill_kv_len == 0) && !is_sam_verify &&
                                       (T <= cold_early_cap_) &&
                                       (T <= nemo_launch::cold_kv_v2_max_bs(cold_kv_.get()));
        int early_dsa_in_flight_q  = -1;

        // 0) Wide Residual ExpandStreams: broadcast BF16 embed_tokens[tok] -> [T, 3, H] FP32
        if (!skip_embed) {
            const int32_t* tok_in_ptr = is_tree_verify ? d_tree_plan_->token_ids : d_tok_in_;
            if (vb1_embed_) {
                nemo_launch::launch_vb1_embed_expand_3stream(vb1_embed_.get(), tok_in_ptr, d_streams_, T, stream);
            } else {
                nemo_launch::launch_embed_expand_3stream(
                    d_embed_w_, tok_in_ptr, d_streams_, T, H_, V_, stream);
            }
        }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        // Wave N5 Async #2 + Track D3b StrideKV: Evaluate `over && (stride<=1 || step%stride==0)` ONCE per step!
        if (dsa_cond_handles != nullptr && dsa_cond_handles->count > 0 && use_fp8_dsa_ && prefill_kv_len == 0) {
            nemo_launch::launch_set_dsa_cond_handles(
                is_tree_verify ? d_tree_plan_->abs_pos : d_pos_ids_,
                is_tree_verify ? &d_tree_plan_->size : nullptr,
                T, idx_budget_, *dsa_cond_handles, stream,
                use_stride_kv ? kv_retrieve_stride_ : 1,
                use_stride_kv ? d_stride_step_ : nullptr,
                use_stride_kv ? d_stride_prev_pos_ : nullptr,
                use_cold_kv ? nemo_launch::cold_kv_v2_xfer_counts(cold_kv_.get()) : nullptr);
        }
#endif

        // 0b) Entry-Layer (`l_beg`) Pre-Attention Read (+ Shortcut-MoE Dual Read if `layers_[l_beg]` is MoE)
        if (l_beg < l_end) {
            const NemoChonkLayerW& L0 = layers_[static_cast<size_t>(l_beg)];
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

        // 1) Hybrid Trunk `[l_beg .. l_end)` (Fused WideResidual + Horizontal Batched EXL3 + 2-Stream MoE)
        // Strict 0-overhead gating: pass `moe_active_T` ONLY when DEDC or tree geometry can emit `sz < T`!
        const bool tree_dedc_active = is_tree_verify && drafter_enabled_ && (d_tree_plan_ != nullptr) &&
            optc_nemo_dflash_tree_dedc_params(T, is_greedy_tree).active_for(T);
        const bool tree_tau_can_prune = is_tree_verify && drafter_enabled_ && (d_tree_plan_ != nullptr) &&
            optc_nemo_tree_geom_can_short(dflash_cfg_.block_size - 1, T, dflash_tree_max_depth_, dflash_tree_max_width_);
        const int32_t* moe_active_T = (tree_dedc_active || tree_tau_can_prune)
                                          ? &d_tree_plan_->size : nullptr;
        const int32_t* ops_active_T = (moe_active_T != nullptr && optc_nemo_n8_dedc_propagate())
                                          ? moe_active_T : nullptr;
        const int32_t* exl3_active_T = (ops_active_T != nullptr && optc_nemo_n8_exl3_active_t())
                                          ? ops_active_T : nullptr;
        for (int l = l_beg; l < l_end; ++l) {
            const NemoChonkLayerW& L = layers_[static_cast<size_t>(l)];

            // 1a) Lever #2: On Shortcut-MoE layers, fork `st_moe_` right after pre-layer dual read
            //     so Routed-MoE overlaps with Mixer + Shared FFN (100% CUDA-Graph capture safe!).
            if (L.ffn == FfnKind::MOE && use_moe_2stream) {
                OPTC_CK(cudaEventRecord(ev_fork_, stream));
                OPTC_CK(cudaStreamWaitEvent(st_moe_, ev_fork_, 0));
                run_routed_moe_branch(L, T, st_moe_, /*skip_latent_down=*/false, moe_active_T);
                OPTC_CK(cudaEventRecord(ev_join_, st_moe_));
            }

            // 1b) Mixer (`GDP` or `SPARSE_MQA`) on `stream` (reads `d_x_norm_` -> writes `d_attn_out_`)
            if (L.mixer == MixerKind::GDP) {
                GdpLayerState& gs = gdp_state_[static_cast<size_t>(L.gdp_idx)];

                if (!is_tree_verify && !is_sam_verify && !is_spec_verify &&
                    gdp_sub_cap_ > 0 && T > gdp_sub_cap_) {
                    // Wave N8-P2: Sub-chunk GDP prefill at `<= gdp_sub_cap_` (2048) to keep GDP scratch ~277 MiB!
                    // `gs.conv_live` & `gs.S_live` carry recurrent state seamlessly across sub-chunks.
                    for (int t0 = 0; t0 < T; t0 += gdp_sub_cap_) {
                        const int nt = std::min(gdp_sub_cap_, T - t0);
                        const __half* x_sub = d_x_norm_ + static_cast<size_t>(t0) * static_cast<size_t>(H_);
                        __half*       o_sub = d_attn_out_ + static_cast<size_t>(t0) * static_cast<size_t>(H_);

                        if (use_batched_proj) {
                            Exl3BatchedProjItemHalf items[4] = {
                                {L.q_proj.trellis,      L.q_proj.suh,      L.q_proj.svh,      nullptr, d_gdp_q_raw_, L.q_proj.N,      L.q_proj.bits_x2},
                                {L.k_proj.trellis,      L.k_proj.suh,      L.k_proj.svh,      nullptr, d_gdp_k_raw_, L.k_proj.N,      L.k_proj.bits_x2},
                                {L.v_proj.trellis,      L.v_proj.suh,      L.v_proj.svh,      nullptr, d_gdp_v_raw_, L.v_proj.N,      L.v_proj.bits_x2},
                                {L.o_gate_proj.trellis, L.o_gate_proj.suh, L.o_gate_proj.svh, nullptr, d_gdp_z_,     L.o_gate_proj.N, L.o_gate_proj.bits_x2},
                            };
                            cudaError_t err = exl3_mul1_gemm_batched_proj_f16(
                                x_sub, items, 4, nt, H_, d_exl3_ws_, exl3_ws_bytes_, stream, proj_pf_mode);
                            OPTC_CK(err);
                        } else {
                            run_exl3_linear(x_sub, L.q_proj,      d_gdp_q_raw_, nt, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                            run_exl3_linear(x_sub, L.k_proj,      d_gdp_k_raw_, nt, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                            run_exl3_linear(x_sub, L.v_proj,      d_gdp_v_raw_, nt, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                            run_exl3_linear(x_sub, L.o_gate_proj, d_gdp_z_,     nt, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                        }
                        if (tl_loaded_ && L.has_tl_gate()) {
                            nemo_launch::launch_nemo_rank1_add_f16_inplace(
                                x_sub, d_gdp_z_, L.tl_gate_a, L.tl_gate_b,
                                nullptr, d_tl_solo_scale_, 0.0f,
                                nt, H_, gdp_h_ * gdp_dv_, H_, gdp_h_ * gdp_dv_, 0, stream);
                        }

                        if (nt >= 256 && ((optc_nemo_n7_small_proj_pf_mask() & 2) != 0)) {
                            launch_n7_small_fp16_proj_dual_pf(
                                x_sub,
                                L.beta_proj,  d_gdp_b_, gdp_h_ * gdp_p_,
                                L.decay_proj, d_gdp_a_, gdp_h_,
                                nt, H_, stream);
                        } else {
                            small_fp16_proj_dual(
                                x_sub,
                                L.beta_proj,  d_gdp_b_, gdp_h_ * gdp_p_,
                                L.decay_proj, d_gdp_a_, gdp_h_,
                                nt, H_, stream);
                        }

                        gdp_causal_conv1d_silu(
                            d_gdp_q_raw_, d_gdp_k_raw_, d_gdp_v_raw_,
                            L.conv1d_w, nullptr,
                            gs.conv_live, gs.conv_live, nullptr,
                            d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                            nt, gdp_dq_, gdp_dk_tot_, gdp_dv_tot_, stream);

                        if (nt <= 16) {
                            gdp_decode_fused(
                                d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                                d_gdp_z_, d_gdp_b_, d_gdp_a_,
                                L.A_log, L.dt_bias, L.o_norm_w,
                                gs.S_live, gs.S_live, nullptr,
                                d_gdp_o_in_, nt, gdp_h_, rms_norm_eps_, false, 0.0f, stream);
                        } else {
                            gdp_prefill_chunked(
                                d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                                d_gdp_z_, d_gdp_b_, d_gdp_a_,
                                L.A_log, L.dt_bias, L.o_norm_w,
                                gs.S_live, gs.S_live,
                                d_gdp_o_in_, d_gdp_ws_, nt, gdp_h_, rms_norm_eps_, false, 0.0f, stream);
                        }

                        run_exl3_linear(d_gdp_o_in_, L.o_proj, o_sub, nt, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16);
                        if (tl_loaded_ && L.has_tl_o()) {
                            nemo_launch::launch_nemo_rank1_add_f16_inplace(
                                d_gdp_o_in_, o_sub, L.tl_o_a, L.tl_o_b,
                                nullptr, d_tl_solo_scale_, 0.0f,
                                nt, gdp_h_ * gdp_dv_, H_, gdp_h_ * gdp_dv_, H_, 0, stream);
                        }
                        if (tl_loaded_ && L.has_tl_res()) {
                            nemo_launch::launch_nemo_rank1_add_f16_inplace(
                                x_sub, o_sub, L.tl_res_a, L.tl_res_b,
                                nullptr, d_tl_solo_scale_, 0.0f,
                                nt, H_, H_, H_, H_, 0, stream);
                        }
                    }
                } else {
                    if (use_batched_proj) {
                        Exl3BatchedProjItemHalf items[4] = {
                            {L.q_proj.trellis,      L.q_proj.suh,      L.q_proj.svh,      nullptr, d_gdp_q_raw_, L.q_proj.N,      L.q_proj.bits_x2},
                            {L.k_proj.trellis,      L.k_proj.suh,      L.k_proj.svh,      nullptr, d_gdp_k_raw_, L.k_proj.N,      L.k_proj.bits_x2},
                            {L.v_proj.trellis,      L.v_proj.suh,      L.v_proj.svh,      nullptr, d_gdp_v_raw_, L.v_proj.N,      L.v_proj.bits_x2},
                            {L.o_gate_proj.trellis, L.o_gate_proj.suh, L.o_gate_proj.svh, nullptr, d_gdp_z_,     L.o_gate_proj.N, L.o_gate_proj.bits_x2},
                        };
                        cudaError_t err = exl3_mul1_gemm_batched_proj_f16(
                            d_x_norm_, items, 4, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream, proj_pf_mode, exl3_active_T);
                        OPTC_CK(err);
                    } else {
                        run_exl3_linear(d_x_norm_, L.q_proj,      d_gdp_q_raw_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                        run_exl3_linear(d_x_norm_, L.k_proj,      d_gdp_k_raw_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                        run_exl3_linear(d_x_norm_, L.v_proj,      d_gdp_v_raw_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                        run_exl3_linear(d_x_norm_, L.o_gate_proj, d_gdp_z_,     T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                    }
                    if (tl_loaded_ && L.has_tl_gate()) {
                        nemo_launch::launch_nemo_rank1_add_f16_inplace(
                            d_x_norm_, d_gdp_z_, L.tl_gate_a, L.tl_gate_b,
                            nullptr, d_tl_solo_scale_, 0.0f,
                            T, H_, gdp_h_ * gdp_dv_, H_, gdp_h_ * gdp_dv_, 0, stream, ops_active_T);
                    }

                    // Lever #5 / Wave N7-4b: Fused dual small_proj (`beta + decay` in 1 launch!)
                    if (T >= 256 && ((optc_nemo_n7_small_proj_pf_mask() & 2) != 0)) {
                        launch_n7_small_fp16_proj_dual_pf(
                            d_x_norm_,
                            L.beta_proj,  d_gdp_b_, gdp_h_ * gdp_p_,
                            L.decay_proj, d_gdp_a_, gdp_h_,
                            T, H_, stream);
                    } else {
                        small_fp16_proj_dual(
                            d_x_norm_,
                            L.beta_proj,  d_gdp_b_, gdp_h_ * gdp_p_,
                            L.decay_proj, d_gdp_a_, gdp_h_,
                            T, H_, stream, ops_active_T);
                    }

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

                    run_exl3_linear(d_gdp_o_in_, L.o_proj, d_attn_out_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                    if (tl_loaded_ && L.has_tl_o()) {
                        nemo_launch::launch_nemo_rank1_add_f16_inplace(
                            d_gdp_o_in_, d_attn_out_, L.tl_o_a, L.tl_o_b,
                            nullptr, d_tl_solo_scale_, 0.0f,
                            T, gdp_h_ * gdp_dv_, H_, gdp_h_ * gdp_dv_, H_, 0, stream, ops_active_T);
                    }
                    if (tl_loaded_ && L.has_tl_res()) {
                        nemo_launch::launch_nemo_rank1_add_f16_inplace(
                            d_x_norm_, d_attn_out_, L.tl_res_a, L.tl_res_b,
                            nullptr, d_tl_solo_scale_, 0.0f,
                            T, H_, H_, H_, H_, 0, stream, ops_active_T);
                    }
                }
            } else {
                QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(L.qsa_idx)];
                int32_t* d_topk_dst = use_stride_kv
                    ? (d_dsa_topk_prev_ + static_cast<size_t>(L.qsa_idx) * stride_topk_layer_elems_)
                    : d_dsa_topk_;
                const bool has_early_flight = (early_dsa_in_flight_q == L.qsa_idx);
                if (has_early_flight) {
                    // Join L_tap st_dsa_ & st_io_ (launched 3-4 layers ago -> 0 us stall!) before touching
                    // d_idx_* / d_dsa_scores_ or allocating the <=5 active tail micro-pages in Hot-LRU!
                    OPTC_CK(cudaStreamWaitEvent(stream, ev_dsa_join_, 0));
                    launch_cold_kv_v2_wait_io(cold_kv_.get(), L.qsa_idx, stream);
                    early_dsa_in_flight_q = -1;
                }
                const bool cold_split_scatter = use_cold_kv && (prefill_kv_len == 0) && has_early_flight &&
                                                (T <= nemo_launch::cold_kv_v2_max_scatter_T(cold_kv_.get()));
                if (cold_split_scatter) {
                    // Pin/allocate active tail micro-pages BEFORE score_resident_fp8 runs on st_dsa_ so
                    // newly-written self-token(s) & Tree-DFlash2 ancestors are 100% resident and scored with true q_L!
                    launch_cold_kv_v2_prepare_scatter(
                        cold_kv_.get(), L.qsa_idx, scatter_pos_ptr,
                        /*d_req_ids=*/nullptr, /*d_req_bases=*/nullptr, T, stream, scatter_active_T);
                }
                // Non-tapped Cold-KV layers (SAM burst / layers without L_tap) resolve inline on `stream` inside If(over)
                // before scatter pins tail blocks, so serialize DSA on `stream` for those layers (0 layers on 40L Nano!).
                const bool layer_async_dsa = use_async_dsa && !(use_cold_kv && (prefill_kv_len == 0) && !has_early_flight);
                cudaStream_t dsa_st = layer_async_dsa ? st_dsa_ : stream;

                if (layer_async_dsa) {
                    // Wave N5 Async #2: Fork 5-step DSA chain onto st_dsa_ || QSA QKV + kv_scatter on stream!
                    OPTC_CK(cudaEventRecord(ev_dsa_fork_, stream));
                    OPTC_CK(cudaStreamWaitEvent(st_dsa_, ev_dsa_fork_, 0));
                }

                // DSA Lightning Indexer: LayerNorm -> fused triple (`wq_b + wk + weights`) -> K_idx scatter (UNCONDITIONAL!)
                dsa_layernorm(
                    d_x_norm_, L.idx_q_in_norm_w, L.idx_q_in_norm_b, d_idx_x_, T, H_, dsa_norm_eps_, dsa_st);
                if (T >= 256 && ((optc_nemo_n7_small_proj_pf_mask() & 4) != 0)) {
                    launch_n7_small_fp16_proj_triple_pf(
                        d_idx_x_,
                        L.idx_wq_b,      d_idx_q_,     idx_h_ * idx_d_,
                        L.idx_wk,        d_idx_k_raw_, idx_d_,
                        L.idx_weights_w, d_idx_w_,     idx_h_,
                        T, H_, dsa_st);
                } else {
                    small_fp16_proj_triple(
                        d_idx_x_,
                        L.idx_wq_b,      d_idx_q_,     idx_h_ * idx_d_,
                        L.idx_wk,        d_idx_k_raw_, idx_d_,
                        L.idx_weights_w, d_idx_w_,     idx_h_,
                        T, H_, dsa_st, ops_active_T);
                }
                if (use_cold_prefetch && d_idx_q_prev_ != nullptr && T <= cold_early_cap_) {
                    __half* q_prev_l = d_idx_q_prev_ +
                        static_cast<size_t>(L.qsa_idx) * static_cast<size_t>(cold_early_cap_) * idx_h_ * idx_d_;
                    launch_nemo_save_q_idx_prev(
                        d_idx_q_, q_prev_l, d_idx_q_prev_valid_ + L.qsa_idx,
                        T * idx_h_ * idx_d_, dsa_st);
                }
                if (use_fp8_dsa_) {
                    dsa_k_ln_quant_scatter_fp8(
                        d_idx_k_raw_, L.idx_k_norm_w, L.idx_k_norm_b,
                        kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                        d_page_table_, scatter_pos_ptr, T, dsa_norm_eps_, dsa_st, scatter_active_T);
                } else {
                    dsa_knorm_scatter(
                        d_idx_k_raw_, L.idx_k_norm_w, L.idx_k_norm_b,
                        kv.K_idx_pages, d_page_table_, scatter_pos_ptr, T, dsa_norm_eps_, dsa_st, scatter_active_T);
                }

                // DSA scoring + Top-K (chunk-0 skip on prefill; cudaGraphCondTypeIf on decode/tree graphs!)
                const float idx_scale = 1.0f / std::sqrt(static_cast<float>(idx_h_ * idx_d_));
                if (use_fp8_dsa_) {
                    if (prefill_kv_len > 0) {
                        if (prefill_kv_len > idx_budget_) {
                            const bool use_n7_dsa_pf = optc_nemo_n7_dsa_score_bq64();
                            const bool use_fp16_sc   = use_n7_dsa_pf && optc_nemo_n7_dsa_fp16_scores();
                            const size_t cap_elems   = use_fp16_sc ? (dsa_score_buf_floats_ * 2ULL) : dsa_score_buf_floats_;
                            const int stride_even = (prefill_kv_len + 1) & ~1;
                            const int score_stride_pf =
                                (static_cast<size_t>(stride_even) <= cap_elems) ? stride_even : prefill_kv_len;
                            int batch_pf = static_cast<int>(cap_elems / static_cast<size_t>(score_stride_pf));
                            if (use_n7_dsa_pf && batch_pf >= 64) batch_pf &= ~63;
                            else if (batch_pf >= 32) batch_pf &= ~31;
                            batch_pf = std::max(1, std::min(T, batch_pf));
                            for (int t0 = 0; t0 < T; t0 += batch_pf) {
                                const int nt = std::min(batch_pf, T - t0);
                                if (use_n7_dsa_pf) {
                                    launch_n7_dsa_score_and_topk_fp8(
                                        d_idx_q_ + static_cast<size_t>(t0) * idx_h_ * idx_d_,
                                        d_idx_w_ + static_cast<size_t>(t0) * idx_h_,
                                        kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                                        d_page_table_, d_pos_ids_ + t0,
                                        d_dsa_scores_, d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                                        nt, prefill_kv_len, score_stride_pf, idx_budget_, idx_scale,
                                        use_fp16_sc, dsa_st);
                                } else {
                                    dsa_indexer_score_and_topk_fp8(
                                        d_idx_q_ + static_cast<size_t>(t0) * idx_h_ * idx_d_,
                                        d_idx_w_ + static_cast<size_t>(t0) * idx_h_,
                                        kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                                        d_page_table_, d_pos_ids_ + t0,
                                        d_dsa_scores_, d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                                        nt, prefill_kv_len, score_stride_pf, idx_budget_, idx_scale, dsa_st);
                                }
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
                        pending_dsa_ifs->push_back(PendingDsaIfCapture{
                            if_np.conditional.phGraph_out[0],
                            l,
                            has_early_flight ? DsaIfKind::RESIDENT_RESELECT : DsaIfKind::FULL_LAYER_L,
                            use_stride_kv});
#endif
                    } else if (has_early_flight) {
                        // Track D3b DeepSelect v2: Cold-skipping resident reselection (tail micro-pages already pinned!)
                        if (is_tree_verify) {
                            launch_cold_kv_v2_score_resident_fp8(
                                cold_kv_.get(), L.qsa_idx,
                                d_idx_q_, d_idx_w_,
                                kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                                d_page_table_, /*page_table_stride=*/0,
                                nullptr, d_tree_plan_,
                                /*d_req_bases=*/nullptr, d_dsa_scores_,
                                T, max_ctx_, max_ctx_, idx_scale, dsa_st);
                            dsa_topk_select_tree_plan(
                                d_dsa_scores_, d_tree_plan_, d_topk_dst,
                                T, max_ctx_, idx_budget_, /*emit_short_identity=*/false, dsa_st);
                        } else {
                            for (int t0 = 0; t0 < T; t0 += dsa_score_batch_) {
                                const int nt = std::min(dsa_score_batch_, T - t0);
                                launch_cold_kv_v2_score_resident_fp8(
                                    cold_kv_.get(), L.qsa_idx,
                                    d_idx_q_ + static_cast<size_t>(t0) * idx_h_ * idx_d_,
                                    d_idx_w_ + static_cast<size_t>(t0) * idx_h_,
                                    kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                                    d_page_table_, /*page_table_stride=*/0,
                                    d_pos_ids_ + t0, nullptr,
                                    /*d_req_bases=*/nullptr, d_dsa_scores_,
                                    nt, max_ctx_, max_ctx_, idx_scale, dsa_st);
                                dsa_topk_select_dev_pos(
                                    d_dsa_scores_, d_pos_ids_ + t0,
                                    d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                                    nt, max_ctx_, idx_budget_, dsa_st);
                            }
                        }
                    } else if (is_tree_verify) {
                        dsa_indexer_score_fp8_tree_plan(
                            d_idx_q_, d_idx_w_, kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                            d_page_table_, d_tree_plan_, d_dsa_scores_,
                            T, max_ctx_, max_ctx_, idx_budget_, idx_scale, dsa_st);
                        dsa_topk_select_tree_plan(
                            d_dsa_scores_, d_tree_plan_, d_topk_dst,
                            T, max_ctx_, idx_budget_, /*emit_short_identity=*/false, dsa_st);
                        if (use_cold_kv) {
                            const int tile_bs = std::max(1, std::min(
                                nemo_launch::cold_kv_v2_max_bs(cold_kv_.get()),
                                std::max(1, nemo_launch::cold_kv_v2_hot_cap(cold_kv_.get()) / std::max(1, idx_budget_))));
                            for (int t0 = 0; t0 < T; t0 += tile_bs) {
                                const int nt = std::min(tile_bs, T - t0);
                                if (nemo_launch::cold_kv_v2_tier3_enabled(cold_kv_.get())) {
                                    if (!nemo_launch::cold_kv_v2_stage_tier3_device_blocks(
                                            cold_kv_.get(), L.qsa_idx,
                                            d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                                            nullptr, nullptr,
                                            nt * idx_budget_, /*is_positions=*/true, dsa_st)) {
                                        throw std::runtime_error("NemochonkRunner: Tier-3 Cold-KV staging failed (tree DSA)");
                                    }
                                }
                                launch_cold_kv_v2_prefetch_plan(
                                    cold_kv_.get(), L.qsa_idx,
                                    d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                                    nullptr, nullptr, nt, idx_budget_, dsa_st,
                                    use_stride_kv ? kv_retrieve_stride_ : 1,
                                    use_stride_kv ? d_stride_step_ : nullptr,
                                    /*run_update_price=*/false, /*record_event=*/false);
                                launch_cold_kv_v2_io_on_stream(cold_kv_.get(), L.qsa_idx, dsa_st);
                            }
                        }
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
                                d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                                nt, max_ctx_, idx_budget_, dsa_st);
                        }
                        if (use_cold_kv) {
                            const int tile_bs = std::max(1, std::min(
                                nemo_launch::cold_kv_v2_max_bs(cold_kv_.get()),
                                std::max(1, nemo_launch::cold_kv_v2_hot_cap(cold_kv_.get()) / std::max(1, idx_budget_))));
                            for (int t0 = 0; t0 < T; t0 += tile_bs) {
                                const int nt = std::min(tile_bs, T - t0);
                                if (nemo_launch::cold_kv_v2_tier3_enabled(cold_kv_.get())) {
                                    if (!nemo_launch::cold_kv_v2_stage_tier3_device_blocks(
                                            cold_kv_.get(), L.qsa_idx,
                                            d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                                            nullptr, nullptr,
                                            nt * idx_budget_, /*is_positions=*/true, dsa_st)) {
                                        throw std::runtime_error("NemochonkRunner: Tier-3 Cold-KV staging failed (tree DSA)");
                                    }
                                }
                                launch_cold_kv_v2_prefetch_plan(
                                    cold_kv_.get(), L.qsa_idx,
                                    d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                                    nullptr, nullptr, nt, idx_budget_, dsa_st,
                                    use_stride_kv ? kv_retrieve_stride_ : 1,
                                    use_stride_kv ? d_stride_step_ : nullptr,
                                    /*run_update_price=*/false, /*record_event=*/false);
                                launch_cold_kv_v2_io_on_stream(cold_kv_.get(), L.qsa_idx, dsa_st);
                            }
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
                            d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                            nt, max_ctx_, idx_budget_, dsa_st);
                    }
                }

                if (optc_nemo_dflash_l4_sparse() && d_dflash_l4_topk_ != nullptr &&
                    L.qsa_idx == n_qsa_layers_ - 1) {
                    if (prefill_kv_len > idx_budget_) {
                        nemo_launch::launch_nemo_copy_dsa_topk_win_row(
                            d_topk_dst, nullptr, nullptr, nullptr, d_dflash_l4_topk_,
                            idx_budget_, T, T - 1, dsa_st);
                    } else if (prefill_kv_len == 0 && T == 1 && !is_spec_verify && !is_sam_verify &&
                               (dsa_cond_handles == nullptr || pending_dsa_ifs == nullptr)) {
                        nemo_launch::launch_nemo_copy_dsa_topk_win_row(
                            d_topk_dst, nullptr, nullptr, nullptr, d_dflash_l4_topk_,
                            idx_budget_, 1, 0, dsa_st);
                    }
                }

                if (layer_async_dsa) {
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
                        d_x_norm_, items, 3, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream, proj_pf_mode, exl3_active_T);
                    OPTC_CK(err);
                } else {
                    run_exl3_linear(d_x_norm_, L.q_proj, d_qsa_q_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                    run_exl3_linear(d_x_norm_, L.k_proj, d_qsa_k_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                    run_exl3_linear(d_x_norm_, L.v_proj, d_qsa_v_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                }

                if (use_cold_kv) {
                    if (nemo_launch::cold_kv_v2_tier3_enabled(cold_kv_.get())) {
                        if (!nemo_launch::cold_kv_v2_stage_tier3_device_blocks(
                                cold_kv_.get(), L.qsa_idx, scatter_pos_ptr, nullptr, nullptr, T,
                                /*is_positions=*/true, stream)) {
                            throw std::runtime_error("NemochonkRunner: Tier-3 Cold-KV staging failed (scatter)");
                        }
                    }
                    if (cold_linear_pool_blks > 0) {
                        launch_cold_kv_v2_scatter_linear(
                            cold_kv_.get(), L.qsa_idx, d_qsa_k_, d_qsa_v_, scatter_pos_ptr, T, stream, scatter_active_T);
                    } else if (cold_split_scatter) {
                        launch_cold_kv_v2_scatter_prepared(
                            cold_kv_.get(), L.qsa_idx, d_qsa_k_, d_qsa_v_, scatter_pos_ptr, T, stream, scatter_active_T);
                    } else {
                        launch_cold_kv_v2_scatter(
                            cold_kv_.get(), L.qsa_idx, d_qsa_k_, d_qsa_v_,
                            scatter_pos_ptr, /*d_req_ids=*/nullptr, /*d_req_bases=*/nullptr, T, stream, scatter_active_T);
                    }
                } else if (kv_mode_ == KvMode::FP16) {
                    nope_mqa_kv_scatter(
                        d_qsa_k_, d_qsa_v_,
                        kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr, nullptr, nullptr,
                        d_page_table_, scatter_pos_ptr, T, stream, scatter_active_T);
                } else if (kv_mode_ == KvMode::K8V8) {
                    nope_mqa_kv_scatter(
                        d_qsa_k_, d_qsa_v_,
                        nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8, kv.K_scales, kv.V_scales,
                        d_page_table_, scatter_pos_ptr, T, stream, scatter_active_T);
                } else if (kv_mode_ == KvMode::DEFECT) {
                    nope_mqa_kv_scatter_defect(
                        d_qsa_k_, d_qsa_v_,
                        kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                        d_page_table_, scatter_pos_ptr, T, stream, kv.defect_cb_k, scatter_active_T);
                } else if (kv_mode_ == KvMode::NVFP4) {
                    nope_mqa_kv_scatter_nvfp4(
                        d_qsa_k_, d_qsa_v_,
                        kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                        d_page_table_, scatter_pos_ptr, T, stream, scatter_active_T);
                } else if (kv_mode_ == KvMode::K6V4) {
                    nope_mqa_kv_scatter_k6v4(
                        d_qsa_k_, d_qsa_v_,
                        kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                        d_page_table_, scatter_pos_ptr, T, stream, scatter_active_T);
                } else {
                    nope_mqa_kv_scatter_k4v4(
                        d_qsa_k_, d_qsa_v_,
                        kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                        d_page_table_, scatter_pos_ptr, T, stream, scatter_active_T);
                }

                if (layer_async_dsa) {
                    OPTC_CK(cudaStreamWaitEvent(stream, ev_dsa_join_, 0));
                }

                // StrideKV self-token safety: on odd reuse steps, always include newly-written self-token(s)!
                if (prefill_kv_len == 0 && use_stride_kv) {
                    if (is_tree_verify) {
                        launch_nemo_stride_patch_self_tokens_tree_plan(
                            d_topk_dst, d_tree_plan_, d_stride_step_, d_stride_prev_pos_,
                            T, idx_budget_, kv_retrieve_stride_, /*force_patch=*/false, stream);
                    } else {
                        launch_nemo_stride_patch_self_tokens(
                            d_topk_dst, d_pos_ids_, d_stride_step_, d_stride_prev_pos_,
                            T, idx_budget_, kv_retrieve_stride_, /*force_patch=*/false, stream);
                    }
                }

                // NoPE Sparse MQA Attention (scale = 256^-0.5 = 0.0625)
                const float attn_scale = 0.0625f;
                const bool use_mqa_decode_path = (T <= 16) || (is_sam_verify && T <= 64);
                const int  mqa_dec_splits = (T <= 16)
                    ? kNopeMqaDecodeSplits
                    : std::max(8, std::min(64, 1024 / T));
                if (use_cold_kv) {
                    const bool use_n7_cold_k8v8 = (kv_mode_ == KvMode::K8V8) && optc_nemo_n7_mqa_prefill_v2();
                    if (cold_linear_pool_blks > 0) {
                        // Row-Major `layer_prefill`: 100% GPU-resident linear pool TC prefill (`0` UVA readbacks!)
                        if (use_n7_cold_k8v8) {
                            launch_n7_cold_kv_v2_prefill_k8v8(
                                cold_kv_.get(), L.qsa_idx, d_qsa_q_, d_pos_ids_,
                                (prefill_kv_len > idx_budget_) ? d_topk_dst : nullptr,
                                idx_budget_, d_qsa_o_,
                                T, qsa_hq_, cold_linear_pool_blks, attn_scale, stream);
                        } else {
                            launch_cold_kv_v2_prefill_linear(
                                cold_kv_.get(), L.qsa_idx, d_qsa_q_, d_pos_ids_,
                                (prefill_kv_len > idx_budget_) ? d_topk_dst : nullptr,
                                idx_budget_, d_qsa_o_,
                                T, qsa_hq_, cold_linear_pool_blks, attn_scale, stream);
                        }
                    } else if (prefill_kv_len > 0) {
                        if (prefill_kv_len <= idx_budget_) {
                            if (nemo_launch::cold_kv_v2_tier3_enabled(cold_kv_.get())) {
                                const int n_blks_dense = (prefill_kv_len + 7) / 8;
                                std::vector<int32_t> blks(static_cast<size_t>(n_blks_dense));
                                for (int bi = 0; bi < n_blks_dense; ++bi) blks[static_cast<size_t>(bi)] = bi;
                                if (!nemo_launch::cold_kv_v2_stage_tier3_blocks(
                                        cold_kv_.get(), L.qsa_idx, blks.data(), n_blks_dense, stream)) {
                                    throw std::runtime_error("NemochonkRunner: Tier-3 Cold-KV staging failed (dense prefill)");
                                }
                            }
                            launch_cold_kv_v2_ensure_dense_resident(cold_kv_.get(), L.qsa_idx, prefill_kv_len, stream);
                            if (use_n7_cold_k8v8) {
                                launch_n7_cold_kv_v2_prefill_k8v8(
                                    cold_kv_.get(), L.qsa_idx, d_qsa_q_, d_pos_ids_,
                                    /*sparse_idx=*/nullptr, idx_budget_, d_qsa_o_,
                                    T, qsa_hq_, /*linear_group_blks=*/0, attn_scale, stream);
                            } else {
                                launch_cold_kv_v2_prefill(
                                    cold_kv_.get(), L.qsa_idx, d_qsa_q_, d_pos_ids_,
                                    /*sparse_idx=*/nullptr, idx_budget_, d_qsa_o_,
                                    T, qsa_hq_, attn_scale, stream);
                            }
                        } else {
                            if (nemo_launch::cold_kv_v2_tier3_enabled(cold_kv_.get())) {
                                if (!nemo_launch::cold_kv_v2_stage_tier3_device_blocks(
                                        cold_kv_.get(), L.qsa_idx, d_topk_dst, nullptr, nullptr, T * idx_budget_,
                                        /*is_positions=*/true, stream)) {
                                    throw std::runtime_error("NemochonkRunner: Tier-3 Cold-KV staging failed (sparse prefill)");
                                }
                            }
                            // Track D3b Direct Hot-LRU + UVA Fallback TC Prefill:
                            // Reads resident micro-pages from fast VRAM Hot-LRU (100% hit <= 131K!) and
                            // falls back directly to L2-cached Host-RAM UVA on evicted blocks — 1 launch per
                            // full T=2048 chunk, ZERO tile_bs=8 CLOCK eviction thrashing!
                            if (use_n7_cold_k8v8) {
                                launch_n7_cold_kv_v2_prefill_k8v8(
                                    cold_kv_.get(), L.qsa_idx, d_qsa_q_, d_pos_ids_,
                                    d_topk_dst, idx_budget_, d_qsa_o_,
                                    T, qsa_hq_, /*linear_group_blks=*/0, attn_scale, stream);
                            } else {
                                launch_cold_kv_v2_prefill(
                                    cold_kv_.get(), L.qsa_idx, d_qsa_q_, d_pos_ids_,
                                    d_topk_dst, idx_budget_, d_qsa_o_,
                                    T, qsa_hq_, attn_scale, stream);
                            }
                        }
                    } else {
                        if (is_tree_verify) {
                            launch_cold_kv_v2_decode_tree_plan(
                                cold_kv_.get(), L.qsa_idx, d_qsa_q_, d_tree_plan_,
                                d_topk_dst, idx_budget_, d_qsa_dec_scratch_, d_qsa_o_,
                                T, qsa_hq_, kNopeMqaDecodeSplits, attn_scale, stream);
                        } else if (use_mqa_decode_path) {
                            launch_cold_kv_v2_decode(
                                cold_kv_.get(), L.qsa_idx, d_qsa_q_, d_pos_ids_,
                                d_topk_dst, idx_budget_, d_qsa_dec_scratch_, d_qsa_o_,
                                T, qsa_hq_, mqa_dec_splits, attn_scale, stream);
                        } else if (use_n7_cold_k8v8) {
                            launch_n7_cold_kv_v2_prefill_k8v8(
                                cold_kv_.get(), L.qsa_idx, d_qsa_q_, d_pos_ids_,
                                d_topk_dst, idx_budget_, d_qsa_o_,
                                T, qsa_hq_, /*linear_group_blks=*/0, attn_scale, stream);
                        } else {
                            launch_cold_kv_v2_prefill(
                                cold_kv_.get(), L.qsa_idx, d_qsa_q_, d_pos_ids_,
                                d_topk_dst, idx_budget_, d_qsa_o_,
                                T, qsa_hq_, attn_scale, stream);
                        }
                    }
                } else if (kv_mode_ == KvMode::DEFECT) {
                    if (is_tree_verify) {
                        nope_mqa_decode_defect_tree_plan(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_tree_plan_, d_topk_dst, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, kNopeMqaDecodeSplits, attn_scale, stream, kv.defect_cb_k);
                    } else if (use_mqa_decode_path) {
                        nope_mqa_decode_defect(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_topk_dst, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, mqa_dec_splits, attn_scale, stream, kv.defect_cb_k);
                    } else {
                        nope_mqa_prefill_defect(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_topk_dst, idx_budget_,
                            d_qsa_o_, T, qsa_hq_, attn_scale, stream, kv.defect_cb_k);
                    }
                } else if (kv_mode_ == KvMode::NVFP4) {
                    if (is_tree_verify) {
                        nope_mqa_decode_nvfp4_tree_plan(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_tree_plan_, d_topk_dst, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, kNopeMqaDecodeSplits, attn_scale, stream);
                    } else if (use_mqa_decode_path) {
                        nope_mqa_decode_nvfp4(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_topk_dst, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, mqa_dec_splits, attn_scale, stream);
                    } else {
                        nope_mqa_prefill_nvfp4(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_topk_dst, idx_budget_,
                            d_qsa_o_, T, qsa_hq_, attn_scale, stream);
                    }
                } else if (kv_mode_ == KvMode::K6V4) {
                    if (is_tree_verify) {
                        nope_mqa_decode_k6v4_tree_plan(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_tree_plan_, d_topk_dst, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, kNopeMqaDecodeSplits, attn_scale, stream);
                    } else if (use_mqa_decode_path) {
                        nope_mqa_decode_k6v4(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_topk_dst, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, mqa_dec_splits, attn_scale, stream);
                    } else {
                        nope_mqa_prefill_k6v4(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_topk_dst, idx_budget_,
                            d_qsa_o_, T, qsa_hq_, attn_scale, stream);
                    }
                } else if (kv_mode_ == KvMode::K4V4) {
                    if (is_tree_verify) {
                        nope_mqa_decode_k4v4_tree_plan(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_tree_plan_, d_topk_dst, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, kNopeMqaDecodeSplits, attn_scale, stream);
                    } else if (use_mqa_decode_path) {
                        // Wave N3 Lever N3-G: 128-split BK=16 K4V4 decode + SMEM combine + PDL (exact FP32 for SAM <=64!)
                        nope_mqa_decode_k4v4(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_topk_dst, idx_budget_,
                            d_qsa_dec_scratch_, d_qsa_o_,
                            T, qsa_hq_, mqa_dec_splits, attn_scale, stream);
                    } else {
                        // Lever #9: Tensor-Core K4V4 prefill (supports arbitrary 1 <= Hq <= 16, zero scratch!)
                        nope_mqa_prefill_k4v4(
                            d_qsa_q_, kv.K_pages_u4, kv.V_pages_u4, kv.K_scales, kv.V_scales,
                            d_page_table_, d_pos_ids_, d_topk_dst, idx_budget_,
                            d_qsa_o_, T, qsa_hq_, attn_scale, stream);
                    }
                } else if (!is_tree_verify && !use_mqa_decode_path &&
                           kv_mode_ == KvMode::K8V8 && optc_nemo_n7_mqa_prefill_v2()) {
                    // Wave N7-2: 2-Stage cp.async BK=32 K8V8 Flash-MQA Prefill (supports 1<=Hq<=16 directly!)
                    launch_n7_nope_mqa_prefill_k8v8(
                        d_qsa_q_, kv.K_pages_i8, kv.V_pages_i8, kv.K_scales, kv.V_scales,
                        d_page_table_, d_pos_ids_,
                        (prefill_kv_len > 0 && prefill_kv_len <= idx_budget_) ? nullptr : d_topk_dst,
                        idx_budget_, d_qsa_o_, T, qsa_hq_, attn_scale, stream);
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
                                d_topk_dst, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, kNopeMqaDecodeSplits, attn_scale, stream);
                        } else {
                            nope_mqa_decode_tree_plan(/*use_k8v8=*/false, 
                                q_use, kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr,
                                nullptr, nullptr, d_page_table_, d_tree_plan_,
                                d_topk_dst, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, kNopeMqaDecodeSplits, attn_scale, stream);
                        }
                    } else if (use_mqa_decode_path) {
                        if (kv_mode_ == KvMode::K8V8) {
                            nope_mqa_decode(/*use_k8v8=*/true, 
                                q_use, nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8,
                                kv.K_scales, kv.V_scales, d_page_table_, d_pos_ids_,
                                d_topk_dst, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, mqa_dec_splits, attn_scale, stream);
                        } else {
                            nope_mqa_decode(/*use_k8v8=*/false, 
                                q_use, kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr,
                                nullptr, nullptr, d_page_table_, d_pos_ids_,
                                d_topk_dst, idx_budget_, d_qsa_dec_scratch_, o_use,
                                T, mqa_dec_splits, attn_scale, stream);
                        }
                    } else {
                        if (kv_mode_ == KvMode::K8V8) {
                            nope_mqa_prefill(/*use_k8v8=*/true, 
                                q_use, nullptr, nullptr, kv.K_pages_i8, kv.V_pages_i8,
                                kv.K_scales, kv.V_scales, d_page_table_, d_pos_ids_,
                                d_topk_dst, idx_budget_, o_use, T, attn_scale, stream);
                        } else {
                            nope_mqa_prefill(/*use_k8v8=*/false, 
                                q_use, kv.K_pages_f16, kv.V_pages_f16, nullptr, nullptr,
                                nullptr, nullptr, d_page_table_, d_pos_ids_,
                                d_topk_dst, idx_budget_, o_use, T, attn_scale, stream);
                        }
                    }
                    if (qsa_hq_ != 16) {
                        nemo_launch::launch_unpad_o_from16(
                            d_qsa_o_pad_, d_qsa_o_, T, qsa_hq_, stream);
                    }
                }

                run_exl3_linear(d_qsa_o_, L.o_proj, d_attn_out_, T, stream, Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                if (tl_loaded_ && L.has_tl_o()) {
                    nemo_launch::launch_nemo_rank1_add_f16_inplace(
                        d_qsa_o_, d_attn_out_, L.tl_o_a, L.tl_o_b,
                        nullptr, d_tl_solo_scale_, 0.0f,
                        T, qsa_hq_ * qsa_d_, H_, qsa_hq_ * qsa_d_, H_, 0, stream, ops_active_T);
                }
                if (tl_loaded_ && L.has_tl_res()) {
                    nemo_launch::launch_nemo_rank1_add_f16_inplace(
                        d_x_norm_, d_attn_out_, L.tl_res_a, L.tl_res_b,
                        nullptr, d_tl_solo_scale_, 0.0f,
                        T, H_, H_, H_, H_, 0, stream, ops_active_T);
                }
            }

            // 1c) Post-Mixer WideResidual Write + FFN (`NONE`, `DENSE`, or `Shortcut Latent-MoE`)
            //     Lever #8a: Fuses Attn-Write -> FFN-Read, and Layer-End Write -> Next-Layer Read(s)!
            bool need_wait_early_dsa_read = false;
            if (L.ffn != FfnKind::NONE) {
                wide_residual_write_then_read_rmsnorm(
                    d_streams_, d_streams_, d_attn_out_,
                    L.attn_write_logit, L.attn_retention_logit,
                    L.ffn_read_logit, L.ffn_norm_w, d_x_norm_,
                    T, H_, wide_max_forget_, rms_norm_eps_, nullptr, stream,
                    nullptr, nullptr, 0, 0, ops_active_T);

                // Track D3b (`A7-v2`): L-3/L-4 WideResidual Tap -> Early st_dsa_ + st_io_ Async Cold-KV Prefetch!
                // CRITICAL (#12 Gotcha #4): Reads `d_streams_` into dedicated `d_idx_x_early_` (NEVER `d_x_norm_`!),
                // records `ev_dsa_read_done_` right after `wide_residual_read_rmsnorm`, and joins before L_tap layer-end write!
                const int target_qsa_l = (static_cast<size_t>(l) < early_tap_target_layer_.size())
                    ? early_tap_target_layer_[static_cast<size_t>(l)] : -1;
                if (use_cold_prefetch && target_qsa_l > l && target_qsa_l < n_layers_ && early_dsa_in_flight_q < 0) {
                    const NemoChonkLayerW& TL = layers_[static_cast<size_t>(target_qsa_l)];
                    const int tq = TL.qsa_idx;
                    QsaKvLayerState& tkv = qsa_kv_[static_cast<size_t>(tq)];
                    const float idx_scale = 1.0f / std::sqrt(static_cast<float>(idx_h_ * idx_d_));

                    OPTC_CK(cudaEventRecord(ev_dsa_fork_, stream));
                    OPTC_CK(cudaStreamWaitEvent(st_dsa_, ev_dsa_fork_, 0));

                    wide_residual_read_rmsnorm(
                        d_streams_, TL.attn_read_logit, TL.attn_norm_w,
                        d_idx_x_early_, T, H_, rms_norm_eps_, st_dsa_);
                    OPTC_CK(cudaEventRecord(ev_dsa_read_done_, st_dsa_));
                    need_wait_early_dsa_read = true;

                    dsa_layernorm(
                        d_idx_x_early_, TL.idx_q_in_norm_w, TL.idx_q_in_norm_b,
                        d_idx_x_, T, H_, dsa_norm_eps_, st_dsa_);
                    small_fp16_proj_dual(
                        d_idx_x_,
                        TL.idx_wq_b,      d_idx_q_, idx_h_ * idx_d_,
                        TL.idx_weights_w, d_idx_w_, idx_h_,
                        T, H_, st_dsa_);
                    if (d_idx_q_prev_ != nullptr) {
                        const __half* q_prev_t = d_idx_q_prev_ +
                            static_cast<size_t>(tq) * static_cast<size_t>(cold_early_cap_) * idx_h_ * idx_d_;
                        launch_nemo_lerp_q_idx_fp16(
                            d_idx_q_, q_prev_t, d_idx_q_prev_valid_ + tq,
                            T * idx_h_ * idx_d_, st_dsa_);
                    }
                    launch_cold_kv_v2_zero_xfer_counts(cold_kv_.get(), st_dsa_);

                    const int early_h_idx = (static_cast<size_t>(tq) < early_dsa_handle_idx_.size())
                        ? early_dsa_handle_idx_[static_cast<size_t>(tq)] : -1;
                    if (
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                        dsa_cond_handles != nullptr &&
                        early_h_idx >= 0 &&
                        early_h_idx < dsa_cond_handles->count &&
                        pending_dsa_ifs != nullptr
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
                        OPTC_CK(cudaStreamGetCaptureInfo(st_dsa_, &cap_st, nullptr, &cap_graph, &deps, &edge_data, &num_deps));
                        cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
                        OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                        cudaGraphNodeParams if_np{};
                        if_np.type               = cudaGraphNodeTypeConditional;
                        if_np.conditional.handle = dsa_cond_handles->h[early_h_idx];
                        if_np.conditional.type   = cudaGraphCondTypeIf;
                        if_np.conditional.size   = 1;
                        cudaGraphNode_t if_node = nullptr;
                        OPTC_CK(cudaGraphAddNode(&if_node, cap_graph, deps, edge_data, num_deps, &if_np));
                        OPTC_CK(cudaThreadExchangeStreamCaptureMode(&saved_mode));
                        OPTC_CK(cudaStreamUpdateCaptureDependencies(
                            st_dsa_, &if_node, nullptr, 1, cudaStreamSetCaptureDependencies));
                        pending_dsa_ifs->push_back(PendingDsaIfCapture{
                            if_np.conditional.phGraph_out[0],
                            target_qsa_l,
                            DsaIfKind::EARLY_PREFETCH,
                            use_stride_kv});
#endif
                    } else {
                        if (is_tree_verify) {
                            dsa_indexer_score_fp8_tree_plan(
                                d_idx_q_, d_idx_w_, tkv.K_idx_pages_fp8, tkv.K_idx_scales_ue8m0,
                                d_page_table_, d_tree_plan_, d_dsa_scores_,
                                T, max_ctx_, max_ctx_, idx_budget_, idx_scale, st_dsa_);
                            launch_cold_kv_v2_residency_bonus(
                                cold_kv_.get(), tq, d_dsa_scores_, nullptr, d_tree_plan_, nullptr,
                                T, max_ctx_, max_ctx_, optc_nemo_cold_kv_residency_base_scale(), st_dsa_);
                            dsa_topk_select_tree_plan(
                                d_dsa_scores_, d_tree_plan_, d_dsa_topk_,
                                T, max_ctx_, idx_budget_, /*emit_short_identity=*/false, st_dsa_);
                        } else {
                            for (int t0 = 0; t0 < T; t0 += dsa_score_batch_) {
                                const int nt = std::min(dsa_score_batch_, T - t0);
                                dsa_indexer_score_fp8_dev_pos(
                                    d_idx_q_ + static_cast<size_t>(t0) * idx_h_ * idx_d_,
                                    d_idx_w_ + static_cast<size_t>(t0) * idx_h_,
                                    tkv.K_idx_pages_fp8, tkv.K_idx_scales_ue8m0,
                                    d_page_table_, d_pos_ids_ + t0, d_dsa_scores_,
                                    nt, max_ctx_, max_ctx_, idx_budget_, idx_scale, st_dsa_);
                                launch_cold_kv_v2_residency_bonus(
                                    cold_kv_.get(), tq, d_dsa_scores_, d_pos_ids_ + t0, nullptr, nullptr,
                                    nt, max_ctx_, max_ctx_, optc_nemo_cold_kv_residency_base_scale(), st_dsa_);
                                dsa_topk_select_dev_pos(
                                    d_dsa_scores_, d_pos_ids_ + t0,
                                    d_dsa_topk_ + static_cast<size_t>(t0) * idx_budget_,
                                    nt, max_ctx_, idx_budget_, st_dsa_);
                            }
                        }
                        if (nemo_launch::cold_kv_v2_tier3_enabled(cold_kv_.get())) {
                            if (!nemo_launch::cold_kv_v2_stage_tier3_device_blocks(
                                    cold_kv_.get(), tq, d_dsa_topk_, nullptr, nullptr, T * idx_budget_,
                                    /*is_positions=*/true, st_dsa_)) {
                                throw std::runtime_error("NemochonkRunner: Tier-3 Cold-KV staging failed (prefetch)");
                            }
                        }
                        launch_cold_kv_v2_prefetch_plan(
                            cold_kv_.get(), tq, d_dsa_topk_, nullptr, nullptr,
                            T, idx_budget_, st_dsa_,
                            use_stride_kv ? kv_retrieve_stride_ : 1,
                            use_stride_kv ? d_stride_step_ : nullptr,
                            /*run_update_price=*/true, /*record_event=*/false);
                    }

                    // Fork async UVA evict+load onto st_io_ in the parent graph (0 us if If skipped!)
                    launch_cold_kv_v2_record_reqs_ready(cold_kv_.get(), tq, st_dsa_);
                    launch_cold_kv_v2_io_async(cold_kv_.get(), tq);
                    OPTC_CK(cudaEventRecord(ev_dsa_join_, st_dsa_));
                    early_dsa_in_flight_q = tq;
                }

                if (L.ffn == FfnKind::DENSE) {
                    run_exl3_linear(d_x_norm_, L.ffn_w1, d_dense_inter_, T, stream,
                                    Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_, sam_exact_fp16, exl3_active_T);
                    run_exl3_linear(d_dense_inter_, L.ffn_w2, d_ffn_out_, T, stream,
                                    Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                } else {
                    // PR #64 Lever N-1: When non-shortcut MoE shares post-ffn_norm `d_x_norm_` with `latent_down`,
                    // batch `{latent_down, shared_w1}` in ONE EXL3 batched_proj launch (strict TVD=0!).
                    // On Nano's Shortcut-MoE layers, `latent_down` reads pre-attn `d_alt_resid_` while `shared_w1`
                    // reads post-attn `d_x_norm_` -> keep strictly separate for TVD=0!
                    const bool can_batch_lat_shared =
                        optc_nemo_n1_batch_ffn() && use_batched_proj && !use_moe_2stream && !sam_exact_fp16 &&
                        (L.shortcut_moe_read_logit == nullptr) && (L.shortcut_moe_pre_norm_w == nullptr);
                    if (can_batch_lat_shared) {
                        Exl3BatchedProjItemHalf ffn_items[2] = {
                            {L.latent_down.trellis, L.latent_down.suh, L.latent_down.svh, nullptr,
                             d_moe_lat_in_, L.latent_down.N, L.latent_down.bits_x2, Exl3Epilogue::NONE, 16.0f},
                            {L.shared_w1.trellis,   L.shared_w1.suh,   L.shared_w1.svh,   nullptr,
                             d_dense_inter_, L.shared_w1.N, L.shared_w1.bits_x2, Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_},
                        };
                        OPTC_CK(exl3_mul1_gemm_batched_proj_f16(
                            d_x_norm_, ffn_items, 2, T, H_, d_exl3_ws_, exl3_ws_bytes_, stream, proj_pf_mode, exl3_active_T));
                        run_exl3_linear(d_dense_inter_, L.shared_w2, d_shared_out_, T, stream,
                                        Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);
                        run_routed_moe_branch(L, T, stream, /*skip_latent_down=*/true, moe_active_T);
                    } else {
                        // Shared expert reads POST-ATTENTION streams via `d_x_norm_`
                        run_exl3_linear(d_x_norm_, L.shared_w1, d_dense_inter_, T, stream,
                                        Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_, sam_exact_fp16, exl3_active_T);
                        run_exl3_linear(d_dense_inter_, L.shared_w2, d_shared_out_, T, stream,
                                        Exl3Epilogue::NONE, 16.0f, sam_exact_fp16, exl3_active_T);

                        // Join Shortcut Routed-MoE branch (`d_ffn_out_`) before fused FFN write
                        if (use_moe_2stream) {
                            OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
                        } else {
                            run_routed_moe_branch(L, T, stream, /*skip_latent_down=*/false, moe_active_T);
                        }
                    }
                }
            }

            if (need_wait_early_dsa_read) {
                // Guarantee st_dsa_ finished reading d_streams_ before layer-end write mutates it!
                OPTC_CK(cudaStreamWaitEvent(stream, ev_dsa_read_done_, 0));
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

            if (l + 1 < l_end) {
                const NemoChonkLayerW& NL = layers_[static_cast<size_t>(l + 1)];
                if (NL.ffn == FfnKind::MOE) {
                    wide_residual_write_then_dual_read_rmsnorm(
                        d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                        NL.attn_read_logit, NL.attn_norm_w, d_x_norm_,
                        NL.shortcut_moe_read_logit, NL.shortcut_moe_pre_norm_w, d_alt_resid_,
                        T, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                        tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w, ops_active_T);
                } else {
                    wide_residual_write_then_read_rmsnorm(
                        d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                        NL.attn_read_logit, NL.attn_norm_w, d_x_norm_,
                        T, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                        tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w, ops_active_T);
                }
            } else if (l + 1 == n_layers_ && compute_logits && compute_all_logits) {
                wide_residual_write_then_read_rmsnorm(
                    d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                    d_readout_logit_, d_final_norm_w_, d_x_norm_,
                    T, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                    tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w, ops_active_T);
                final_norm_done = true;
            } else {
                wide_residual_write(
                    d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                    T, H_, wide_max_forget_, end_upd_add, stream,
                    tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
            }
        }

        // Track D3b StrideKV: Advance device step counter ONCE at end of trunk (inside CUDA graphs!)
        if (use_stride_kv) {
            nemo_launch::launch_stride_step_advance(
                d_stride_step_,
                is_tree_verify ? d_tree_plan_->abs_pos : d_pos_ids_,
                is_tree_verify ? &d_tree_plan_->size : nullptr,
                T, idx_budget_, stream);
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

            run_lm_head_f16_f32(d_x_norm_, d_logits_, T_lm, stream, compute_all_logits ? exl3_active_T : nullptr);
        }
    }

    // Ingest `T` target tap rows (already in `d_tap_buf_[0..T-1]`) at positions `pos_ids_dev[0..T-1]`
    // into all DFlash-2 drafter KV rings (`4x SWA` + `1x FULL NoPE`)!
    // Wave N7-5a: When `final_prefill_pos > chunk_end_pos > 0`, skip any layer whose `ring_cap`
    // is <= `final_prefill_pos - chunk_end_pos` (100% overwritten by later chunks -> 0-bit exact!).
    void dflash2_ingest_ctx_kv(
        int T, const int32_t* pos_ids_dev, cudaStream_t stream,
        int chunk_end_pos = -1, int final_prefill_pos = -1
    ) {
        if (!drafter_enabled_ || T <= 0) return;
        const bool prune_dead = optc_nemo_n7_dflash_prune_prefill() &&
                                (chunk_end_pos > 0) && (final_prefill_pos > chunk_end_pos);
        const int tail_after  = prune_dead ? (final_prefill_pos - chunk_end_pos) : 0;
        if (prune_dead) {
            bool any_live = false;
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                if (tail_after < dflash_layers_[static_cast<size_t>(l)].ring_cap) {
                    any_live = true;
                    break;
                }
            }
            if (!any_live) return;
        }
        const int H_d   = dflash_cfg_.H;
        const int Hkv_d = dflash_cfg_.Hkv;
        const int c_q   = dflash_cfg_.Hq * dflash_cfg_.D;
        const int c_kv  = 2 * Hkv_d * dflash_cfg_.D;

        run_dflash2_linear(d_tap_buf_, dflash_fc_, d_ctx_proj_, T, stream);
        nemo_launch::launch_dflash2_rmsnorm_bf16_f32w(
            d_ctx_proj_, dflash_hidden_norm_, d_ctx_proj_,
            T, H_d, dflash_cfg_.rms_norm_eps, stream);

        const bool can_batch = !prune_dead &&
                               (T <= dflash_cfg_.block_size) &&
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
                if (prune_dead && tail_after >= DL.ring_cap) continue;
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

        // 1) Wave N5 1-Launch Fused Prepare [anchor_tok, mask x (B-1)] + Embed Lookup + Layer-0 RMSNorm!
        const float* norm0_w = (dflash_cfg_.n_layers > 0) ? dflash_layers_[0].input_norm_w : nullptr;
        __nv_bfloat16* x_norm0 = (dflash_cfg_.n_layers > 0) ? d_draft_norm_ : nullptr;
        if (vb1_embed_ && H_d == H_) {
            nemo_launch::launch_vb1_dflash2_prepare_embed_norm0(
                vb1_embed_.get(), norm0_w, d_anchor_tok_,
                d_draft_h_, x_norm0, B, dflash_cfg_.mask_token_id, dflash_cfg_.rms_norm_eps, stream);
        } else {
            nemo_launch::launch_dflash2_prepare_embed_norm0(
                d_embed_w_, norm0_w, d_anchor_tok_, d_anchor_pos_,
                d_draft_h_, x_norm0, B, H_d, V_, dflash_cfg_.mask_token_id, dflash_cfg_.rms_norm_eps,
                stream, /*out_block_tok=*/nullptr, /*out_block_pos=*/nullptr);
        }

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
            const bool use_l4_sparse =
                DL.is_full_attn && optc_nemo_dflash_l4_sparse() && (d_dflash_l4_topk_ != nullptr) &&
                (d_exl3_ws_ != nullptr) &&
                (exl3_ws_bytes_ >= nemo_launch::dflash2_l4_sparse_attn_scratch_bytes(B, Hq_d, 16));
            if (use_l4_sparse) {
                nemo_launch::launch_dflash2_l4_sparse_attn(
                    d_draft_q_,
                    dflash_k_rings_[static_cast<size_t>(l)],
                    dflash_v_rings_[static_cast<size_t>(l)],
                    d_draft_k_, d_draft_v_, d_dflash_l4_topk_, d_draft_attn_out_,
                    d_anchor_pos_, d_exl3_ws_, B, Hq_d, Hkv_d, DL.window, DL.ring_cap,
                    /*local_swa=*/2048, idx_budget_, stream);
            } else {
                nemo_launch::launch_dflash2_noncausal_swa_attn(
                    d_draft_q_,
                    dflash_k_rings_[static_cast<size_t>(l)],
                    dflash_v_rings_[static_cast<size_t>(l)],
                    d_draft_k_, d_draft_v_, d_draft_attn_out_,
                    d_anchor_pos_, B, Hq_d, Hkv_d, DL.window, stream, DL.ring_cap);
            }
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

        if (use_tree_dflash_ && !force_linear) {
            const int S_head = nemo_launch::dflash2_tree_effective_steps(
                S, dflash_tree_verify_size_, dflash_tree_max_depth_);
            const auto dedc_params = optc_nemo_dflash_tree_dedc_params(dflash_tree_verify_size_, is_greedy);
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
                    /*logits_fallback=*/d_logits_,
                    dedc_params);
            } else {
                run_lm_head_bf16_f32(d_draft_norm_, d_logits_, S_head, H_d, stream);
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
                    /*d_tau_tree=*/d_tree_tau_,
                    dedc_params);
            }
        } else {
            if (use_dh48k) {
                nemo_launch::launch_dflash2_nvfp4_draft_head_logits(
                    d_draft_norm_, dflash_draft_head_q4_, dflash_draft_head_s1_, dflash_draft_head_s2_,
                    d_logits_, S, V_draft_eff, H_d, /*output_multiplier=*/1.0f, stream);
            } else {
                run_lm_head_bf16_f32(d_draft_norm_, d_logits_, S, H_d, stream);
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
    nemo_launch::DsaCondHandleArray create_dsa_cond_handles(
        cudaGraph_t root_gr, int T_graph = 1, bool is_sam_graph = false
    ) {
        nemo_launch::DsaCondHandleArray arr{};
        const bool want_early = cold_kv_prefetch_ && !is_sam_graph && (cold_kv_ != nullptr) &&
                                (T_graph <= cold_early_cap_) &&
                                (T_graph <= nemo_launch::cold_kv_v2_max_bs(cold_kv_.get())) &&
                                (n_early_tap_layers_ > 0);
        const int need_cnt = (want_early && (n_qsa_layers_ + n_early_tap_layers_ <= nemo_launch::kMaxDsaCondHandles))
            ? (n_qsa_layers_ + n_early_tap_layers_)
            : n_qsa_layers_;
        const int dsa_if_mode = optc_nemo_dsa_graph_if_mode();
        const bool use_dsa_graph_if =
            (dsa_if_mode >= 0) ? (dsa_if_mode != 0) : (cold_kv_enabled_ || kv_retrieve_stride_ > 1);
        if (use_dsa_graph_if && use_fp8_dsa_ &&
            n_qsa_layers_ > 0 && need_cnt <= nemo_launch::kMaxDsaCondHandles) {
            arr.count = need_cnt;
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
            int32_t* d_topk_dst = (item.use_stride && d_dsa_topk_prev_ != nullptr)
                ? (d_dsa_topk_prev_ + static_cast<size_t>(L.qsa_idx) * stride_topk_layer_elems_)
                : d_dsa_topk_;
            cudaGraph_t cap_out = nullptr;
            OPTC_CK(cudaStreamBeginCaptureToGraph(
                st_if_cap_, item.body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            if (item.kind == DsaIfKind::EARLY_PREFETCH && cold_kv_) {
                if (is_tree_verify) {
                    dsa_indexer_score_fp8_tree_plan(
                        d_idx_q_, d_idx_w_, kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                        d_page_table_, d_tree_plan_, d_dsa_scores_,
                        T, max_ctx_, max_ctx_, idx_budget_, idx_scale, st_if_cap_);
                    launch_cold_kv_v2_residency_bonus(
                        cold_kv_.get(), L.qsa_idx, d_dsa_scores_, nullptr, d_tree_plan_, nullptr,
                        T, max_ctx_, max_ctx_, optc_nemo_cold_kv_residency_base_scale(), st_if_cap_);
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
                        launch_cold_kv_v2_residency_bonus(
                            cold_kv_.get(), L.qsa_idx, d_dsa_scores_, d_pos_ids_ + t0, nullptr, nullptr,
                            nt, max_ctx_, max_ctx_, optc_nemo_cold_kv_residency_base_scale(), st_if_cap_);
                        dsa_topk_select_dev_pos(
                            d_dsa_scores_, d_pos_ids_ + t0,
                            d_dsa_topk_ + static_cast<size_t>(t0) * idx_budget_,
                            nt, max_ctx_, idx_budget_, st_if_cap_);
                    }
                }
                launch_cold_kv_v2_prefetch_plan(
                    cold_kv_.get(), L.qsa_idx, d_dsa_topk_, nullptr, nullptr,
                    T, idx_budget_, st_if_cap_,
                    item.use_stride ? kv_retrieve_stride_ : 1,
                    item.use_stride ? d_stride_step_ : nullptr,
                    /*run_update_price=*/true, /*record_event=*/false);
            } else if (item.kind == DsaIfKind::RESIDENT_RESELECT && cold_kv_) {
                if (is_tree_verify) {
                    launch_cold_kv_v2_score_resident_fp8(
                        cold_kv_.get(), L.qsa_idx,
                        d_idx_q_, d_idx_w_,
                        kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                        d_page_table_, /*page_table_stride=*/0,
                        nullptr, d_tree_plan_,
                        nullptr, d_dsa_scores_,
                        T, max_ctx_, max_ctx_, idx_scale, st_if_cap_);
                    dsa_topk_select_tree_plan(
                        d_dsa_scores_, d_tree_plan_, d_topk_dst,
                        T, max_ctx_, idx_budget_, /*emit_short_identity=*/false, st_if_cap_);
                } else {
                    for (int t0 = 0; t0 < T; t0 += dsa_score_batch_) {
                        const int nt = std::min(dsa_score_batch_, T - t0);
                        launch_cold_kv_v2_score_resident_fp8(
                            cold_kv_.get(), L.qsa_idx,
                            d_idx_q_ + static_cast<size_t>(t0) * idx_h_ * idx_d_,
                            d_idx_w_ + static_cast<size_t>(t0) * idx_h_,
                            kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                            d_page_table_, /*page_table_stride=*/0,
                            d_pos_ids_ + t0, nullptr,
                            nullptr, d_dsa_scores_,
                            nt, max_ctx_, max_ctx_, idx_scale, st_if_cap_);
                        dsa_topk_select_dev_pos(
                            d_dsa_scores_, d_pos_ids_ + t0,
                            d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                            nt, max_ctx_, idx_budget_, st_if_cap_);
                    }
                }
            } else if (is_tree_verify) {
                dsa_indexer_score_fp8_tree_plan(
                    d_idx_q_, d_idx_w_, kv.K_idx_pages_fp8, kv.K_idx_scales_ue8m0,
                    d_page_table_, d_tree_plan_, d_dsa_scores_,
                    T, max_ctx_, max_ctx_, idx_budget_, idx_scale, st_if_cap_);
                dsa_topk_select_tree_plan(
                    d_dsa_scores_, d_tree_plan_, d_topk_dst,
                    T, max_ctx_, idx_budget_, /*emit_short_identity=*/false, st_if_cap_);
                if (cold_kv_enabled_ && cold_kv_) {
                    const int tile_bs = std::max(1, std::min(
                        nemo_launch::cold_kv_v2_max_bs(cold_kv_.get()),
                        std::max(1, nemo_launch::cold_kv_v2_hot_cap(cold_kv_.get()) / std::max(1, idx_budget_))));
                    for (int t0 = 0; t0 < T; t0 += tile_bs) {
                        const int nt = std::min(tile_bs, T - t0);
                        launch_cold_kv_v2_prefetch_plan(
                            cold_kv_.get(), L.qsa_idx,
                            d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                            nullptr, nullptr, nt, idx_budget_, st_if_cap_,
                            item.use_stride ? kv_retrieve_stride_ : 1,
                            item.use_stride ? d_stride_step_ : nullptr,
                            /*run_update_price=*/false, /*record_event=*/false);
                        launch_cold_kv_v2_io_on_stream(cold_kv_.get(), L.qsa_idx, st_if_cap_);
                    }
                }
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
                        d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                        nt, max_ctx_, idx_budget_, st_if_cap_);
                }
                if (optc_nemo_dflash_l4_sparse() && d_dflash_l4_topk_ != nullptr &&
                    T == 1 && L.qsa_idx == n_qsa_layers_ - 1) {
                    nemo_launch::launch_nemo_copy_dsa_topk_win_row(
                        d_topk_dst, nullptr, nullptr, nullptr, d_dflash_l4_topk_,
                        idx_budget_, 1, 0, st_if_cap_);
                }
                if (cold_kv_enabled_ && cold_kv_) {
                    const int tile_bs = std::max(1, std::min(
                        nemo_launch::cold_kv_v2_max_bs(cold_kv_.get()),
                        std::max(1, nemo_launch::cold_kv_v2_hot_cap(cold_kv_.get()) / std::max(1, idx_budget_))));
                    for (int t0 = 0; t0 < T; t0 += tile_bs) {
                        const int nt = std::min(tile_bs, T - t0);
                        launch_cold_kv_v2_prefetch_plan(
                            cold_kv_.get(), L.qsa_idx,
                            d_topk_dst + static_cast<size_t>(t0) * idx_budget_,
                            nullptr, nullptr, nt, idx_budget_, st_if_cap_,
                            item.use_stride ? kv_retrieve_stride_ : 1,
                            item.use_stride ? d_stride_step_ : nullptr,
                            /*run_update_price=*/false, /*record_event=*/false);
                        launch_cold_kv_v2_io_on_stream(cold_kv_.get(), L.qsa_idx, st_if_cap_);
                    }
                }
            }
            OPTC_CK(cudaStreamEndCapture(st_if_cap_, &cap_out));
        }
    }
#endif

    void ensure_decode_graph(bool greedy) {
        cudaGraphExec_t& exec = greedy ? g_dec_greedy_exec_ : g_dec_sample_exec_;
        if (exec != nullptr) return;
        ensure_qsa_kv_committed_locked(std::max(cur_pos_ + 1, nemo_launch::kKvPageSize));

        LocalGraphGuard gr_guard{};
        cudaGraph_t& gr = gr_guard.g;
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
        if (exec != nullptr) return;
        ensure_qsa_kv_committed_locked(std::max(cur_pos_ + 1, nemo_launch::kKvPageSize));

        LocalGraphGuard gr_guard{};
        cudaGraph_t& gr = gr_guard.g;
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
            if (cold_kv_enabled_ && cold_kv_) {
                nemo_launch::launch_cold_kv_v2_compact_tree_all_layers(
                    cold_kv_.get(),
                    d_qsa_K_idx_fp8_ptrs_, d_qsa_K_idx_ue8_ptrs_, d_qsa_K_idx_f16_ptrs_,
                    d_page_table_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                    /*host_n_commit=*/0, /*host_anchor_pos=*/0, stream);
            } else {
                nemo_launch::nope_mqa_compact_tree_kv_all_layers(
                    d_qsa_K_f16_ptrs_, d_qsa_V_f16_ptrs_,
                    d_qsa_K_i8_ptrs_,  d_qsa_V_i8_ptrs_,
                    d_qsa_K_u4_ptrs_,  d_qsa_V_u4_ptrs_,
                    d_qsa_K_sc_ptrs_,  d_qsa_V_sc_ptrs_,
                    d_qsa_K_idx_fp8_ptrs_, d_qsa_K_idx_ue8_ptrs_, d_qsa_K_idx_f16_ptrs_,
                    d_page_table_, d_tree_win_path_, d_tree_n_commit_, d_tree_pre_anchor_pos_,
                    n_qsa_layers_, /*host_n_commit=*/0, /*host_anchor_pos=*/0, stream,
                    static_cast<int>(kv_k_bytes_per_tok()),
                    static_cast<int>(kv_v_bytes_per_tok()));
            }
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
        if (exec != nullptr) return;

        const int B_draft  = dflash_cfg_.block_size;
        const int B_verify = use_tree_dflash_ ? dflash_tree_verify_size_ : B_draft;
        const bool use_async_commit = use_tree_dflash_ && optc_nemo_async_tree_commit();
        ensure_qsa_kv_committed_locked(std::max(cur_pos_ + B_verify, nemo_launch::kKvPageSize));

        LocalGraphGuard gr_guard{};
        cudaGraph_t& gr = gr_guard.g;
        OPTC_CK(cudaGraphCreate(&gr, 0));
        cudaGraphConditionalHandle handle{};
        OPTC_CK(cudaGraphConditionalHandleCreate(&handle, gr, 1, cudaGraphCondAssignDefault));
        cudaGraphConditionalHandle if_draft_handle{};
        if (use_async_commit) {
            OPTC_CK(cudaGraphConditionalHandleCreate(&if_draft_handle, gr, 0, cudaGraphCondAssignDefault));
        }
        const auto dsa_handles = create_dsa_cond_handles(gr, /*T_graph=*/B_verify, /*is_sam_graph=*/false);
        std::vector<PendingDsaIfCapture> pending_dsa_ifs;

        cudaStream_t cap_stream = nullptr;
        OPTC_CK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

        cudaGraphNode_t pre_draft_node = nullptr;
        if (use_async_commit) {
            // Wave N5 Async #1 Phase Rotation: Draft round-0 tree once BEFORE WHILE starts!
            cudaGraph_t pre_draft_g = nullptr;
            OPTC_CK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal));
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, cap_stream, greedy);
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
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, cap_stream, greedy);
        }

        if (use_tree_dflash_) {
            // 2) Target T=B_verify Tree Verify (uses d_tree_plan_->kv_slot directly — drops nemo_set_verify_pos!)
            forward_target(B_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, cap_stream, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/true,
                           (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs,
                           /*is_sam_verify=*/false, /*layer_beg=*/0, /*layer_end=*/-1,
                           /*cold_linear_pool_blks=*/0, /*skip_embed=*/false, /*is_greedy_tree=*/greedy);

            // 3) Lossless per-node target sampling keyed by exact `abs_pos[u] = anchor_pos + depth[u]`!
            const bool samp_can_prune = optc_nemo_n8_dedc_propagate() && (d_tree_plan_ != nullptr) &&
                (optc_nemo_dflash_tree_dedc_params(B_verify, greedy).active_for(B_verify) ||
                 optc_nemo_tree_geom_can_short(B_draft - 1, B_verify, dflash_tree_max_depth_, dflash_tree_max_width_));
            nemo_launch::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_tree_plan_->abs_pos,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                B_verify, V_, greedy, cap_stream,
                samp_can_prune ? &d_tree_plan_->size : nullptr);

            // 4) Wave N5 1-Launch Fused CSR Tree Verify + EOS/Emit/Ctx Clamp + Mapped Publish (PDL!)
            if (use_async_commit) {
                nemo_launch::launch_tree_spec_while_verify_clamp_publish(
                    /*use_while_handle=*/true, /*use_if_draft_handle=*/true,
                    d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                    d_tree_pre_anchor_pos_, d_anchor_tok_, d_anchor_pos_,
                    d_token_counts_, d_spec_ctrl_, d_spec_while_io_, handle, if_draft_handle, cap_stream);

                if (optc_nemo_dflash_l4_sparse() && d_dflash_l4_topk_ != nullptr && n_qsa_layers_ > 0) {
                    const bool stride_on = (kv_retrieve_stride_ > 1) && (B_verify <= stride_topk_cap_) && (d_dsa_topk_prev_ != nullptr);
                    const int32_t* last_qsa_topk = stride_on
                        ? (d_dsa_topk_prev_ + static_cast<size_t>(n_qsa_layers_ - 1) * stride_topk_layer_elems_)
                        : d_dsa_topk_;
                    nemo_launch::launch_nemo_copy_dsa_topk_win_row(
                        last_qsa_topk, d_tree_win_path_, d_tree_n_commit_, nullptr,
                        d_dflash_l4_topk_, idx_budget_, B_verify, -1, cap_stream);
                }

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

                if (optc_nemo_dflash_l4_sparse() && d_dflash_l4_topk_ != nullptr && n_qsa_layers_ > 0) {
                    const bool stride_on = (kv_retrieve_stride_ > 1) && (B_verify <= stride_topk_cap_) && (d_dsa_topk_prev_ != nullptr);
                    const int32_t* last_qsa_topk = stride_on
                        ? (d_dsa_topk_prev_ + static_cast<size_t>(n_qsa_layers_ - 1) * stride_topk_layer_elems_)
                        : d_dsa_topk_;
                    nemo_launch::launch_nemo_copy_dsa_topk_win_row(
                        last_qsa_topk, d_tree_win_path_, d_tree_n_commit_, nullptr,
                        d_dflash_l4_topk_, idx_budget_, B_verify, -1, cap_stream);
                }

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

            if (optc_nemo_dflash_l4_sparse() && d_dflash_l4_topk_ != nullptr && n_qsa_layers_ > 0) {
                const bool stride_on = (kv_retrieve_stride_ > 1) && (B_draft <= stride_topk_cap_) && (d_dsa_topk_prev_ != nullptr);
                const int32_t* last_qsa_topk = stride_on
                    ? (d_dsa_topk_prev_ + static_cast<size_t>(n_qsa_layers_ - 1) * stride_topk_layer_elems_)
                    : d_dsa_topk_;
                nemo_launch::launch_nemo_copy_dsa_topk_win_row(
                    last_qsa_topk, nullptr, nullptr, &d_spec_ctrl_->last_accepted,
                    d_dflash_l4_topk_, idx_budget_, B_draft, -1, cap_stream);
            }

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
            dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, st_if_cap_, greedy);
            OPTC_CK(cudaStreamEndCapture(st_if_cap_, &cap_if_out));
        }

        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
    }
#endif

    // Single-round captured spec graph (used when SPEC_WHILE is disabled or for determinism check)
    void ensure_spec_graph(bool greedy) {
        if (!drafter_enabled_) return;
        cudaGraphExec_t& exec = greedy ? g_spec_greedy_exec_ : g_spec_sample_exec_;
        if (exec != nullptr) return;

        const int B_draft  = dflash_cfg_.block_size;
        const int B_verify = use_tree_dflash_ ? dflash_tree_verify_size_ : B_draft;
        ensure_qsa_kv_committed_locked(std::max(cur_pos_ + B_verify, nemo_launch::kKvPageSize));
        LocalGraphGuard gr_guard{};
        cudaGraph_t& gr = gr_guard.g;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        OPTC_CK(cudaGraphCreate(&gr, 0));
        const auto dsa_handles = create_dsa_cond_handles(gr, /*T_graph=*/B_verify, /*is_sam_graph=*/false);
        std::vector<PendingDsaIfCapture> pending_dsa_ifs;
        cudaGraph_t cap_out = nullptr;
        OPTC_CK(cudaStreamBeginCaptureToGraph(st_main_, gr, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, st_main_, greedy);
        if (use_tree_dflash_) {
            OPTC_CK(cudaMemcpyAsync(&d_mapped_io_->draft_tok[0], d_tree_plan_->token_ids,
                                    static_cast<size_t>(B_verify) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, st_main_));
            forward_target(B_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/true,
                           (dsa_handles.count > 0) ? &dsa_handles : nullptr, &pending_dsa_ifs,
                           /*is_sam_verify=*/false, /*layer_beg=*/0, /*layer_end=*/-1,
                           /*cold_linear_pool_blks=*/0, /*skip_embed=*/false, /*is_greedy_tree=*/greedy);
            const bool samp_can_prune = optc_nemo_n8_dedc_propagate() && (d_tree_plan_ != nullptr) &&
                (optc_nemo_dflash_tree_dedc_params(B_verify, greedy).active_for(B_verify) ||
                 optc_nemo_tree_geom_can_short(B_draft - 1, B_verify, dflash_tree_max_depth_, dflash_tree_max_width_));
            nemo_launch::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_tree_plan_->abs_pos,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                B_verify, V_, greedy, st_main_,
                samp_can_prune ? &d_tree_plan_->size : nullptr);
            nemo_launch::launch_tree_spec_while_verify_clamp_publish(
                /*use_while_handle=*/false, /*use_if_draft_handle=*/false,
                d_out_tok_, d_tree_plan_, d_tree_win_path_, d_tree_emit_tokens_, d_tree_n_commit_,
                d_tree_pre_anchor_pos_, d_anchor_tok_, d_anchor_pos_,
                d_token_counts_, d_spec_ctrl_, d_spec_while_io_,
                cudaGraphConditionalHandle{}, cudaGraphConditionalHandle{}, st_main_);
            if (optc_nemo_dflash_l4_sparse() && d_dflash_l4_topk_ != nullptr && n_qsa_layers_ > 0) {
                const bool stride_on = (kv_retrieve_stride_ > 1) && (B_verify <= stride_topk_cap_) && (d_dsa_topk_prev_ != nullptr);
                const int32_t* last_qsa_topk = stride_on
                    ? (d_dsa_topk_prev_ + static_cast<size_t>(n_qsa_layers_ - 1) * stride_topk_layer_elems_)
                    : d_dsa_topk_;
                nemo_launch::launch_nemo_copy_dsa_topk_win_row(
                    last_qsa_topk, d_tree_win_path_, d_tree_n_commit_, nullptr,
                    d_dflash_l4_topk_, idx_budget_, B_verify, -1, st_main_);
            }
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
            if (optc_nemo_dflash_l4_sparse() && d_dflash_l4_topk_ != nullptr && n_qsa_layers_ > 0) {
                const bool stride_on = (kv_retrieve_stride_ > 1) && (B_draft <= stride_topk_cap_) && (d_dsa_topk_prev_ != nullptr);
                const int32_t* last_qsa_topk = stride_on
                    ? (d_dsa_topk_prev_ + static_cast<size_t>(n_qsa_layers_ - 1) * stride_topk_layer_elems_)
                    : d_dsa_topk_;
                nemo_launch::launch_nemo_copy_dsa_topk_win_row(
                    last_qsa_topk, nullptr, nullptr, nullptr,
                    d_dflash_l4_topk_, idx_budget_, B_draft, B_draft - 1, st_main_);
            }
        }
        OPTC_CK(cudaStreamEndCapture(st_main_, &cap_out));
        populate_pending_dsa_ifs(pending_dsa_ifs, B_verify, use_tree_dflash_);
        OPTC_CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
#else
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        dflash2_run_draft_block(B_draft, 0.0f, 0ULL, d_draft_temp_, d_draft_seed_, st_main_, greedy);
        if (use_tree_dflash_) {
            OPTC_CK(cudaMemcpyAsync(&d_mapped_io_->draft_tok[0], d_tree_plan_->token_ids,
                                    static_cast<size_t>(B_verify) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, st_main_));
            forward_target(B_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/true, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/true,
                           nullptr, nullptr, /*is_sam_verify=*/false, /*layer_beg=*/0, /*layer_end=*/-1,
                           /*cold_linear_pool_blks=*/0, /*skip_embed=*/false, /*is_greedy_tree=*/greedy);
            const bool samp_can_prune = optc_nemo_n8_dedc_propagate() && (d_tree_plan_ != nullptr) &&
                (optc_nemo_dflash_tree_dedc_params(B_verify, greedy).active_for(B_verify) ||
                 optc_nemo_tree_geom_can_short(B_draft - 1, B_verify, dflash_tree_max_depth_, dflash_tree_max_width_));
            nemo_launch::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_tree_plan_->abs_pos,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                B_verify, V_, greedy, st_main_,
                samp_can_prune ? &d_tree_plan_->size : nullptr);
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
    // Phase D + SS-2: Bucketed `SAM K=63` / Hydra Verify (`T_b in {4, 8, 16, 24, 32, 48, 64}`)
    // Exact `T=4` avoids padding Hydra K=3 (`n_verify=4`) into `T_b=8` (-0.93 ms ceiling win!).
    // ========================================================================
    static int sam_bucket_size(int b) noexcept {
        static constexpr int kSizes[kNumSamBuckets] = {4, 8, 16, 24, 32, 48, 64};
        return kSizes[b];
    }

    static int choose_sam_bucket(int T) noexcept {
        if (T <= 4)  return 0;
        if (T <= 8)  return 1;
        if (T <= 16) return 2;
        if (T <= 24) return 3;
        if (T <= 32) return 4;
        if (T <= 48) return 5;
        if (T <= 64) return 6;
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
        if (cold_kv_tier3_active()) return nullptr;
        if (bucket < 0 || bucket >= kNumSamBuckets) return nullptr;
        cudaGraphExec_t& exec = greedy ? g_sam_greedy_exec_[bucket] : g_sam_sample_exec_[bucket];
        if (exec != nullptr) return exec;

        const int T = sam_bucket_size(bucket);
        if (T > T_max_ || T > logits_rows_ ||
            (n_gdp_layers_ > 0 && T > gdp_sam_commit_cache_.T_cap)) {
            return nullptr;
        }

        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < (256ULL << 20)) {
            return nullptr; // VRAM tight (e.g. 512K-1M): cleanly fall back to eager SAM verify!
        }

        ensure_qsa_kv_committed_locked(std::max(cur_pos_ + T, nemo_launch::kKvPageSize));
        LocalGraphGuard gr_guard{};
        cudaGraph_t& gr = gr_guard.g;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        OPTC_CK(cudaGraphCreate(&gr, 0));
        const auto dsa_handles = create_dsa_cond_handles(gr, /*T_graph=*/T, /*is_sam_graph=*/true);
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

    struct SamVerifyInFlight {
        int32_t toks[nemo_launch::kMaxSamTokens]{};
        int32_t poss[nemo_launch::kMaxSamTokens]{};
        int32_t draft_cands[nemo_launch::kMaxSamTokens]{};
        nemo_launch::SampleParamsDevice sp{};
        int32_t zpen = 0;
        int K = 0;
        int n_verify = 0;
    };

    void sam_verify_launch_locked(
        int32_t anchor,
        const int32_t* draft_cands,
        int K,
        const nemo_launch::SampleParamsDevice& sp,
        bool greedy,
        SamVerifyInFlight& st_in
    ) {
        sync_hydra_h0_to_main_locked();
        st_in.K        = K;
        st_in.n_verify = K + 1;
        st_in.sp       = sp;
        st_in.zpen     = 0;
        st_in.toks[0]  = anchor;
        for (int i = 0; i < K; ++i) {
            st_in.draft_cands[i] = draft_cands[i];
            st_in.toks[1 + i]    = draft_cands[i];
        }
        for (int i = 0; i < st_in.n_verify; ++i) {
            st_in.poss[i] = cur_pos_ + i;
        }

        // For `17 <= n_verify <= 32` inside `sam_verify_launch_locked`, keep unconstrained SAM bucket selection untouched!
        const int bucket = optc_nemo_sam_graphs_enabled() ? choose_sam_bucket(st_in.n_verify) : -1;
        const int sam_commit_slots = cur_pos_ + std::max(
            st_in.n_verify,
            (bucket >= 0 && cur_pos_ + sam_bucket_size(bucket) <= max_ctx_)
                ? sam_bucket_size(bucket) : st_in.n_verify);
        ensure_qsa_kv_committed_locked(sam_commit_slots);

        cudaGraphExec_t exec = nullptr;
        int T_b = st_in.n_verify;
        if (bucket >= 0) {
            const int cand_tb = sam_bucket_size(bucket);
            if (cur_pos_ + cand_tb <= max_ctx_) {
                exec = ensure_sam_graph(bucket, greedy);
                if (exec != nullptr) T_b = cand_tb;
            }
        }

        const bool use_n5_stage = optc_nemo_n5_outgraph() && (h_sam_stage_ != nullptr);
        if (exec != nullptr) {
            for (int i = st_in.n_verify; i < T_b; ++i) {
                st_in.toks[i] = st_in.toks[st_in.n_verify - 1];
                st_in.poss[i] = cur_pos_ + i;
            }
            if (use_n5_stage) {
                // PR #64 Lever N-5: Zero-copy pinned mapped stage + 1-warp unpack (eliminates 4 pageable H2D WDDM bubbles!)
                std::memcpy(h_sam_stage_->toks, st_in.toks, static_cast<size_t>(T_b) * sizeof(int32_t));
                std::memcpy(h_sam_stage_->poss, st_in.poss, static_cast<size_t>(T_b) * sizeof(int32_t));
                std::atomic_thread_fence(std::memory_order_release);
                nemo_launch::launch_unpack_sam_inputs(
                    d_sam_stage_->toks, d_sam_stage_->poss,
                    d_tok_in_, d_pos_ids_, d_sp_, d_use_pen_,
                    st_in.sp, st_in.zpen, T_b, st_main_);
            } else {
                OPTC_CK(cudaMemcpyAsync(d_sp_, &st_in.sp, sizeof(st_in.sp), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_use_pen_, &st_in.zpen, sizeof(st_in.zpen), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_tok_in_, st_in.toks, static_cast<size_t>(T_b) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_pos_ids_, st_in.poss, static_cast<size_t>(T_b) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st_main_));
            }
            OPTC_CK(cudaGraphLaunch(exec, st_main_));
        } else {
            if (use_n5_stage) {
                std::memcpy(h_sam_stage_->toks, st_in.toks, static_cast<size_t>(st_in.n_verify) * sizeof(int32_t));
                std::memcpy(h_sam_stage_->poss, st_in.poss, static_cast<size_t>(st_in.n_verify) * sizeof(int32_t));
                std::atomic_thread_fence(std::memory_order_release);
                nemo_launch::launch_unpack_sam_inputs(
                    d_sam_stage_->toks, d_sam_stage_->poss,
                    d_tok_in_, d_pos_ids_, d_sp_, d_use_pen_,
                    st_in.sp, st_in.zpen, st_in.n_verify, st_main_);
            } else {
                OPTC_CK(cudaMemcpyAsync(d_sp_, &st_in.sp, sizeof(st_in.sp), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_use_pen_, &st_in.zpen, sizeof(st_in.zpen), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_tok_in_, st_in.toks, static_cast<size_t>(st_in.n_verify) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_pos_ids_, st_in.poss, static_cast<size_t>(st_in.n_verify) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st_main_));
            }
            forward_target(st_in.n_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false,
                           nullptr, nullptr, /*is_sam_verify=*/true);
            nemo_launch::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
                st_in.n_verify, V_, greedy, st_main_);
        }
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
    }

    int sam_verify_finish_locked(
        const SamVerifyInFlight& st_in,
        int32_t* out_emitted, // [K + 1]
        int& out_accepted
    ) {
        wddm_safe_wait_event(ev_done_);

        int accepted = 0;
        for (int i = 0; i < st_in.K; ++i) {
            const int32_t pt = h_mapped_io_->out_tok[i];
            out_emitted[i] = pt;
            if (is_eos_token(pt)) {
                break;
            }
            if (pt == st_in.draft_cands[i]) {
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
        if (hydra_enabled_) {
            // OP-1/3: Extract Hydra h0 on `st_hydra_` CONCURRENTLY with 32L GDP commit on `st_main_`!
            // `ev_done_` already synced `d_streams_` on host, and `sync_hydra_h0_to_main_locked()`
            // protects `d_streams_` before any non-Hydra overwrite on `st_main_`.
            cudaStream_t h_st = (optc_nemo_hydra_overlap() && st_hydra_ != nullptr) ? st_hydra_ : st_main_;
            OPTC_CK(hydra_launch::extract_wide_res_row_bf16(
                d_streams_, d_readout_logit_, accepted, T_max_, hydra_.d_h0_bf16(), H_, h_st));
            hydra_.set_h0_valid(true);
            if (h_st != st_main_) {
                OPTC_CK(cudaEventRecord(ev_hydra_h0_done_, h_st));
                hydra_h0_event_pending_ = true;
            }
        }
        // Sync DFlash-2 5L context KV rings with ONLY `n_commit` accepted taps (`d_pos_ids_[0..n_commit-1]` is intact!)
        if (drafter_enabled_) {
            dflash2_ingest_ctx_kv(n_commit, d_pos_ids_, st_main_);
            if (optc_nemo_dflash_l4_sparse() && d_dflash_l4_topk_ != nullptr &&
                n_qsa_layers_ > 0 && cur_pos_ + accepted >= idx_budget_) {
                const bool stride_on = (kv_retrieve_stride_ > 1) && (st_in.n_verify <= stride_topk_cap_) && (d_dsa_topk_prev_ != nullptr);
                const int32_t* last_qsa_topk = stride_on
                    ? (d_dsa_topk_prev_ + static_cast<size_t>(n_qsa_layers_ - 1) * stride_topk_layer_elems_)
                    : d_dsa_topk_;
                nemo_launch::launch_nemo_copy_dsa_topk_win_row(
                    last_qsa_topk, nullptr, nullptr, nullptr,
                    d_dflash_l4_topk_, idx_budget_, st_in.n_verify, accepted, st_main_);
            }
        }
        cur_pos_ += n_commit;
        if (live_valid_) {
            live_tokens_.insert(live_tokens_.end(), st_in.toks, st_in.toks + n_commit);
            if (static_cast<int>(live_tokens_.size()) != cur_pos_) live_valid_ = false;
        }
        return n_commit;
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
        SamVerifyInFlight inflight{};
        sam_verify_launch_locked(anchor, draft_cands, K, sp, greedy, inflight);
        return sam_verify_finish_locked(inflight, out_emitted, out_accepted);
    }

    // Linear DFlash-2 draft chain + top-K candidate readout for grammar-collapsed speculation.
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
        const int k_out = std::min(S, max_k);
        const int K_sel = std::min(dflash_cfg_.selector_top_k, 32);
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
        wddm_safe_wait_event(ev_done_);
        for (int i = 0; i < k_out; ++i) {
            int32_t dt = tmp_toks[static_cast<size_t>(1 + i)];
            if (dt < 0 || dt >= V_) dt = 0;
            out_drafts[i] = dt;
        }
        return k_out;
    }

    // Zero-Sync Parallel Grammar-Collapsed Speculative Verification (`TVD = 0` exact for greedy & sampled!):
    // Launches full CUDA-graphed `ensure_sam_graph(bucket, greedy)` (or eager `forward_target`),
    // overlaps CPU FSM bitmask computation + async H2D while GPU runs 48L Nano, then applies
    // batched FSM bitmask onto `d_logits_` and re-samples on GPU in ONE sync!
    int sam_verify_burst_masked_locked(
        int32_t anchor,
        const int32_t* draft_cands,
        int K,
        const nemo_launch::SampleParamsDevice& sp,
        bool greedy,
        const JsonSchemaFsm& solo_fsm,
        const std::vector<JsonFsmSnapshot>& row_states,
        int32_t* out_emitted, // [K + 1]
        int& out_accepted
    ) {
        SamVerifyInFlight st_in{};
        sync_hydra_h0_to_main_locked();
        st_in.K        = K;
        st_in.n_verify = K + 1;
        st_in.sp       = sp;
        st_in.zpen     = 0;
        st_in.toks[0]  = anchor;
        for (int i = 0; i < K; ++i) {
            st_in.draft_cands[i] = draft_cands[i];
            st_in.toks[1 + i]    = draft_cands[i];
        }
        for (int i = 0; i < st_in.n_verify; ++i) {
            st_in.poss[i] = cur_pos_ + i;
        }

        // For `17 <= n_verify <= 32` when `OPTC_NANO_GRAMMAR_K31` is active, jump straight to bucket 4
        // (`T_b = 32`) so Nano K=31 pure-bridge instantiates AT MOST ONE extra SAM graph (`T=32`).
        const bool k31_bucket_shortcut =
            optc_env_bool_flag("OPTC_NANO_GRAMMAR_K31", true) &&
            (st_in.n_verify > 16) && (st_in.n_verify <= 32);
        const int bucket = optc_nemo_sam_graphs_enabled()
            ? (k31_bucket_shortcut ? 4 : choose_sam_bucket(st_in.n_verify))
            : -1;
        const int sam_commit_slots = cur_pos_ + std::max(
            st_in.n_verify,
            (bucket >= 0 && cur_pos_ + sam_bucket_size(bucket) <= max_ctx_)
                ? sam_bucket_size(bucket) : st_in.n_verify);
        ensure_qsa_kv_committed_locked(sam_commit_slots);

        cudaGraphExec_t exec = nullptr;
        int T_b = st_in.n_verify;
        if (bucket >= 0) {
            const int cand_tb = sam_bucket_size(bucket);
            if (cur_pos_ + cand_tb <= max_ctx_) {
                exec = ensure_sam_graph(bucket, greedy);
                if (exec != nullptr) T_b = cand_tb;
            }
        }

        const bool use_n5_stage = optc_nemo_n5_outgraph() && (h_sam_stage_ != nullptr);
        if (exec != nullptr) {
            for (int i = st_in.n_verify; i < T_b; ++i) {
                st_in.toks[i] = st_in.toks[st_in.n_verify - 1];
                st_in.poss[i] = cur_pos_ + i;
            }
            if (use_n5_stage) {
                std::memcpy(h_sam_stage_->toks, st_in.toks, static_cast<size_t>(T_b) * sizeof(int32_t));
                std::memcpy(h_sam_stage_->poss, st_in.poss, static_cast<size_t>(T_b) * sizeof(int32_t));
                std::atomic_thread_fence(std::memory_order_release);
                nemo_launch::launch_unpack_sam_inputs(
                    d_sam_stage_->toks, d_sam_stage_->poss,
                    d_tok_in_, d_pos_ids_, d_sp_, d_use_pen_,
                    st_in.sp, st_in.zpen, T_b, st_main_);
            } else {
                OPTC_CK(cudaMemcpyAsync(d_sp_, &st_in.sp, sizeof(st_in.sp), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_use_pen_, &st_in.zpen, sizeof(st_in.zpen), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_tok_in_, st_in.toks, static_cast<size_t>(T_b) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_pos_ids_, st_in.poss, static_cast<size_t>(T_b) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st_main_));
            }
            OPTC_CK(cudaGraphLaunch(exec, st_main_));
        } else {
            if (use_n5_stage) {
                std::memcpy(h_sam_stage_->toks, st_in.toks, static_cast<size_t>(st_in.n_verify) * sizeof(int32_t));
                std::memcpy(h_sam_stage_->poss, st_in.poss, static_cast<size_t>(st_in.n_verify) * sizeof(int32_t));
                std::atomic_thread_fence(std::memory_order_release);
                nemo_launch::launch_unpack_sam_inputs(
                    d_sam_stage_->toks, d_sam_stage_->poss,
                    d_tok_in_, d_pos_ids_, d_sp_, d_use_pen_,
                    st_in.sp, st_in.zpen, st_in.n_verify, st_main_);
            } else {
                OPTC_CK(cudaMemcpyAsync(d_sp_, &st_in.sp, sizeof(st_in.sp), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_use_pen_, &st_in.zpen, sizeof(st_in.zpen), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_tok_in_, st_in.toks, static_cast<size_t>(st_in.n_verify) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_pos_ids_, st_in.poss, static_cast<size_t>(st_in.n_verify) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st_main_));
            }
            forward_target(st_in.n_verify, /*is_spec_verify=*/true, /*compute_all_logits=*/true,
                           /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true, /*is_tree_verify=*/false,
                           nullptr, nullptr, /*is_sam_verify=*/true);
        }
        // Flush WDDM so 48L target forward starts on GPU IMMEDIATELY while CPU computes FSM masks!
        (void)cudaStreamQuery(st_main_);

        FsmGpuMaskBuffer::BatchUpload fsm_up{};
        try {
            fsm_up = fsm_mask_buf_.upload_spec_snapshots(
                solo_fsm, row_states, V_, st_main_, static_cast<size_t>(st_in.n_verify));
        } catch (...) {
            (void)cudaStreamSynchronize(st_main_);
            throw;
        }
        if (fsm_up.n_active_rows > 0) {
            nemo_launch::launch_nemo_apply_token_bitmask_batch(
                d_logits_, fsm_up.d_masks, st_in.n_verify, V_,
                static_cast<size_t>(V_), fsm_up.mask_row_stride, fsm_up.d_active, st_main_);
        }
        nemo_launch::launch_sample_logits(
            d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
            d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, &d_mapped_io_->out_tok[0],
            st_in.n_verify, V_, greedy, st_main_);
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        return sam_verify_finish_locked(st_in, out_emitted, out_accepted);
    }

    // Out-of-line helper so `generate()`'s unconstrained hot loop keeps identical codegen/frame to baseline.
#ifdef _MSC_VER
    __declspec(noinline)
#else
    __attribute__((noinline))
#endif
    int run_grammar_collapsed_spec_step_locked(
        int32_t anchor,
        int chunk_token_cap,
        const nemo_launch::SampleParamsDevice& sp,
        bool greedy,
        bool want_logprobs,
        int req_lp_top_k,
        const JsonSchemaFsm& solo_fsm,
        int32_t* out_emitted, // [nemo_launch::kMaxSamTokens]
        int& out_drafted,
        int& out_accepted
    ) {
        out_drafted  = 0;
        out_accepted = 0;
        const bool k31_on = optc_env_bool_flag("OPTC_NANO_GRAMMAR_K31", true);
        const int gdp_t_cap = (n_gdp_layers_ > 0) ? gdp_sam_commit_cache_.T_cap : nemo_launch::kMaxSamTokens;
        const int avail_t_cap = std::min({static_cast<int>(nemo_launch::kMaxSamTokens), T_max_, logits_rows_, gdp_t_cap});
        const int k_cap_policy = (k31_on && avail_t_cap >= 32) ? 31 : std::min(15, avail_t_cap - 1);
        const int max_k_cap = std::min({
            k_cap_policy,
            chunk_token_cap - 1,
            max_ctx_ - cur_pos_ - 3
        });
        if (max_k_cap < 1) return 0;

        GrammarSpecPlan gplan;
        bool used_pure_bridge = false;
        if (!solo_fsm.in_thinking_prefix()) {
            GrammarSpecPlan bplan = solo_fsm.build_spec_plan(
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
            int32_t d_raw[nemo_launch::kMaxSamTokens];
            std::vector<int32_t> cand_ids;
            int cand_k = 0;
            const int n_dr = draft_dflash2_linear_to_host_locked(
                anchor, cur_pos_, d_raw, max_k_cap, cand_ids, cand_k);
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
            gplan = solo_fsm.build_spec_plan(
                (n_dr > 0) ? d_raw : nullptr, n_dr, max_k_cap,
                c_lists.empty() ? nullptr : c_lists.data(),
                /*allow_bridge_stitch=*/true, /*allow_schema_key_order=*/true);
        }

        const int K_run = static_cast<int>(gplan.draft_tokens.size());
        if (K_run < 1) return 0;

        out_drafted = K_run;
        const int n_commit = sam_verify_burst_masked_locked(
            anchor, gplan.draft_tokens.data(), K_run, sp, greedy,
            solo_fsm, gplan.row_states, out_emitted, out_accepted);

        if (want_logprobs && n_commit > 0) {
            const int lp_n = std::min(n_commit, kLogprobsMaxRows);
            nemo_launch::launch_nemo_gpu_top_logprobs(
                d_logits_, nullptr, d_out_tok_, nullptr, d_lp_out_,
                lp_n, V_, static_cast<size_t>(V_), req_lp_top_k, st_main_);
            OPTC_CK(cudaMemcpyAsync(
                h_lp_out_pinned_, d_lp_out_,
                static_cast<size_t>(lp_n) * sizeof(GpuTokenLogprobPod),
                cudaMemcpyDeviceToHost, st_main_));
            OPTC_CK(cudaEventRecord(ev_done_, st_main_));
            wddm_safe_wait_event(ev_done_);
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
                if (ids[static_cast<size_t>(n - k)] != ids[static_cast<size_t>(n - k - p)]) {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        if (w >= 72) {
            constexpr int P = 24;
            int hits = 1;
            const int start = n - w;
            for (int pos = n - 2 * P; pos >= start; --pos) {
                if (ids[static_cast<size_t>(pos)] != ids[static_cast<size_t>(n - P)] ||
                    ids[static_cast<size_t>(pos + P - 1)] != ids[static_cast<size_t>(n - 1)]) {
                    continue;
                }
                bool eq = true;
                for (int k = 1; k < P - 1; ++k) {
                    if (ids[static_cast<size_t>(pos + k)] != ids[static_cast<size_t>(n - P + k)]) {
                        eq = false;
                        break;
                    }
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
                    if (ids[static_cast<size_t>(pos)] != ids[static_cast<size_t>(n - P16)] ||
                        ids[static_cast<size_t>(pos + P16 - 1)] != ids[static_cast<size_t>(n - 1)]) {
                        continue;
                    }
                    bool eq = true;
                    for (int k = 1; k < P16 - 1; ++k) {
                        if (ids[static_cast<size_t>(pos + k)] != ids[static_cast<size_t>(n - P16 + k)]) {
                            eq = false;
                            break;
                        }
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
        if (cold_kv_enabled_) return;
        const size_t max_snap_ram = effective_prefix_snap_max_bytes();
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
        if (!snap_phase2_pending_ || pending_snap_node_id_ == RadixPrefixPool<PrefixSnapshot>::kInvalidNode) {
            snap_phase2_pending_ = false;
            return;
        }
        const PrefixSnapshot* snap_ptr = prefix_pool_.get_payload(pending_snap_node_id_);
        if (!snap_ptr || !snap_ptr->buf.raw()) {
            snap_phase2_pending_ = false;
            return;
        }
        const PrefixSnapshot& snap = *snap_ptr;
        uint8_t* base = const_cast<uint8_t*>(snap.buf.raw());
        const int plen = snap.prefix_len;

        // Phase 2: Append-only KV/DSA/FULL-ring state [0..plen-1] (never mutated by decode!)
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const QsaKvLayerState& kv = qsa_kv_[q];
            const size_t nb_k = snap.qsa_k_bytes_per_layer;
            const size_t nb_v = snap.qsa_v_bytes_per_layer;
            if (kv_mode_ == KvMode::FP16) {
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_data[q], kv.K_pages_f16, nb_k, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_v_data[q], kv.V_pages_f16, nb_v, cudaMemcpyDeviceToHost, st_snap_));
            } else if (kv_mode_ == KvMode::K8V8) {
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_data[q], kv.K_pages_i8, nb_k, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_v_data[q], kv.V_pages_i8, nb_v, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_sc[q], kv.K_scales, static_cast<size_t>(plen) * sizeof(float), cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_v_sc[q], kv.V_scales, static_cast<size_t>(plen) * sizeof(float), cudaMemcpyDeviceToHost, st_snap_));
            } else {
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_k_data[q], kv.K_pages_u4, nb_k, cudaMemcpyDeviceToHost, st_snap_));
                OPTC_CK(cudaMemcpyAsync(base + snap.off_qsa_v_data[q], kv.V_pages_u4, nb_v, cudaMemcpyDeviceToHost, st_snap_));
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

    void sync_pending_restore_host_nothrow_locked() noexcept {
        if (restore_in_flight_) {
            if (ev_restore_all_done_) (void)cudaEventSynchronize(ev_restore_all_done_);
            restore_in_flight_      = false;
            restore_target_fenced_  = false;
            restore_all_fenced_     = false;
        }
    }

    void sync_pending_restore_host_locked() {
        if (restore_in_flight_) {
            OPTC_CK(cudaEventSynchronize(ev_restore_all_done_));
            restore_in_flight_      = false;
            restore_target_fenced_  = false;
            restore_all_fenced_     = false;
        }
    }

    void fence_restore_target_on_main_locked() {
        if (restore_in_flight_ && !restore_target_fenced_) {
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_restore_target_done_, 0));
            restore_target_fenced_ = true;
        }
    }

    void fence_restore_all_on_main_locked() {
        if (restore_in_flight_ && !restore_all_fenced_) {
            OPTC_CK(cudaStreamWaitEvent(st_main_, ev_restore_all_done_, 0));
            restore_target_fenced_ = true;
            restore_all_fenced_    = true;
        }
    }

    void sync_pending_snapshot_locked() {
        sync_pending_restore_host_locked();
        if (snap_phase2_pending_) {
            enqueue_deferred_snapshot_phase2_locked();
        }
        if (snap_in_flight_) {
            OPTC_CK(cudaEventSynchronize(ev_snap_all_done_));
            snap_in_flight_ = false;
        }
        if (pending_snap_node_id_ != RadixPrefixPool<PrefixSnapshot>::kInvalidNode) {
            (void)prefix_pool_.unpin(pending_snap_node_id_);
            pending_snap_node_id_ = RadixPrefixPool<PrefixSnapshot>::kInvalidNode;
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

        const size_t kv_k_bytes = static_cast<size_t>(plen) * kv_k_bytes_per_tok();
        const size_t kv_v_bytes = static_cast<size_t>(plen) * kv_v_bytes_per_tok();
        const size_t sc_bytes  = (kv_mode_ == KvMode::FP16) ? 0ULL : (static_cast<size_t>(plen) * sizeof(float));
        const size_t idx_bytes = use_fp8_dsa_
            ? (static_cast<size_t>(plen) * idx_d_ * sizeof(uint8_t))
            : (static_cast<size_t>(plen) * idx_d_ * sizeof(__half));
        const size_t idx_sc_bytes = use_fp8_dsa_ ? (static_cast<size_t>(plen) * sizeof(uint8_t)) : 0ULL;

        if (out_snap) {
            out_snap->qsa_k_bytes_per_layer   = kv_k_bytes;
            out_snap->qsa_v_bytes_per_layer   = kv_v_bytes;
            out_snap->qsa_idx_bytes_per_layer = idx_bytes;
            out_snap->off_qsa_k_data.resize(static_cast<size_t>(n_qsa_layers_));
            out_snap->off_qsa_v_data.resize(static_cast<size_t>(n_qsa_layers_));
            out_snap->off_qsa_k_sc.resize(static_cast<size_t>(n_qsa_layers_));
            out_snap->off_qsa_v_sc.resize(static_cast<size_t>(n_qsa_layers_));
            out_snap->off_qsa_k_idx.resize(static_cast<size_t>(n_qsa_layers_));
            out_snap->off_qsa_k_idx_sc.resize(static_cast<size_t>(n_qsa_layers_));
        }
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const size_t ok = reserve(kv_k_bytes);
            const size_t ov = reserve(kv_v_bytes);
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

    size_t compute_inplace_checkpoint_layout(int plen, InplacePrefixCheckpoint* out_ck) const {
        size_t off = 0;
        auto reserve = [&](size_t nb) -> size_t {
            const size_t cur = off;
            off += align256(nb);
            return cur;
        };
        const size_t s_bytes = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16);
        if (out_ck) {
            out_ck->off_gdp_S.resize(static_cast<size_t>(n_gdp_layers_));
            out_ck->off_gdp_conv.resize(static_cast<size_t>(n_gdp_layers_));
        }
        for (int g = 0; g < n_gdp_layers_; ++g) {
            const size_t os = reserve(s_bytes);
            const size_t oc = reserve(c_bytes);
            if (out_ck) {
                out_ck->off_gdp_S[static_cast<size_t>(g)]    = os;
                out_ck->off_gdp_conv[static_cast<size_t>(g)] = oc;
            }
        }
        const size_t o_logits = reserve(static_cast<size_t>(V_) * sizeof(float));
        if (out_ck) out_ck->off_last_logits = o_logits;

        if (drafter_enabled_) {
            const int nl = dflash_cfg_.n_layers;
            if (out_ck) {
                out_ck->off_dflash_k.assign(static_cast<size_t>(nl), 0ULL);
                out_ck->off_dflash_v.assign(static_cast<size_t>(nl), 0ULL);
                out_ck->dflash_saved_slots.assign(static_cast<size_t>(nl), 0);
            }
            for (int l = 0; l < nl; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                const bool is_append_only_ring = DL.is_full_attn && (DL.window >= max_ctx_);
                if (is_append_only_ring) continue;
                const int saved_slots = std::min(plen, DL.ring_cap);
                const size_t rbytes = static_cast<size_t>(dflash_cfg_.Hkv) *
                                      static_cast<size_t>(saved_slots) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                const size_t ok = reserve(rbytes);
                const size_t ov = reserve(rbytes);
                if (out_ck) {
                    const size_t ls = static_cast<size_t>(l);
                    out_ck->off_dflash_k[ls]       = ok;
                    out_ck->off_dflash_v[ls]       = ov;
                    out_ck->dflash_saved_slots[ls] = saved_slots;
                }
            }
        }
        return off;
    }

    void start_async_inplace_checkpoint_locked(
        const std::vector<int32_t>& prompt_ids,
        int32_t first_tok,
        bool has_greedy_tok
    ) {
        if (prompt_ids.empty()) return;
        sync_pending_snapshot_locked();
        const int plen = static_cast<int>(prompt_ids.size());
        inplace_prefix_.valid = false;
        const size_t need_bytes = compute_inplace_checkpoint_layout(plen, &inplace_prefix_);
        if (need_bytes == 0) {
            inplace_prefix_.tokens.clear();
            return;
        }
        if (!inplace_prefix_.buf.ptr || inplace_prefix_.buf.bytes < need_bytes) {
            if (!inplace_prefix_.buf.alloc(need_bytes)) {
                inplace_prefix_.tokens.clear();
                return;
            }
        }
        inplace_prefix_.tokens              = prompt_ids;
        inplace_prefix_.prefix_len          = plen;
        inplace_prefix_.greedy_next_tok     = first_tok;
        inplace_prefix_.has_greedy_next_tok = has_greedy_tok;
        inplace_prefix_.has_drafter         = drafter_enabled_;
        inplace_prefix_.fp8_dsa             = use_fp8_dsa_;
        inplace_prefix_.kv_mode             = kv_mode_;
        inplace_prefix_.steering_salt       = live_steering_salt_;

        uint8_t* base = inplace_prefix_.buf.raw();
        const size_t s_bytes = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16);

        OPTC_CK(cudaEventRecord(ev_snap_start_, st_main_));
        OPTC_CK(cudaStreamWaitEvent(st_snap_, ev_snap_start_, 0));
        for (int g = 0; g < n_gdp_layers_; ++g) {
            OPTC_CK(cudaMemcpyAsync(base + inplace_prefix_.off_gdp_S[g], gdp_state_[g].S_live,
                                    s_bytes, cudaMemcpyDeviceToHost, st_snap_));
            OPTC_CK(cudaMemcpyAsync(base + inplace_prefix_.off_gdp_conv[g], gdp_state_[g].conv_live,
                                    c_bytes, cudaMemcpyDeviceToHost, st_snap_));
        }
        OPTC_CK(cudaMemcpyAsync(base + inplace_prefix_.off_last_logits, d_logits_,
                                static_cast<size_t>(V_) * sizeof(float), cudaMemcpyDeviceToHost, st_snap_));
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                const int saved = inplace_prefix_.dflash_saved_slots[static_cast<size_t>(l)];
                if (saved <= 0) continue;
                if (saved >= DL.ring_cap) {
                    const size_t rbytes = static_cast<size_t>(dflash_cfg_.Hkv) *
                                          static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    OPTC_CK(cudaMemcpyAsync(base + inplace_prefix_.off_dflash_k[l], dflash_k_rings_[l],
                                            rbytes, cudaMemcpyDeviceToHost, st_snap_));
                    OPTC_CK(cudaMemcpyAsync(base + inplace_prefix_.off_dflash_v[l], dflash_v_rings_[l],
                                            rbytes, cudaMemcpyDeviceToHost, st_snap_));
                } else {
                    const size_t width  = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    const size_t spitch = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    OPTC_CK(cudaMemcpy2DAsync(base + inplace_prefix_.off_dflash_k[l], width, dflash_k_rings_[l], spitch,
                                              width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyDeviceToHost, st_snap_));
                    OPTC_CK(cudaMemcpy2DAsync(base + inplace_prefix_.off_dflash_v[l], width, dflash_v_rings_[l], spitch,
                                              width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyDeviceToHost, st_snap_));
                }
            }
        }
        if (drafter_enabled_ && d_dflash_l4_topk_ != nullptr && idx_budget_ > 0 && plen > idx_budget_) {
            inplace_prefix_.dflash_l4_topk.resize(static_cast<size_t>(idx_budget_));
            OPTC_CK(cudaMemcpyAsync(inplace_prefix_.dflash_l4_topk.data(), d_dflash_l4_topk_,
                                    static_cast<size_t>(idx_budget_) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, st_snap_));
        } else {
            inplace_prefix_.dflash_l4_topk.clear();
        }
        OPTC_CK(cudaEventRecord(ev_snap_gdp_done_, st_snap_));
        OPTC_CK(cudaStreamWaitEvent(st_main_, ev_snap_gdp_done_, 0));
        OPTC_CK(cudaEventRecord(ev_snap_all_done_, st_snap_));
        snap_in_flight_ = true;
        inplace_prefix_.valid = true;
    }

    void restore_inplace_checkpoint_locked(bool restore_logits) {
        sync_pending_snapshot_locked();
        const uint8_t* base = inplace_prefix_.buf.raw();
        const int plen = inplace_prefix_.prefix_len;
        ensure_qsa_kv_committed_locked(plen);
        const size_t s_bytes = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16);
        const bool async_restore = optc_nemo_z8_async_restore() && (st_snap_ != nullptr);
        cudaStream_t dma_st = async_restore ? st_snap_ : st_main_;

        // Reset token counts & step state (including d_dflash_l4_topk_ sentinel) on st_main_
        // BEFORE recording ev_snap_start_ so st_snap_ H2D restores never race with or get wiped by memset!
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
        reset_track_d3b_step_state_locked();

        struct AsyncDmaAbortGuard {
            cudaStream_t st = nullptr;
            bool committed  = false;
            ~AsyncDmaAbortGuard() noexcept {
                if (!committed && st != nullptr) {
                    (void)cudaStreamSynchronize(st);
                }
            }
        } dma_guard{async_restore ? st_snap_ : nullptr, false};

        if (async_restore) {
            OPTC_CK(cudaEventRecord(ev_snap_start_, st_main_));
            OPTC_CK(cudaStreamWaitEvent(st_snap_, ev_snap_start_, 0));
        }
        // Priority 0: Restore last logits FIRST so exact-hit Token 0 sampling overlaps with heavy state H2D!
        if (restore_logits) {
            OPTC_CK(cudaMemcpyAsync(d_logits_, base + inplace_prefix_.off_last_logits,
                                    static_cast<size_t>(V_) * sizeof(float), cudaMemcpyHostToDevice, dma_st));
            if (async_restore) {
                OPTC_CK(cudaEventRecord(ev_snap_gdp_done_, st_snap_));
            }
        }
        // Phase 1: Target GDP recurrent state + 8 KiB L4 top-K (fenced before delta-suffix forward_target!)
        for (int g = 0; g < n_gdp_layers_; ++g) {
            OPTC_CK(cudaMemcpyAsync(gdp_state_[g].S_live, base + inplace_prefix_.off_gdp_S[g],
                                    s_bytes, cudaMemcpyHostToDevice, dma_st));
            OPTC_CK(cudaMemcpyAsync(gdp_state_[g].conv_live, base + inplace_prefix_.off_gdp_conv[g],
                                    c_bytes, cudaMemcpyHostToDevice, dma_st));
        }
        if (drafter_enabled_ && d_dflash_l4_topk_ != nullptr &&
            inplace_prefix_.dflash_l4_topk.size() == static_cast<size_t>(idx_budget_)) {
            OPTC_CK(cudaMemcpyAsync(d_dflash_l4_topk_, inplace_prefix_.dflash_l4_topk.data(),
                                    static_cast<size_t>(idx_budget_) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, dma_st));
        }
        if (async_restore) {
            OPTC_CK(cudaEventRecord(ev_restore_target_done_, st_snap_));
        }
        // Phase 2: Drafter SWA/FULL KV rings (overlaps with delta-suffix target prefill on st_main_!)
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                const int saved = inplace_prefix_.dflash_saved_slots[static_cast<size_t>(l)];
                if (saved <= 0) continue;
                if (saved >= DL.ring_cap) {
                    const size_t rbytes = static_cast<size_t>(dflash_cfg_.Hkv) *
                                          static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    OPTC_CK(cudaMemcpyAsync(dflash_k_rings_[l], base + inplace_prefix_.off_dflash_k[l],
                                            rbytes, cudaMemcpyHostToDevice, dma_st));
                    OPTC_CK(cudaMemcpyAsync(dflash_v_rings_[l], base + inplace_prefix_.off_dflash_v[l],
                                            rbytes, cudaMemcpyHostToDevice, dma_st));
                } else {
                    const size_t width  = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    const size_t dpitch = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    OPTC_CK(cudaMemcpy2DAsync(dflash_k_rings_[l], dpitch, base + inplace_prefix_.off_dflash_k[l], width,
                                              width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyHostToDevice, dma_st));
                    OPTC_CK(cudaMemcpy2DAsync(dflash_v_rings_[l], dpitch, base + inplace_prefix_.off_dflash_v[l], width,
                                              width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyHostToDevice, dma_st));
                }
            }
        }
        if (async_restore) {
            OPTC_CK(cudaEventRecord(ev_restore_all_done_, st_snap_));
            restore_in_flight_      = true;
            restore_target_fenced_  = false;
            restore_all_fenced_     = false;
            dma_guard.committed     = true;
            if (restore_logits) {
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_snap_gdp_done_, 0));
            }
        }
        cur_pos_ = plen;
    }

    // Async pinned D2H prefix snapshot on `st_snap_`:
    //   Phase 1 (`gdp_S`, `gdp_conv`, `d_logits_`, SWA rings) -> `ev_snap_gdp_done_` -> GPU wait on `st_main_`
    //   Phase 2 (`qsa_kv_[0..plen-1]`, FULL rings) -> runs 100% asynchronously alongside decode!
    //   When full KV snapshot exceeds `max_snap_ram` (>=256K), falls back to O(1) in-place VRAM checkpoint!
    void start_async_prefix_snapshot_locked(
        const std::vector<int32_t>& prompt_ids,
        int32_t first_tok,
        bool has_greedy_tok
    ) {
        const size_t max_snap_ram = effective_prefix_snap_max_bytes();
        if (max_snap_ram == 0 || prompt_ids.empty()) return;

        sync_pending_snapshot_locked();

        const int plen = static_cast<int>(prompt_ids.size());
        if (cold_kv_enabled_) {
            start_async_inplace_checkpoint_locked(prompt_ids, first_tok, has_greedy_tok);
            return;
        }
        PrefixSnapshot snap{};
        const size_t total_bytes = compute_snapshot_layout(plen, &snap);
        if (total_bytes == 0) return;
        if (total_bytes > max_snap_ram) {
            start_async_inplace_checkpoint_locked(prompt_ids, first_tok, has_greedy_tok);
            return;
        }

        // O(L) RadixPrefixPool check: avoid duplicating an identical cached snapshot
        const uint64_t snap_salt = live_steering_salt_;
        const auto existing_match = prefix_pool_.match_longest(prompt_ids, snap_salt);
        if (existing_match.matched_payload_tokens == prompt_ids.size()) {
            PrefixSnapshot* s = prefix_pool_.get_payload(existing_match.deepest_with_payload_node);
            if (s && s->has_drafter == drafter_enabled_ &&
                s->fp8_dsa == use_fp8_dsa_ && s->kv_mode == kv_mode_ &&
                s->steering_salt == snap_salt) {
                if (has_greedy_tok && !s->has_greedy_next_tok) {
                    s->greedy_next_tok = first_tok;
                    s->has_greedy_next_tok = true;
                    s->disk_persisted = false;
                }
                return;
            }
        }

        // Leaf-first LRU eviction via RadixPrefixPool until within host RAM budget (recycling a pinned buffer if large enough!)
        PinnedHostBuf recycled;
        if (snap_small_pool_buf_.ptr && total_bytes <= snap_small_pool_buf_.bytes) {
            recycled = std::move(snap_small_pool_buf_);
        } else if (snap_pool_buf_.ptr && snap_pool_buf_.bytes >= total_bytes &&
                   (total_bytes > (64ULL << 20) || snap_pool_buf_.bytes <= (64ULL << 20))) {
            recycled = std::move(snap_pool_buf_);
        }
        const size_t needed_ram = recycled.ptr ? recycled.bytes : total_bytes;
        const size_t target_ram = (max_snap_ram > needed_ram) ? (max_snap_ram - needed_ram) : 0ULL;
        (void)prefix_pool_.evict_to_budget(
            target_ram, /*max_vram_bytes=*/0,
            [&](RadixPrefixPool<PrefixSnapshot>::Node& evicted) {
                if (!recycled.ptr && evicted.payload.has_value() &&
                    evicted.payload->buf.bytes >= total_bytes) {
                    recycled = std::move(evicted.payload->buf);
                }
            });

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
        snap.steering_salt       = snap_salt;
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
        if (drafter_enabled_ && d_dflash_l4_topk_ != nullptr && idx_budget_ > 0 && plen > idx_budget_) {
            snap.dflash_l4_topk.resize(static_cast<size_t>(idx_budget_));
            OPTC_CK(cudaMemcpyAsync(snap.dflash_l4_topk.data(), d_dflash_l4_topk_,
                                    static_cast<size_t>(idx_budget_) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, st_snap_));
        }
        OPTC_CK(cudaEventRecord(ev_snap_gdp_done_, st_snap_));
        OPTC_CK(cudaStreamWaitEvent(st_main_, ev_snap_gdp_done_, 0));
        OPTC_CK(cudaEventRecord(ev_snap_all_done_, st_snap_));
        snap_in_flight_ = true;

        const size_t ram_b = snap.host_bytes;
        const auto nid = prefix_pool_.insert(
            prompt_ids, std::optional<PrefixSnapshot>(std::move(snap)),
            ram_b, /*vram_bytes=*/0, /*kv_page_id=*/-1, /*disk_hash=*/"", snap_salt);
        if (nid != RadixPrefixPool<PrefixSnapshot>::kInvalidNode) {
            (void)prefix_pool_.pin(nid); // Keep pinned until Phase 2 DMA completes!
            pending_snap_node_id_ = nid;
            snap_phase2_pending_ = true;
            if (!optc_nemo_snap_phase2_defer()) {
                enqueue_deferred_snapshot_phase2_locked();
            }
        } else {
            // Fallback drain if insert unexpectedly refused
            OPTC_CK(cudaEventSynchronize(ev_snap_all_done_));
            snap_in_flight_ = false;
        }
    }

    const PrefixSnapshot* find_best_prefix_snapshot_locked(
        const std::vector<int32_t>& prompt_ids,
        uint64_t steering_salt = 0ULL
    ) {
        if (prompt_ids.empty()) return nullptr;
        const auto m = prefix_pool_.match_longest(prompt_ids, steering_salt);
        auto nid = m.deepest_with_payload_node;
        while (nid != RadixPrefixPool<PrefixSnapshot>::kInvalidNode &&
               nid != RadixPrefixPool<PrefixSnapshot>::kRootNode) {
            const PrefixSnapshot* snap = prefix_pool_.get_payload(nid);
            if (snap != nullptr &&
                snap->has_drafter == drafter_enabled_ &&
                snap->fp8_dsa == use_fp8_dsa_ &&
                snap->kv_mode == kv_mode_ &&
                snap->steering_salt == steering_salt &&
                snap->prefix_len > 0 &&
                snap->prefix_len <= static_cast<int>(prompt_ids.size())) {
                return snap;
            }
            const auto* node = prefix_pool_.get_node(nid);
            nid = node ? node->parent : RadixPrefixPool<PrefixSnapshot>::kInvalidNode;
        }
        return nullptr;
    }

    void restore_prefix_snapshot_locked(const PrefixSnapshot& snap, bool restore_logits) {
        sync_pending_snapshot_locked();
        inplace_prefix_.valid = false;
        inplace_prefix_.tokens.clear();
        const uint8_t* base = snap.buf.raw();
        const int plen = snap.prefix_len;
        ensure_qsa_kv_committed_locked(plen);
        const size_t s_bytes = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16);
        const bool async_restore = optc_nemo_z8_async_restore() && (st_snap_ != nullptr);
        cudaStream_t dma_st = async_restore ? st_snap_ : st_main_;

        // Reset token counts & step state (including d_dflash_l4_topk_ sentinel) on st_main_
        // BEFORE recording ev_snap_start_ so st_snap_ H2D restores never race with or get wiped by memset!
        OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
        reset_track_d3b_step_state_locked();

        struct AsyncDmaAbortGuard {
            cudaStream_t st = nullptr;
            bool committed  = false;
            ~AsyncDmaAbortGuard() noexcept {
                if (!committed && st != nullptr) {
                    (void)cudaStreamSynchronize(st);
                }
            }
        } dma_guard{async_restore ? st_snap_ : nullptr, false};

        if (async_restore) {
            OPTC_CK(cudaEventRecord(ev_snap_start_, st_main_));
            OPTC_CK(cudaStreamWaitEvent(st_snap_, ev_snap_start_, 0));
        }
        // Priority 0: Restore last logits FIRST so exact-hit Token 0 sampling overlaps with heavy state H2D!
        if (restore_logits) {
            OPTC_CK(cudaMemcpyAsync(d_logits_, base + snap.off_last_logits,
                                    static_cast<size_t>(V_) * sizeof(float), cudaMemcpyHostToDevice, dma_st));
            if (async_restore) {
                OPTC_CK(cudaEventRecord(ev_snap_gdp_done_, st_snap_));
            }
        }
        // Phase 1: Target GDP recurrent state + QSA paged KV/DSA state + 8 KiB L4 top-K
        //          (fenced before delta-suffix forward_target so L4 top-K writes never race!)
        for (int g = 0; g < n_gdp_layers_; ++g) {
            OPTC_CK(cudaMemcpyAsync(gdp_state_[g].S_live, base + snap.off_gdp_S[g],
                                    s_bytes, cudaMemcpyHostToDevice, dma_st));
            OPTC_CK(cudaMemcpyAsync(gdp_state_[g].conv_live, base + snap.off_gdp_conv[g],
                                    c_bytes, cudaMemcpyHostToDevice, dma_st));
        }
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const QsaKvLayerState& kv = qsa_kv_[q];
            const size_t nb_k = snap.qsa_k_bytes_per_layer;
            const size_t nb_v = snap.qsa_v_bytes_per_layer;
            if (kv_mode_ == KvMode::FP16) {
                OPTC_CK(cudaMemcpyAsync(kv.K_pages_f16, base + snap.off_qsa_k_data[q], nb_k, cudaMemcpyHostToDevice, dma_st));
                OPTC_CK(cudaMemcpyAsync(kv.V_pages_f16, base + snap.off_qsa_v_data[q], nb_v, cudaMemcpyHostToDevice, dma_st));
            } else if (kv_mode_ == KvMode::K8V8) {
                OPTC_CK(cudaMemcpyAsync(kv.K_pages_i8, base + snap.off_qsa_k_data[q], nb_k, cudaMemcpyHostToDevice, dma_st));
                OPTC_CK(cudaMemcpyAsync(kv.V_pages_i8, base + snap.off_qsa_v_data[q], nb_v, cudaMemcpyHostToDevice, dma_st));
                OPTC_CK(cudaMemcpyAsync(kv.K_scales, base + snap.off_qsa_k_sc[q], static_cast<size_t>(plen) * sizeof(float), cudaMemcpyHostToDevice, dma_st));
                OPTC_CK(cudaMemcpyAsync(kv.V_scales, base + snap.off_qsa_v_sc[q], static_cast<size_t>(plen) * sizeof(float), cudaMemcpyHostToDevice, dma_st));
            } else {
                OPTC_CK(cudaMemcpyAsync(kv.K_pages_u4, base + snap.off_qsa_k_data[q], nb_k, cudaMemcpyHostToDevice, dma_st));
                OPTC_CK(cudaMemcpyAsync(kv.V_pages_u4, base + snap.off_qsa_v_data[q], nb_v, cudaMemcpyHostToDevice, dma_st));
                OPTC_CK(cudaMemcpyAsync(kv.K_scales, base + snap.off_qsa_k_sc[q], static_cast<size_t>(plen) * sizeof(float), cudaMemcpyHostToDevice, dma_st));
                OPTC_CK(cudaMemcpyAsync(kv.V_scales, base + snap.off_qsa_v_sc[q], static_cast<size_t>(plen) * sizeof(float), cudaMemcpyHostToDevice, dma_st));
            }
            if (use_fp8_dsa_) {
                OPTC_CK(cudaMemcpyAsync(kv.K_idx_pages_fp8, base + snap.off_qsa_k_idx[q], snap.qsa_idx_bytes_per_layer, cudaMemcpyHostToDevice, dma_st));
                OPTC_CK(cudaMemcpyAsync(kv.K_idx_scales_ue8m0, base + snap.off_qsa_k_idx_sc[q], static_cast<size_t>(plen) * sizeof(uint8_t), cudaMemcpyHostToDevice, dma_st));
            } else {
                OPTC_CK(cudaMemcpyAsync(kv.K_idx_pages, base + snap.off_qsa_k_idx[q], snap.qsa_idx_bytes_per_layer, cudaMemcpyHostToDevice, dma_st));
            }
        }
        if (drafter_enabled_ && d_dflash_l4_topk_ != nullptr &&
            snap.dflash_l4_topk.size() == static_cast<size_t>(idx_budget_)) {
            OPTC_CK(cudaMemcpyAsync(d_dflash_l4_topk_, snap.dflash_l4_topk.data(),
                                    static_cast<size_t>(idx_budget_) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, dma_st));
        }
        if (async_restore) {
            OPTC_CK(cudaEventRecord(ev_restore_target_done_, st_snap_));
        }
        // Phase 2: Drafter SWA/FULL KV rings (overlaps with delta-suffix target prefill on st_main_!)
        if (drafter_enabled_) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                const int saved = snap.dflash_saved_slots[static_cast<size_t>(l)];
                if (saved <= 0) continue;
                if (saved >= DL.ring_cap) {
                    const size_t rbytes = static_cast<size_t>(dflash_cfg_.Hkv) *
                                          static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    OPTC_CK(cudaMemcpyAsync(dflash_k_rings_[l], base + snap.off_dflash_k[l],
                                            rbytes, cudaMemcpyHostToDevice, dma_st));
                    OPTC_CK(cudaMemcpyAsync(dflash_v_rings_[l], base + snap.off_dflash_v[l],
                                            rbytes, cudaMemcpyHostToDevice, dma_st));
                } else {
                    const size_t width  = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    const size_t dpitch = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                    OPTC_CK(cudaMemcpy2DAsync(dflash_k_rings_[l], dpitch, base + snap.off_dflash_k[l], width,
                                              width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyHostToDevice, dma_st));
                    OPTC_CK(cudaMemcpy2DAsync(dflash_v_rings_[l], dpitch, base + snap.off_dflash_v[l], width,
                                              width, static_cast<size_t>(dflash_cfg_.Hkv), cudaMemcpyHostToDevice, dma_st));
                }
            }
        }
        if (async_restore) {
            OPTC_CK(cudaEventRecord(ev_restore_all_done_, st_snap_));
            restore_in_flight_      = true;
            restore_target_fenced_  = false;
            restore_all_fenced_     = false;
            dma_guard.committed     = true;
            if (restore_logits) {
                OPTC_CK(cudaStreamWaitEvent(st_main_, ev_snap_gdp_done_, 0));
            }
        }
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

    std::string disk_kv_fp_for_salt(uint64_t steering_salt) const {
        if (steering_salt == 0ULL) return disk_model_fp_;
        return disk_model_fp_ + "_" + thinkingless_salt_hex_tag(steering_salt);
    }

    bool persist_snapshot_to_disk_locked(PrefixSnapshot& snap) {
        if (!disk_kv_cache_) return false;
        std::vector<uint8_t> payload;
        if (!serialize_prefix_snapshot_locked(snap, payload)) return false;
        const std::string pfx_hash = DiskKvCache::hash_tokens_hex(snap.tokens);
        const std::string fp       = disk_kv_fp_for_salt(snap.steering_salt);
        // Track D3a-1: Write PHYLKV02 (parallel Merkle-hashed 4 MiB chunks) for pipelined IOCP/DMA restore!
        const DiskKvStatus st = disk_kv_cache_->put_parallel_hash(
            fp, pfx_hash, disk_kv_mode_,
            static_cast<uint64_t>(snap.prefix_len),
            payload.data(), payload.size(), kDiskSnapVersion);
        if (st == DiskKvStatus::kOk) {
            snap.disk_persisted = true;
            ++disk_kv_writes_;
            return true;
        }
        return false;
    }

    // Track D3a-1: Async IOCP/DMA Disk KV Restore (preserves PHYLKV01 & PHYLKV02 backward compatibility).
    // On hit, streams NVMe chunks directly into GPU KV/GDP/DSA/drafter buffers via `DiskKvDmaStagingRing`
    // in a single pass (and optionally populates `prefix_pool_` via an overlapping H2H span if it fits).
    // Keeps 0 B pinned staging RAM on cache miss / unused `--kv-cache-dir`!
    const PrefixSnapshot* try_load_prefix_snapshot_from_disk_locked(
        const std::vector<int32_t>& prompt_ids,
        int min_len_exclusive,
        std::unique_ptr<PrefixSnapshot>& transient_out,
        bool& out_restored_to_gpu,
        bool restore_logits_on_exact = true,
        uint64_t steering_salt = 0ULL
    ) {
        transient_out.reset();
        out_restored_to_gpu = false;
        if (!disk_kv_cache_ || prompt_ids.empty()) return nullptr;
        const int prompt_n = static_cast<int>(prompt_ids.size());
        if (min_len_exclusive >= prompt_n) return nullptr;
        const std::string fp = disk_kv_fp_for_salt(steering_salt);

        auto insert_or_return = [&](PrefixSnapshot&& snap, const std::string& pfx_hash) -> const PrefixSnapshot* {
            snap.steering_salt = steering_salt;
            const size_t max_snap_ram = effective_prefix_snap_max_bytes();
            if (max_snap_ram > 0 && snap.buf.raw() != nullptr && snap.host_bytes <= max_snap_ram) {
                const size_t target_ram = (max_snap_ram > snap.host_bytes) ? (max_snap_ram - snap.host_bytes) : 0ULL;
                (void)prefix_pool_.evict_to_budget(target_ram, /*max_vram_bytes=*/0);
                std::vector<int32_t> tok_copy = snap.tokens;
                const size_t ram_b = snap.host_bytes;
                const auto nid = prefix_pool_.insert(
                    tok_copy, std::optional<PrefixSnapshot>(std::move(snap)),
                    ram_b, /*vram_bytes=*/0, /*kv_page_id=*/-1, pfx_hash, steering_salt);
                if (nid != RadixPrefixPool<PrefixSnapshot>::kInvalidNode) {
                    return prefix_pool_.get_payload(nid);
                }
            }
            transient_out = std::make_unique<PrefixSnapshot>(std::move(snap));
            return transient_out.get();
        };

        auto validate_nckv_header = [&](
            const uint8_t* hdr_buf,
            size_t hdr_len,
            int expected_plen,
            const PrefixSnapshot& layout_snap,
            size_t expected_data_bytes,
            int32_t& out_greedy_tok,
            bool& out_has_greedy_tok
        ) -> bool {
            if (hdr_len < kDiskSnapHdrBytes) return false;
            size_t pos = 0;
            auto read_u32 = [&]() -> uint32_t {
                const uint32_t v = optc::detail::get_u32_le(hdr_buf + pos);
                pos += 4;
                return v;
            };
            auto read_i32 = [&]() -> int32_t { return static_cast<int32_t>(read_u32()); };
            auto read_u64 = [&]() -> uint64_t {
                const uint64_t v = optc::detail::get_u64_le(hdr_buf + pos);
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

            const bool f_fp8_dsa        = (f_flags & 1u) != 0u;
            const bool f_has_drafter    = (f_flags & 2u) != 0u;
            const bool f_has_greedy_tok = (f_flags & 4u) != 0u;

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
            } else if (f_df_nl != 0) {
                return false;
            }
            if (f_plen != expected_plen || f_plen <= 0 || f_plen >= max_ctx_) return false;
            if (f_has_greedy_tok && (f_greedy_tok < 0 || f_greedy_tok >= V_)) return false;
            if (f_data_bytes != static_cast<uint64_t>(expected_data_bytes)) return false;

            const size_t expected_hdr = kDiskSnapHdrBytes +
                static_cast<size_t>(f_df_nl) * 2ULL * sizeof(int32_t) +
                static_cast<size_t>(f_plen) * sizeof(int32_t);
            if (hdr_len != expected_hdr) return false;

            for (int32_t l = 0; l < f_df_nl; ++l) {
                const int32_t saved_slots = read_i32();
                const int32_t ring_cap    = read_i32();
                if (saved_slots != layout_snap.dflash_saved_slots[static_cast<size_t>(l)] ||
                    ring_cap != dflash_layers_[static_cast<size_t>(l)].ring_cap) {
                    return false;
                }
            }
            for (int32_t i = 0; i < f_plen; ++i) {
                const int32_t tid = read_i32();
                if (tid != prompt_ids[static_cast<size_t>(i)]) return false;
            }
            out_greedy_tok     = f_greedy_tok;
            out_has_greedy_tok = f_has_greedy_tok;
            return true;
        };

        auto try_stream_restore_entry = [&](const std::string& pfx_hash, int expected_plen) -> const PrefixSnapshot* {
            if (expected_plen <= 0 || expected_plen >= max_ctx_) return nullptr;
            DiskKvEntryMeta meta{};
            if (!disk_kv_cache_->read_entry_meta(
                    disk_kv_cache_->entry_path(disk_model_fp_, pfx_hash), meta)) {
                return nullptr;
            }
            if (meta.kv_mode != disk_kv_mode_ ||
                meta.token_count != static_cast<uint64_t>(expected_plen)) {
                return nullptr;
            }

            PrefixSnapshot snap{};
            const size_t expected_data_bytes = compute_snapshot_layout(expected_plen, &snap);
            if (expected_data_bytes == 0) return nullptr;
            const int32_t df_nl = drafter_enabled_ ? static_cast<int32_t>(dflash_cfg_.n_layers) : 0;
            const size_t data_off = kDiskSnapHdrBytes +
                static_cast<size_t>(df_nl) * 2ULL * sizeof(int32_t) +
                static_cast<size_t>(expected_plen) * sizeof(int32_t);
            if (meta.payload_bytes != static_cast<uint64_t>(data_off + expected_data_bytes)) {
                return nullptr;
            }

            if (cold_kv_enabled_) {
                // Cold-KV uses host-RAM UVA micro-pages rather than paged QSA VRAM; fall back to buffered get.
                std::vector<uint8_t> payload;
                uint64_t tok_count = 0;
                uint32_t flags = 0;
                if (disk_kv_cache_->get(fp, pfx_hash, disk_kv_mode_, payload, &tok_count, &flags) != DiskKvStatus::kOk) {
                    return nullptr;
                }
                PrefixSnapshot buf_snap{};
                if (!deserialize_prefix_snapshot_locked(payload, buf_snap) ||
                    buf_snap.prefix_len != expected_plen ||
                    !std::equal(buf_snap.tokens.begin(), buf_snap.tokens.end(), prompt_ids.begin())) {
                    return nullptr;
                }
                ++disk_kv_hits_;
                return insert_or_return(std::move(buf_snap), pfx_hash);
            }

            // Prepare direct GPU H2D + H2H header (+ optional RadixPrefixPool RAM mirror) spans
            ensure_qsa_kv_committed_locked(expected_plen);
            inplace_prefix_.valid = false;
            inplace_prefix_.tokens.clear();

            std::vector<uint8_t> hdr_and_toks(data_off, 0);
            std::vector<DiskKvDeviceSpan> spans;
            spans.reserve(32ULL + static_cast<size_t>(n_gdp_layers_) * 2ULL +
                          static_cast<size_t>(n_qsa_layers_) * 6ULL +
                          static_cast<size_t>(df_nl) * 16ULL);
            spans.push_back(DiskKvDeviceSpan{hdr_and_toks.data(), 0ULL, data_off, cudaMemcpyHostToHost});

            // Optional overlapping RAM cache mirror in the exact same NVMe read pass
            // Evict prefix_pool_ BEFORE allocating snap.buf to stay strictly within max_snap_ram!
            const size_t max_snap_ram = effective_prefix_snap_max_bytes();
            if (max_snap_ram > 0 && expected_data_bytes <= max_snap_ram) {
                const size_t target_ram = (max_snap_ram > expected_data_bytes) ? (max_snap_ram - expected_data_bytes) : 0ULL;
                (void)prefix_pool_.evict_to_budget(target_ram, /*max_vram_bytes=*/0);
                if (snap.buf.alloc(expected_data_bytes)) {
                    spans.push_back(DiskKvDeviceSpan{
                        snap.buf.raw(), data_off, expected_data_bytes, cudaMemcpyHostToHost});
                }
            }

            const size_t s_bytes = static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(float);
            const size_t c_bytes = static_cast<size_t>(3) * gdp_d_tot_ * sizeof(__nv_bfloat16);
            for (int g = 0; g < n_gdp_layers_; ++g) {
                spans.push_back(DiskKvDeviceSpan{
                    gdp_state_[g].S_live, data_off + snap.off_gdp_S[g], s_bytes, cudaMemcpyHostToDevice});
                spans.push_back(DiskKvDeviceSpan{
                    gdp_state_[g].conv_live, data_off + snap.off_gdp_conv[g], c_bytes, cudaMemcpyHostToDevice});
            }
            if (restore_logits_on_exact && expected_plen == prompt_n) {
                spans.push_back(DiskKvDeviceSpan{
                    d_logits_, data_off + snap.off_last_logits,
                    static_cast<size_t>(V_) * sizeof(float), cudaMemcpyHostToDevice});
            }
            for (int q = 0; q < n_qsa_layers_; ++q) {
                const QsaKvLayerState& kv = qsa_kv_[q];
                const size_t nb_k = snap.qsa_k_bytes_per_layer;
                const size_t nb_v = snap.qsa_v_bytes_per_layer;
                if (kv_mode_ == KvMode::FP16) {
                    spans.push_back(DiskKvDeviceSpan{kv.K_pages_f16, data_off + snap.off_qsa_k_data[q], nb_k, cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.V_pages_f16, data_off + snap.off_qsa_v_data[q], nb_v, cudaMemcpyHostToDevice});
                } else if (kv_mode_ == KvMode::K8V8) {
                    spans.push_back(DiskKvDeviceSpan{kv.K_pages_i8, data_off + snap.off_qsa_k_data[q], nb_k, cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.V_pages_i8, data_off + snap.off_qsa_v_data[q], nb_v, cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.K_scales, data_off + snap.off_qsa_k_sc[q], static_cast<size_t>(expected_plen) * sizeof(float), cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.V_scales, data_off + snap.off_qsa_v_sc[q], static_cast<size_t>(expected_plen) * sizeof(float), cudaMemcpyHostToDevice});
                } else {
                    spans.push_back(DiskKvDeviceSpan{kv.K_pages_u4, data_off + snap.off_qsa_k_data[q], nb_k, cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.V_pages_u4, data_off + snap.off_qsa_v_data[q], nb_v, cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.K_scales, data_off + snap.off_qsa_k_sc[q], static_cast<size_t>(expected_plen) * sizeof(float), cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.V_scales, data_off + snap.off_qsa_v_sc[q], static_cast<size_t>(expected_plen) * sizeof(float), cudaMemcpyHostToDevice});
                }
                if (use_fp8_dsa_) {
                    spans.push_back(DiskKvDeviceSpan{kv.K_idx_pages_fp8, data_off + snap.off_qsa_k_idx[q], snap.qsa_idx_bytes_per_layer, cudaMemcpyHostToDevice});
                    spans.push_back(DiskKvDeviceSpan{kv.K_idx_scales_ue8m0, data_off + snap.off_qsa_k_idx_sc[q], static_cast<size_t>(expected_plen) * sizeof(uint8_t), cudaMemcpyHostToDevice});
                } else {
                    spans.push_back(DiskKvDeviceSpan{kv.K_idx_pages, data_off + snap.off_qsa_k_idx[q], snap.qsa_idx_bytes_per_layer, cudaMemcpyHostToDevice});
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
                        spans.push_back(DiskKvDeviceSpan{dflash_k_rings_[l], data_off + snap.off_dflash_k[l], rbytes, cudaMemcpyHostToDevice});
                        spans.push_back(DiskKvDeviceSpan{dflash_v_rings_[l], data_off + snap.off_dflash_v[l], rbytes, cudaMemcpyHostToDevice});
                    } else {
                        const size_t row_bytes = static_cast<size_t>(saved) * dflash_cfg_.D * sizeof(__nv_bfloat16);
                        const size_t dst_pitch = static_cast<size_t>(DL.ring_cap) * dflash_cfg_.D;
                        for (int h = 0; h < dflash_cfg_.Hkv; ++h) {
                            spans.push_back(DiskKvDeviceSpan{
                                dflash_k_rings_[l] + static_cast<size_t>(h) * dst_pitch,
                                data_off + snap.off_dflash_k[l] + static_cast<size_t>(h) * row_bytes,
                                row_bytes, cudaMemcpyHostToDevice});
                            spans.push_back(DiskKvDeviceSpan{
                                dflash_v_rings_[l] + static_cast<size_t>(h) * dst_pitch,
                                data_off + snap.off_dflash_v[l] + static_cast<size_t>(h) * row_bytes,
                                row_bytes, cudaMemcpyHostToDevice});
                        }
                    }
                }
            }

            DiskKvDmaRestoreOptions dma_opts{};
            dma_opts.sync_stream = true;
            const DiskKvStatus rst = disk_kv_dma_ring_.restore_spans_async(
                *disk_kv_cache_, fp, pfx_hash, disk_kv_mode_,
                spans, st_main_, /*out_meta=*/nullptr, dma_opts);

            int32_t greedy_tok = 0;
            bool has_greedy_tok = false;
            if (rst != DiskKvStatus::kOk ||
                !validate_nckv_header(hdr_and_toks.data(), hdr_and_toks.size(),
                                      expected_plen, snap, expected_data_bytes,
                                      greedy_tok, has_greedy_tok)) {
                reset_live_state_locked();
                return nullptr;
            }

            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
            reset_track_d3b_step_state_locked();
            cur_pos_ = expected_plen;

            snap.tokens.assign(prompt_ids.begin(), prompt_ids.begin() + expected_plen);
            snap.prefix_len          = expected_plen;
            snap.greedy_next_tok     = greedy_tok;
            snap.has_greedy_next_tok = has_greedy_tok;
            snap.has_drafter         = drafter_enabled_;
            snap.fp8_dsa             = use_fp8_dsa_;
            snap.kv_mode             = kv_mode_;
            snap.host_bytes          = snap.buf.bytes;
            snap.used_bytes          = expected_data_bytes;
            snap.disk_persisted      = true;

            ++disk_kv_hits_;
            out_restored_to_gpu = true;
            return insert_or_return(std::move(snap), pfx_hash);
        };

        // 1) Fast O(1) exact prompt match lookup on NVMe (0 B staging RAM allocated on miss!)
        const std::string exact_hash = DiskKvCache::hash_tokens_hex(prompt_ids);
        if (const PrefixSnapshot* exact_hit = try_stream_restore_entry(exact_hash, prompt_n)) {
            return exact_hit;
        }

        // 2) Longest-Common-Prefix (LCP) metadata scan for multi-turn / shared-system-prompt misses
        auto entries = disk_kv_cache_->list_entries(fp);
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
            if (const PrefixSnapshot* lcp_hit = try_stream_restore_entry(c.prefix_hash_hex, static_cast<int>(last_len))) {
                return lcp_hit;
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

    // Row-Major Layer-Grouped Prefill (`layer_prefill`) width calculator for Nano Cold-KV (`K8V8` & `K4V4`):
    //   Pools all `n_qsa_layers_` Hot-LRU slabs (`8 * 16384 = 131,072` 8-tok blks = 1,048,576 tok = FULL 1M!).
    //   Triggers ONLY when `cold_kv_enabled_ && cold_kv_ && cur_pos_ == 0 && n_qsa_layers_ >= 2`
    //   and `hot_cap < prompt_blks <= total_hot_blks` (guaranteeing `linear_fits_pool == true`, 0 PCIe readbacks!).
    int compute_layer_prefill_width(int seq_len) const noexcept {
        if (!cold_kv_enabled_ || !cold_kv_ || cold_kv_tier3_active() || cur_pos_ != 0 || n_qsa_layers_ < 2 || seq_len <= 0) {
            return n_qsa_layers_;
        }
        if (static_cast<int>(qsa_layer_indices_.size()) != n_qsa_layers_) {
            return n_qsa_layers_;
        }
        const int hot_cap = nemo_launch::cold_kv_v2_hot_cap(cold_kv_.get());
        if (hot_cap <= 0) return n_qsa_layers_;
        const int prompt_blks    = (seq_len + 7) / 8;
        const int total_hot_blks = n_qsa_layers_ * hot_cap;
        if (prompt_blks <= hot_cap || prompt_blks > total_hot_blks) {
            return n_qsa_layers_;
        }
        int w = total_hot_blks / std::max(1, prompt_blks);
        if (w < 1) w = 1;
        if (w > n_qsa_layers_) w = n_qsa_layers_;
        return w;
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

    bool layer_prefill_res_fits_ram(size_t bytes) const noexcept {
        const char* env_gb = std::getenv("OPTC_LAYER_PREFILL_MAX_HOST_GB");
        if (env_gb && env_gb[0]) {
            const int max_gb = std::atoi(env_gb);
            if (max_gb > 0 && bytes > static_cast<size_t>(max_gb) * (1ULL << 30)) return false;
            return true;
        }
        const size_t avail = query_avail_host_ram_bytes();
        if (avail > 0 && bytes > (avail / 10ULL) * 7ULL) return false;
        return true;
    }

    bool should_use_layer_prefill(int seq_len, bool* out_use_bf16 = nullptr) const noexcept {
        if (out_use_bf16) *out_use_bf16 = false;
        if (optc_nemo_layer_prefill_mode() == 0) return false;
        if (n_qsa_layers_ < 2) return false;
        const int w = compute_layer_prefill_width(seq_len);
        if (w >= n_qsa_layers_) return false;
        const size_t res_elems = static_cast<size_t>(seq_len) * static_cast<size_t>(hc_count_) *
                                 static_cast<size_t>(H_);
        const size_t f32_bytes  = res_elems * sizeof(float);
        const size_t bf16_bytes = res_elems * sizeof(__nv_bfloat16);
        const int bf16_mode     = optc_nemo_layer_prefill_res_bf16_mode();
        const bool can_bf16     = (d_exl3_ws_ != nullptr) &&
                                  (exl3_ws_bytes_ >= static_cast<size_t>(prefill_chunk_) *
                                                     static_cast<size_t>(hc_count_) * static_cast<size_t>(H_) *
                                                     sizeof(__nv_bfloat16));
        if (bf16_mode == 1 && can_bf16) {
            if (!layer_prefill_res_fits_ram(bf16_bytes)) return false;
            if (out_use_bf16) *out_use_bf16 = true;
            return true;
        }
        if (layer_prefill_res_fits_ram(f32_bytes)) {
            return true;
        }
        return false;
    }

    // Row-Major Layer-Grouped Prefill (`layer_prefill`) for Mistral 5 Nano Cold-KV (`K8V8` & `K4V4`):
    //   Executes prefill in `ceil(n_qsa / width)` row-major passes using dynamic QSA group boundaries
    //   (`qsa_layer_indices_`), giving 100% of the contiguous GPU Hot-LRU pool to the active `width` QSA layers,
    //   flushing completed 8-tok blocks asynchronously to Host-RAM UVA on `st_io_`, and saving group-exit
    //   WideResidual streams `[total, hc_count_ * H_]` (FP32 exact default, or opt-in BF16) in pinned host RAM -> `0` PCIe readbacks!
    int32_t prefill_tokens_layer_grouped_locked(
        const int32_t* ids_ptr,
        int total,
        bool greedy,
        bool use_res_bf16 = false
    ) {
        const int hot_cap        = nemo_launch::cold_kv_v2_hot_cap(cold_kv_.get());
        const int prompt_blks    = (total + 7) / 8;
        const int total_hot_blks = n_qsa_layers_ * hot_cap;
        const int width          = compute_layer_prefill_width(total);
        const int n_passes       = (n_qsa_layers_ + width - 1) / width;
        const int group_blks     = total_hot_blks / width;

        std::fprintf(stderr,
            "[nemochonk] Row-Major layer_prefill ACTIVE (L=%d, blks=%d, width=%d/%d, passes=%d, group_blks=%d, res=%s, readbacks=0)\n",
            total, prompt_blks, width, n_qsa_layers_, n_passes, group_blks,
            use_res_bf16 ? "BF16" : "FP32");

        // Allocate 1 pinned host WideResidual buffer `[total, hc_count_ * H_]` (FP32 exact or BF16)
        const size_t stream_row_elems = static_cast<size_t>(hc_count_) * static_cast<size_t>(H_);
        const size_t res_elem_bytes   = use_res_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
        const size_t res_bytes        = static_cast<size_t>(total) * stream_row_elems * res_elem_bytes;
        void* h_res = nullptr;
        bool h_res_pinned = false;
        if (n_passes > 1) {
            if (cudaHostAlloc(&h_res, res_bytes, cudaHostAllocDefault) == cudaSuccess) {
                h_res_pinned = true;
            } else {
                (void)cudaGetLastError();
                h_res = nemo_alloc_aligned(res_bytes);
            }
        }
        struct HostResGuard {
            void* ptr;
            bool pinned;
            ~HostResGuard() noexcept {
                if (!ptr) return;
                if (pinned) (void)cudaFreeHost(ptr);
                else nemo_free_aligned(ptr);
            }
        } res_guard{h_res, h_res_pinned};

        // Optional DFlash-2 tail tap staging `[dflash_keep, n_taps, H_]` BF16 so multi-pass prefill
        // populates all DFlash-2 KV rings bit-exact with single-pass prefill!
        const int n_taps = drafter_enabled_ ? static_cast<int>(dflash_cfg_.target_layer_ids.size()) : 0;
        int dflash_keep = 0;
        int tap_start_pos = total;
        __nv_bfloat16* h_taps = nullptr;
        bool h_taps_pinned = false;
        if (drafter_enabled_ && n_taps > 0 && n_passes > 1) {
            int max_rcap = 0;
            for (const auto& dl : dflash_layers_) {
                max_rcap = std::max(max_rcap, dl.ring_cap);
            }
            dflash_keep   = std::min(total, max_rcap);
            tap_start_pos = total - dflash_keep;
            if (dflash_keep > 0) {
                const size_t tap_bytes = static_cast<size_t>(dflash_keep) * static_cast<size_t>(n_taps) *
                                         static_cast<size_t>(H_) * sizeof(__nv_bfloat16);
                if (cudaHostAlloc(&h_taps, tap_bytes, cudaHostAllocDefault) == cudaSuccess) {
                    h_taps_pinned = true;
                } else {
                    (void)cudaGetLastError();
                    h_taps = static_cast<__nv_bfloat16*>(nemo_alloc_aligned(tap_bytes));
                }
            }
        }
        struct HostTapGuard {
            __nv_bfloat16* ptr;
            bool pinned;
            ~HostTapGuard() noexcept {
                if (!ptr) return;
                if (pinned) (void)cudaFreeHost(ptr);
                else nemo_free_aligned(ptr);
            }
        } tap_guard{h_taps, h_taps_pinned};

        // RAII guard restoring default per-layer Hot-LRU slices on exit/throw!
        struct ColdPoolRestoreGuard {
            nemo_launch::ColdKvV2Handle* handle;
            ~ColdPoolRestoreGuard() noexcept {
                if (handle) nemo_launch::cold_kv_v2_restore_default_slices(handle);
            }
        } pool_restore{cold_kv_.get()};

        cudaEvent_t ev_pass_flush = nullptr;
        OPTC_CK(cudaEventCreateWithFlags(&ev_pass_flush, cudaEventDisableTiming));
        struct EventGuard {
            cudaEvent_t ev;
            ~EventGuard() noexcept { if (ev) (void)cudaEventDestroy(ev); }
        } ev_guard{ev_pass_flush};

        std::vector<int32_t> pos_buf(static_cast<size_t>(prefill_chunk_));
        int32_t last_tok = 0;

        // Declared AFTER all resource guards/buffers so reverse-destruction order syncs BOTH streams first!
        cudaStream_t st_io = nemo_launch::cold_kv_v2_io_stream(cold_kv_.get());
        struct StreamSyncGuard {
            cudaStream_t main_st = nullptr;
            cudaStream_t io_st   = nullptr;
            ~StreamSyncGuard() noexcept {
                if (main_st) (void)cudaStreamSynchronize(main_st);
                if (io_st && io_st != main_st) (void)cudaStreamSynchronize(io_st);
            }
        } stream_sync_guard{st_main_, st_io};

        for (int p = 0; p < n_passes; ++p) {
            const int q_beg = p * width;
            const int q_end = std::min(n_qsa_layers_, q_beg + width);
            const int l_beg = (p == 0) ? 0 : (qsa_layer_indices_[static_cast<size_t>(q_beg - 1)] + 1);
            const int l_end = (p == n_passes - 1) ? n_layers_ : (qsa_layer_indices_[static_cast<size_t>(q_end - 1)] + 1);
            const bool is_first_pass = (p == 0);
            const bool is_last_pass  = (p == n_passes - 1);

            // Bind 100% of contiguous GPU Hot-LRU pool to active `[q_beg .. q_end - 1]` QSA layers!
            for (int qi = q_beg; qi < q_end; ++qi) {
                nemo_launch::cold_kv_v2_bind_pool_slice(cold_kv_.get(), qi, qi - q_beg, group_blks);
            }

            std::vector<int> pass_tap_slots;
            if (h_taps != nullptr) {
                for (int l = l_beg; l < l_end; ++l) {
                    if (layers_[static_cast<size_t>(l)].tap_slot >= 0) {
                        pass_tap_slots.push_back(layers_[static_cast<size_t>(l)].tap_slot);
                    }
                }
            }

            int flushed_blks = 0;
            for (int off = 0; off < total; off += prefill_chunk_) {
                const int len = std::min(prefill_chunk_, total - off);
                const bool is_last_chunk = (off + len >= total);
                for (int i = 0; i < len; ++i) pos_buf[static_cast<size_t>(i)] = off + i;

                OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(),
                                        static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

                if (is_first_pass) {
                    OPTC_CK(cudaMemcpyAsync(d_tok_in_, ids_ptr + off,
                                            static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                } else if (use_res_bf16) {
                    const size_t chunk_elems = static_cast<size_t>(len) * stream_row_elems;
                    auto* d_stage_bf16 = reinterpret_cast<__nv_bfloat16*>(d_exl3_ws_);
                    const auto* h_src  = reinterpret_cast<const __nv_bfloat16*>(h_res) + static_cast<size_t>(off) * stream_row_elems;
                    OPTC_CK(cudaMemcpyAsync(d_stage_bf16, h_src, chunk_elems * sizeof(__nv_bfloat16),
                                            cudaMemcpyHostToDevice, st_main_));
                    nemo_launch::launch_n7_cast_bf16_to_f32(d_stage_bf16, d_streams_, chunk_elems, st_main_);
                } else {
                    OPTC_CK(cudaMemcpyAsync(
                        d_streams_, reinterpret_cast<const float*>(h_res) + static_cast<size_t>(off) * stream_row_elems,
                        static_cast<size_t>(len) * stream_row_elems * sizeof(float),
                        cudaMemcpyHostToDevice, st_main_));
                }

                const bool chunk_compute_logits = is_last_pass && is_last_chunk;
                forward_target(
                    len, /*is_spec_verify=*/false, /*compute_all_logits=*/false,
                    /*capture_taps=*/(h_taps != nullptr && !pass_tap_slots.empty() && (off + len > tap_start_pos)),
                    st_main_, /*prefill_kv_len=*/off + len,
                    /*compute_logits=*/chunk_compute_logits, /*is_tree_verify=*/false,
                    /*dsa_cond_handles=*/nullptr, /*pending_dsa_ifs=*/nullptr, /*is_sam_verify=*/false,
                    /*layer_beg=*/l_beg, /*layer_end=*/l_end,
                    /*cold_linear_pool_blks=*/group_blks, /*skip_embed=*/!is_first_pass);

                if (!is_last_pass) {
                    if (use_res_bf16) {
                        const size_t chunk_elems = static_cast<size_t>(len) * stream_row_elems;
                        auto* d_stage_bf16 = reinterpret_cast<__nv_bfloat16*>(d_exl3_ws_);
                        auto* h_dst        = reinterpret_cast<__nv_bfloat16*>(h_res) + static_cast<size_t>(off) * stream_row_elems;
                        nemo_launch::launch_n7_cast_f32_to_bf16(d_streams_, d_stage_bf16, chunk_elems, st_main_);
                        OPTC_CK(cudaMemcpyAsync(h_dst, d_stage_bf16, chunk_elems * sizeof(__nv_bfloat16),
                                                cudaMemcpyDeviceToHost, st_main_));
                    } else {
                        OPTC_CK(cudaMemcpyAsync(
                            reinterpret_cast<float*>(h_res) + static_cast<size_t>(off) * stream_row_elems, d_streams_,
                            static_cast<size_t>(len) * stream_row_elems * sizeof(float),
                            cudaMemcpyDeviceToHost, st_main_));
                    }
                }

                if (h_taps != nullptr && !pass_tap_slots.empty() && (off + len > tap_start_pos)) {
                    const int c_beg = std::max(0, tap_start_pos - off);
                    const int c_cnt = len - c_beg;
                    const size_t pitch_b = static_cast<size_t>(n_taps) * static_cast<size_t>(H_) * sizeof(__nv_bfloat16);
                    const size_t width_b = static_cast<size_t>(H_) * sizeof(__nv_bfloat16);
                    for (int slot : pass_tap_slots) {
                        const __nv_bfloat16* src = d_tap_buf_ + (static_cast<size_t>(c_beg) * n_taps + slot) * H_;
                        __nv_bfloat16*       dst = h_taps + (static_cast<size_t>(off + c_beg - tap_start_pos) * n_taps + slot) * H_;
                        OPTC_CK(cudaMemcpy2DAsync(
                            dst, pitch_b, src, pitch_b, width_b, static_cast<size_t>(c_cnt),
                            cudaMemcpyDeviceToHost, st_main_));
                    }
                }

                // Flush completed linear 8-tok micro-pages asynchronously to Host-RAM UVA on `st_io`!
                const int ready_blks = is_last_chunk ? prompt_blks : ((off + len) >> 3);
                if (ready_blks > flushed_blks) {
                    cudaStream_t flush_st = (st_io != nullptr) ? st_io : st_main_;
                    if (flush_st != st_main_) {
                        OPTC_CK(cudaEventRecord(ev_pass_flush, st_main_));
                        OPTC_CK(cudaStreamWaitEvent(flush_st, ev_pass_flush, 0));
                    }
                    for (int qi = q_beg; qi < q_end; ++qi) {
                        nemo_launch::launch_cold_kv_v2_flush_linear_to_uva(
                            cold_kv_.get(), qi, flushed_blks, ready_blks, flush_st);
                    }
                    flushed_blks = ready_blks;
                }

                if (chunk_compute_logits) {
                    nemo_launch::launch_sample_logits(
                        d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_ + (len - 1),
                        d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                        /*T=*/1, V_, greedy, st_main_);
                    OPTC_CK(cudaMemcpyAsync(&last_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
                } else if (total > 65536 && (((off + len) & 16383) < prefill_chunk_)) {
                    OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                    wddm_safe_wait_event(ev_done_);
                }
            }

            // Sync `st_io` + `st_main_` before recycling GPU pool for Pass `p + 1`!
            if (st_io != nullptr) {
                OPTC_CK(cudaStreamSynchronize(st_io));
            }
            OPTC_CK(cudaStreamSynchronize(st_main_));
            // Reset Hot-LRU directory for `[q_beg .. q_end - 1]` (all blocks cleanly committed in Host-RAM UVA, 0 dirty!)
            for (int qi = q_beg; qi < q_end; ++qi) {
                nemo_launch::reset_cold_kv_v2_layer(cold_kv_.get(), qi, st_main_, /*reset_step_idx=*/(qi == 0));
            }
        }

        // Ingest retained tail window into DFlash-2 KV rings (exact match with single-pass prefill!)
        if (h_taps != nullptr && dflash_keep > 0) {
            const size_t tap_row_elems = static_cast<size_t>(n_taps) * static_cast<size_t>(H_);
            for (int off = tap_start_pos; off < total; off += prefill_chunk_) {
                const int len = std::min(prefill_chunk_, total - off);
                for (int i = 0; i < len; ++i) pos_buf[static_cast<size_t>(i)] = off + i;
                OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(),
                                        static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(
                    d_tap_buf_, h_taps + static_cast<size_t>(off - tap_start_pos) * tap_row_elems,
                    static_cast<size_t>(len) * tap_row_elems * sizeof(__nv_bfloat16),
                    cudaMemcpyHostToDevice, st_main_));
                dflash2_ingest_ctx_kv(len, d_pos_ids_, st_main_, /*chunk_end_pos=*/off + len, /*final_prefill_pos=*/total);
            }
        }

        if (d_stride_step_ != nullptr) {
            OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
        }
        if (d_idx_q_prev_valid_ != nullptr && n_qsa_layers_ > 0) {
            OPTC_CK(cudaMemsetAsync(d_idx_q_prev_valid_, 0, static_cast<size_t>(n_qsa_layers_) * sizeof(uint8_t), st_main_));
        }
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cur_pos_ = total;
        last_layer_prefill_passes_    = n_passes;
        last_layer_prefill_width_     = width;
        last_layer_prefill_readbacks_ = 0ULL;
        return last_tok;
    }

    // Ingest tokens[0..n-1] starting at `cur_pos_`, returning the sampled next token from the final position.
    int32_t prefill_sequence_locked(
        const int32_t* ids_ptr,
        int total,
        const nemo_launch::SampleParamsDevice& sp,
        bool greedy,
        int32_t use_pen
    ) {
        sync_hydra_h0_to_main_locked();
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

        // Row-Major `layer_prefill` auto-route for Cold-KV (`hot_cap < prompt_blks <= n_qsa * hot_cap`, 0 PCIe readbacks!)
        fence_restore_target_on_main_locked();
        bool lp_use_bf16 = false;
        if (should_use_layer_prefill(total, &lp_use_bf16)) {
            fence_restore_all_on_main_locked();
            hydra_.invalidate_h0();
            return prefill_tokens_layer_grouped_locked(ids_ptr, total, greedy, lp_use_bf16);
        }
        last_layer_prefill_passes_    = 1;
        last_layer_prefill_width_     = n_qsa_layers_;
        last_layer_prefill_readbacks_ = 0ULL;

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
                            fence_restore_all_on_main_locked();
                            dflash2_ingest_ctx_kv(total, d_pos_ids_, st_main_);
                        }
                        if (hydra_enabled_) {
                            OPTC_CK(hydra_launch::extract_wide_res_row_bf16(
                                d_streams_, d_readout_logit_, total - 1, T_max_, hydra_.d_h0_bf16(), H_, st_main_));
                            hydra_.set_h0_valid(true);
                        }
                        OPTC_CK(cudaMemcpyAsync(
                            d_logits_,
                            d_logits_ + static_cast<size_t>(total - 1) * V_,
                            static_cast<size_t>(V_) * sizeof(float),
                            cudaMemcpyDeviceToDevice, st_main_));
                        cur_pos_ += total;
                        if (d_stride_step_ != nullptr) {
                            OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
                        }
                        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                        wddm_safe_wait_event(ev_done_);
                        return h_mapped_io_->out_tok[total - 1];
                    }
                }
            }
        }

        std::vector<int32_t> pos_buf(static_cast<size_t>(prefill_chunk_));
        int32_t last_tok = 0;

        const int final_prefill_pos = cur_pos_ + total;
        int max_dflash_rcap = 0;
        if (drafter_enabled_) {
            for (const auto& dl : dflash_layers_) max_dflash_rcap = std::max(max_dflash_rcap, dl.ring_cap);
        }
        const bool prune_dflash = drafter_enabled_ && optc_nemo_n7_dflash_prune_prefill() && (max_dflash_rcap > 0);

        for (int off = 0; off < total; off += prefill_chunk_) {
            const int len = std::min(prefill_chunk_, total - off);
            const bool is_last_chunk = (off + len >= total);
            const int chunk_end_pos = cur_pos_ + len;
            for (int i = 0; i < len; ++i) pos_buf[static_cast<size_t>(i)] = cur_pos_ + i;

            OPTC_CK(cudaMemcpyAsync(d_tok_in_, ids_ptr + off,
                                    static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(),
                                    static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

            // Wave N7-5a: Skip dead tap capture & DFlash-2 ingestion for chunks 100% overwritten before prefill end!
            const bool need_dflash_chunk = drafter_enabled_ &&
                                           (!prune_dflash || (final_prefill_pos - chunk_end_pos < max_dflash_rcap));

            // Lever #8c: skip wasted intermediate `lm_head` GEMM on non-final prefill chunks!
            forward_target(len, /*is_spec_verify=*/false, /*compute_all_logits=*/false,
                           /*capture_taps=*/need_dflash_chunk, st_main_, /*prefill_kv_len=*/chunk_end_pos,
                           /*compute_logits=*/is_last_chunk);
            if (need_dflash_chunk) {
                fence_restore_all_on_main_locked();
                dflash2_ingest_ctx_kv(len, d_pos_ids_, st_main_, chunk_end_pos, final_prefill_pos);
            }
            cur_pos_ += len;

            if (is_last_chunk) {
                if (hydra_enabled_) {
                    OPTC_CK(hydra_launch::extract_wide_res_row_bf16(
                        d_streams_, d_readout_logit_, len - 1, T_max_, hydra_.d_h0_bf16(), H_, st_main_));
                    hydra_.set_h0_valid(true);
                }
                nemo_launch::launch_sample_logits(
                    d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_ + (len - 1),
                    d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                    /*T=*/1, V_, greedy, st_main_);
                OPTC_CK(cudaMemcpyAsync(&last_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
                if (d_stride_step_ != nullptr) {
                    OPTC_CK(cudaMemsetAsync(d_stride_step_, 0, sizeof(int32_t), st_main_));
                }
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
        sync_hydra_h0_to_main_locked();
        ensure_qsa_kv_committed_locked(cur_pos_ + 1);
        const int32_t pos = cur_pos_;
        if (optc_nemo_n5_outgraph()) {
            // PR #64 Lever N-5: Single by-value kernel replaces 4 pageable H2D cudaMemcpyAsync WDDM bubbles!
            nemo_launch::launch_set_t1_inputs(
                d_tok_in_, d_pos_ids_, d_sp_, d_use_pen_, in_tok, pos, sp, use_pen, st_main_);
        } else {
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, &in_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_sp_, &sp, sizeof(sp), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_use_pen_, &use_pen, sizeof(use_pen), cudaMemcpyHostToDevice, st_main_));
        }
        if (use_pen != 0) {
            nemo_launch::launch_record_tokens(d_tok_in_, d_token_counts_, 1, V_, st_main_);
        }

        if (cold_kv_tier3_active()) {
            hydra_.invalidate_h0();
            // Tier-3 NVMe spill requires host IOCP staging (cannot run inside CUDA Graph capture).
            forward_target(1, /*is_spec_verify=*/false, /*compute_all_logits=*/false,
                           /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                           /*compute_logits=*/true);
            if (drafter_enabled_) {
                dflash2_ingest_ctx_kv(1, d_pos_ids_, st_main_);
            }
            nemo_launch::launch_sample_logits(
                d_logits_, d_token_counts_, d_sp_, d_use_pen_, d_pos_ids_,
                d_samp_blk_val_, d_samp_blk_idx_, d_out_tok_, nullptr,
                /*T=*/1, V_, greedy, st_main_);
            int32_t tok = 0;
            OPTC_CK(cudaMemcpyAsync(&tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
            OPTC_CK(cudaStreamSynchronize(st_main_));
            cur_pos_ += 1;
            return tok;
        }

        ensure_decode_graph(greedy);
        volatile int32_t* out_slot = &h_mapped_io_->out_tok[0];
        *out_slot = -1;
        OPTC_CK(cudaGraphLaunch(greedy ? g_dec_greedy_exec_ : g_dec_sample_exec_, st_main_));
        if (hydra_enabled_) {
            OPTC_CK(hydra_launch::extract_wide_res_row_bf16(
                d_streams_, d_readout_logit_, 0, T_max_, hydra_.d_h0_bf16(), H_, st_main_));
            hydra_.set_h0_valid(true);
        }
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        wddm_safe_wait_event(ev_done_);
        cur_pos_ += 1;
        return *out_slot;
    }

    // Eager T=1 solo step used ONLY when `!greedy && repetition_penalty != 1.0f` so solo `c=1`
    // achieves 100% bit-exact parity with batched `c=2..64` CSR penalties (0.0% impact on normal solo!).
    int32_t decode_step_t1_rep_pen_locked(
        int32_t in_tok,
        const nemo_batch::NemoBatchSampleParamsDevice& bsp,
        std::map<int32_t, int32_t>& solo_pen_counts,
        bool& solo_pen_overflow,
        bool stash_raw_logits = false,
        bool* out_raw_stashed = nullptr,
        JsonSchemaFsm* solo_fsm = nullptr
    ) {
        if (out_raw_stashed != nullptr) *out_raw_stashed = false;
        sync_hydra_h0_to_main_locked();
        hydra_.invalidate_h0();
        init_batch_scratch_locked();
        ensure_qsa_kv_committed_locked(cur_pos_ + 1);
        const int32_t pos = cur_pos_;
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, &in_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_pos_ids_, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        forward_target(/*T=*/1, /*is_spec_verify=*/false, /*compute_all_logits=*/true,
                       /*capture_taps=*/drafter_enabled_, st_main_, /*prefill_kv_len=*/0,
                       /*compute_logits=*/true);
        if (drafter_enabled_) {
            dflash2_ingest_ctx_kv(/*T=*/1, d_pos_ids_, st_main_);
        }

        if (!solo_pen_overflow && in_tok >= 0 && in_tok < V_) {
            auto it = solo_pen_counts.find(in_tok);
            if (it != solo_pen_counts.end()) {
                it->second += 1;
            } else if (solo_pen_counts.size() < static_cast<size_t>(nemo_batch::kNemoBatchMaxPenaltyEntriesPerSlot)) {
                solo_pen_counts.emplace(in_tok, 1);
            } else {
                solo_pen_overflow = true;
                solo_pen_counts.clear();
            }
        }

        nemo_batch::NemoBatchSampleParamsDevice sp_step = bsp;
        sp_step.pos = pos;
        std::memset(h_batch_step_desc_pinned_, 0, sizeof(nemo_batch::NemoBatchStepDescDevice));
        h_batch_step_desc_pinned_->emit_slot_ids[0] = 0;
        h_batch_step_desc_pinned_->emit_pos_ids[0]  = pos;
        h_batch_sp_pinned_[0]                       = sp_step;
        OPTC_CK(cudaMemcpyAsync(d_batch_step_desc_, h_batch_step_desc_pinned_,
                                sizeof(nemo_batch::NemoBatchStepDescDevice), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_sp_, h_batch_sp_pinned_,
                                sizeof(nemo_batch::NemoBatchSampleParamsDevice), cudaMemcpyHostToDevice, st_main_));

        std::vector<nemo_batch::NemoBatchPenaltyEntry> entries;
        if (!solo_pen_overflow) {
            entries.reserve(solo_pen_counts.size());
            for (const auto& kv : solo_pen_counts) {
                if (kv.second > 0) entries.push_back(nemo_batch::NemoBatchPenaltyEntry{kv.first, kv.second});
            }
        }
        int32_t row_off[2]   = {0, static_cast<int32_t>(entries.size())};
        int32_t use_pen_f[1] = {(!solo_pen_overflow && !entries.empty()) ? 1 : 0};
        int32_t ovf_f[1]     = {solo_pen_overflow ? 1 : 0};
        nemo_batch::NemoBatchPenaltyCsrDesc csr{};
        (void)upload_batch_sparse_penalties_locked(1, entries.data(), entries.size(), row_off, use_pen_f, ovf_f, csr);

        if (stash_raw_logits && use_pen_f[0] != 0) {
            ensure_lp_raw_logits_stash_locked(1);
            OPTC_CK(cudaMemcpyAsync(
                d_lp_raw_logits_, d_logits_,
                static_cast<size_t>(V_) * sizeof(float),
                cudaMemcpyDeviceToDevice, st_main_));
            if (out_raw_stashed != nullptr) *out_raw_stashed = true;
        }

        nemo_batch::launch_nemo_batch_apply_sparse_penalties(
            d_logits_, d_batch_sp_, d_batch_step_desc_->emit_slot_ids, csr,
            /*n_emit=*/1, V_, /*max_slots=*/1, st_main_);
        if (solo_fsm != nullptr) {
            if (const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, V_, st_main_)) {
                nemo_launch::launch_nemo_apply_token_bitmask(d_logits_, d_mask, V_, st_main_);
            }
        }
        nemo_batch::launch_nemo_batch_sample_topk(
            d_logits_, d_samp_blk_val_, d_samp_blk_idx_,
            d_batch_sp_, d_batch_step_desc_->emit_pos_ids, d_batch_step_desc_->emit_slot_ids,
            d_out_tok_, nullptr, /*n_emit=*/1, V_, /*max_slots=*/1, st_main_);

        int32_t out_tok = 0;
        OPTC_CK(cudaMemcpyAsync(&out_tok, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        wddm_safe_wait_event(ev_done_);
        cur_pos_ += 1;
        return out_tok;
    }

public:
    GenerateStats generate(const GenerateRequest& raw_req, TokenCallback cb) override {
        std::lock_guard<std::mutex> lk(mu_);
        clear_solo_promote_cancel();
        solo_promoted_pending_ = false;
        bayesian_spec_.begin_new_request();
        if (d_sticky_accum_ != nullptr && sticky_router_tel_per_req_) {
            OPTC_CK(cudaMemsetAsync(d_sticky_accum_, 0, sizeof(nemo_launch::Exl3StickyRouterAccumPod), st_main_));
        }
        struct RouterTelScopeFlush {
            NemoChonkRunner* self;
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
        const std::string prompt = req.use_raw_prompt
            ? req.raw_prompt
            : chat_tmpl_->format_prompt_with_options(
                  req.messages, req.enable_thinking, req.tools_json,
                  req.reasoning_effort, req.preserve_thinking);
        if (!tl_loaded_ && req.has_thinkingless_scale &&
            canonicalize_thinkingless_scale(req.thinkingless_scale) != 0.0f) {
            throw std::invalid_argument(
                "Per-request thinkingless_scale requires starting the server with --thinkingless <adapter.safetensors>");
        }
        const float req_tl_scale = resolve_thinkingless_scale(
            tl_loaded_, tl_default_scale_, tl_gate_,
            req.has_thinkingless_scale, req.thinkingless_scale,
            req.enable_thinking, req.reasoning_effort, cfg_.reasoning_effort,
            ReasoningEffortLevel::Unknown, /*treat_default_thinking_as_high=*/true);
        const uint64_t req_steering_salt = thinkingless_prefix_salt(req_tl_scale, tl_fingerprint_);
        if (tl_loaded_) {
            solo_tl_scale_ = req_tl_scale;
            OPTC_CK(cudaMemcpyAsync(d_tl_solo_scale_, &solo_tl_scale_, sizeof(float),
                                    cudaMemcpyHostToDevice, st_main_));
        }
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

        const float raw_temp = (req.temperature < 0.0f) ? 0.0f : req.temperature;
        const float raw_min_p = req.has_min_p
            ? std::max(0.0f, std::min(0.9999f, req.min_p))
            : optc_nemo_min_p_default();
        const int eff_top_k = (raw_temp <= 0.0f)
            ? 1
            : ((!req.has_top_k && raw_min_p > 0.0f)
                ? nemo_launch::kMaxTopK
                : std::max(1, std::min(req.top_k, nemo_launch::kMaxTopK)));
        const bool greedy = (raw_temp <= 0.0f || eff_top_k <= 1);
        const float eff_min_p = greedy ? 0.0f : raw_min_p;
        const float eff_pres = (!greedy) ? req.presence_penalty : 0.0f;
        const float eff_freq = (!greedy) ? req.frequency_penalty : 0.0f;
        const float eff_rep  = (!greedy && req.repetition_penalty > 0.0f && req.repetition_penalty != 1.0f)
            ? req.repetition_penalty : 1.0f;
        const bool use_solo_rep_pen = (!greedy && eff_rep != 1.0f);
        const int32_t use_pen = (eff_pres != 0.0f || eff_freq != 0.0f || use_solo_rep_pen) ? 1 : 0;

        nemo_launch::SampleParamsDevice sp{};
        sp.top_k             = eff_top_k;
        sp.temperature       = greedy ? 0.0f : raw_temp;
        sp.top_p             = std::max(0.01f, std::min(1.0f, req.top_p));
        sp.min_p             = eff_min_p;
        sp.seed              = (req.seed != 0) ? req.seed : nemo_batch::kNemoBatchDefaultSeed;
        sp.presence_penalty  = eff_pres;
        sp.frequency_penalty = eff_freq;

        nemo_batch::NemoBatchSampleParamsDevice bsp_solo{};
        bsp_solo.temperature        = sp.temperature;
        bsp_solo.top_p              = sp.top_p;
        bsp_solo.min_p              = sp.min_p;
        bsp_solo.presence_penalty   = sp.presence_penalty;
        bsp_solo.frequency_penalty  = sp.frequency_penalty;
        bsp_solo.repetition_penalty = eff_rep;
        bsp_solo.top_k              = sp.top_k;
        bsp_solo.pos                = 0;
        bsp_solo.seed               = sp.seed;
        std::map<int32_t, int32_t> solo_rep_counts;
        bool solo_rep_overflow = false;

        std::unique_ptr<JsonSchemaFsm> solo_fsm;
        if (req.response_format.active()) {
            std::string fsm_err;
            solo_fsm = create_configured_fsm(
                req.response_format, *tok_, fsm_vcache_, "nemochonk_latent_moe",
                req.enable_thinking, req.use_raw_prompt, &fsm_err, &eos_ids_);
            if (!solo_fsm) {
                throw std::invalid_argument(
                    fsm_err.empty() ? "Invalid response_format schema" : fsm_err);
            }
        }
        const bool has_fsm = (solo_fsm != nullptr);
        const bool bypass_greedy_reuse = req.logprobs || has_fsm;

        // 1) Lever #3: Live-VRAM + Host-Snapshot LCP Prefix Reuse (works for greedy AND temp > 0!)
        sync_pending_snapshot_locked();
        auto t_pf0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        bool need_sync_main = false;
        bool should_snapshot = false;

        const int live_len = (live_valid_ &&
                              live_steering_salt_ == req_steering_salt &&
                              static_cast<int>(live_tokens_.size()) == cur_pos_)
            ? static_cast<int>(live_tokens_.size()) : 0;
        const bool live_is_prefix =
            (live_len > 0 && live_len <= prompt_n &&
             std::equal(live_tokens_.begin(), live_tokens_.end(), prompt_ids.begin()));
        // If live VRAM matches the ENTIRE prompt exactly, we need either cached greedy token OR live logits!
        const bool live_exact_usable =
            live_is_prefix && (live_len == prompt_n) &&
            ((!bypass_greedy_reuse && greedy && use_pen == 0 && live_has_next_tok_) || live_has_logits_);
        int eff_live_len =
            (live_is_prefix && (live_len < prompt_n || live_exact_usable)) ? live_len : 0;

        const PrefixSnapshot* best_snap = find_best_prefix_snapshot_locked(prompt_ids, req_steering_salt);
        int best_snap_len = best_snap ? best_snap->prefix_len : 0;

        // O(1) In-Place VRAM GDP-Only Prefix Checkpoint match (covers 256K-1M without host KV copy!)
        int inplace_len =
            (inplace_prefix_.valid &&
             inplace_prefix_.has_drafter == drafter_enabled_ &&
             inplace_prefix_.fp8_dsa == use_fp8_dsa_ &&
             inplace_prefix_.kv_mode == kv_mode_ &&
             inplace_prefix_.steering_salt == req_steering_salt &&
             inplace_prefix_.prefix_len > 0 &&
             inplace_prefix_.prefix_len <= prompt_n &&
             inplace_prefix_.tokens.size() == static_cast<size_t>(inplace_prefix_.prefix_len) &&
             std::equal(inplace_prefix_.tokens.begin(), inplace_prefix_.tokens.end(), prompt_ids.begin()))
            ? inplace_prefix_.prefix_len : 0;

        // Wave 2B Lever #5 + Track D3a-1: On RAM prefix miss (or shorter RAM/VRAM prefix), stream-restore
        // exact or LCP snapshot from NVMe via DiskKvDmaStagingRing (0 B idle pinned RAM on miss)!
        std::unique_ptr<PrefixSnapshot> transient_disk_snap;
        struct RestoreHostGuard {
            NemoChonkRunner* self;
            ~RestoreHostGuard() noexcept {
                if (self) self->sync_pending_restore_host_nothrow_locked();
            }
        } restore_host_guard{this};
        bool disk_restored_to_gpu = false;
        if (disk_kv_cache_ != nullptr && std::max({eff_live_len, best_snap_len, inplace_len}) < prompt_n) {
            const PrefixSnapshot* disk_snap = try_load_prefix_snapshot_from_disk_locked(
                prompt_ids, std::max({eff_live_len, best_snap_len, inplace_len}),
                transient_disk_snap, disk_restored_to_gpu, /*restore_logits_on_exact=*/true,
                req_steering_salt);
            // Re-validate live / inplace cache lengths in case a failed direct GPU stream restore wiped live state!
            if (!live_valid_) eff_live_len = 0;
            if (!inplace_prefix_.valid) inplace_len = 0;
            if (disk_snap != nullptr && disk_snap->prefix_len > best_snap_len) {
                best_snap = disk_snap;
                best_snap_len = disk_snap->prefix_len;
            }
        }

        if (eff_live_len > 0 && eff_live_len >= best_snap_len && eff_live_len >= inplace_len) {
            // Live VRAM Prefix Hit (ZERO H2D copy!)
            OPTC_CK(cudaMemsetAsync(d_token_counts_, 0, static_cast<size_t>(V_) * sizeof(int32_t), st_main_));
            st.cache_n = eff_live_len;
            if (eff_live_len == prompt_n) {
                hydra_.invalidate_h0();
                if (!bypass_greedy_reuse && greedy && use_pen == 0 && live_has_next_tok_) {
                    next_tok = live_next_tok_;
                    need_sync_main = true;
                } else {
                    next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    if (!has_fsm && greedy && use_pen == 0) {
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
                live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                should_snapshot    = !has_fsm;
            }
        } else if (inplace_len > 0 && inplace_len >= best_snap_len) {
            // O(1) In-Place VRAM Prefix Hit (~28-157 MiB GDP+SWA H2D, 0 QSA KV copy, works 256K-1M!)
            const bool exact_ck = (inplace_len == prompt_n);
            const bool reuse_ck_greedy = !bypass_greedy_reuse && exact_ck && greedy && use_pen == 0 && inplace_prefix_.has_greedy_next_tok;
            live_valid_        = false;
            live_tokens_.clear();
            live_has_logits_   = false;
            live_has_next_tok_ = false;
            restore_inplace_checkpoint_locked(/*restore_logits=*/exact_ck && !reuse_ck_greedy);
            st.cache_n = inplace_len;
            if (exact_ck) {
                hydra_.invalidate_h0();
                live_tokens_ = prompt_ids;
                live_valid_  = true;
                if (reuse_ck_greedy) {
                    next_tok           = inplace_prefix_.greedy_next_tok;
                    live_next_tok_     = next_tok;
                    live_has_next_tok_ = true;
                    live_has_logits_   = false;
                    need_sync_main     = true;
                } else {
                    next_tok           = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
                    live_has_logits_   = true;
                    live_next_tok_     = next_tok;
                    live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                }
            } else {
                next_tok = prefill_sequence_locked(
                    prompt_ids.data() + inplace_len, prompt_n - inplace_len, sp, greedy, use_pen);
                live_tokens_       = prompt_ids;
                live_valid_        = true;
                live_has_logits_   = true;
                live_next_tok_     = next_tok;
                live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                should_snapshot    = !has_fsm;
            }
        } else if (best_snap != nullptr) {
            // Host-RAM RadixPrefixPool or Async IOCP/DMA Disk-KV LCP Prefix Hit!
            const bool exact_snap = (best_snap_len == prompt_n);
            const bool reuse_snap_greedy = !bypass_greedy_reuse && exact_snap && greedy && use_pen == 0 && best_snap->has_greedy_next_tok;
            if (!disk_restored_to_gpu) {
                restore_prefix_snapshot_locked(*best_snap, /*restore_logits=*/exact_snap && !reuse_snap_greedy);
            }
            st.cache_n = best_snap_len;
            if (exact_snap) {
                hydra_.invalidate_h0();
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
                    live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                }
            } else {
                // Snapshot LCP prefix + delta suffix prefill!
                next_tok = prefill_sequence_locked(
                    prompt_ids.data() + best_snap_len, prompt_n - best_snap_len, sp, greedy, use_pen);
                live_tokens_       = prompt_ids;
                live_valid_        = true;
                live_has_logits_   = true;
                live_next_tok_     = next_tok;
                live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
                should_snapshot    = !has_fsm;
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
            live_has_next_tok_ = (!has_fsm && greedy && use_pen == 0);
            should_snapshot    = !has_fsm;
        }
        if (need_sync_main) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
        if (has_fsm) {
            // Apply TVD=0 FSM mask onto raw prefill logits and re-sample token 0 (never cache masked logits!).
            if (const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, V_, st_main_)) {
                nemo_launch::launch_nemo_apply_token_bitmask(d_logits_, d_mask, V_, st_main_);
                next_tok = sample_existing_logits_locked(prompt_n - 1, sp, greedy, use_pen);
            }
            live_has_logits_   = false;
            live_has_next_tok_ = false;
            should_snapshot    = false;
        }
        live_steering_salt_ = req_steering_salt;
        auto t_pf1 = std::chrono::steady_clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        hooks_.emit_prefill(st.prompt_tokens, st.cache_n);

        // Auto-gated Persisting L2 Window (`OPTC_L2_PERSIST_WINDOW=1` default, `=0` disables):
        // pins contiguous solo GDP state slab (27.09 MiB) on `st_main_` when
        // `buf_bytes <= MaxPersistingL2CacheSize` (avoids baking Streaming into `st_moe_` KV compact).
        optc::l2::ScopedL2PersistWindow l2_persist_main;
        if (optc::l2::persist_window_enabled() && solo_gdp_slab_base_ != nullptr && solo_gdp_slab_bytes_ > 0) {
            const auto win = optc::l2::make_hot_state_window(
                solo_gdp_slab_base_, solo_gdp_slab_bytes_, cudaAccessPropertyStreaming);
            l2_persist_main.activate(st_main_, win);
        }

        // Fence any remaining async H2D checkpoint restore on st_main_ AFTER Token 0 / `t_pf1` is
        // recorded (zero CPU stall; overlaps heavy state restore with prefill/Token-0!).
        fence_restore_all_on_main_locked();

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

        bool in_think = solo_fsm ? (use_think_wrap && solo_fsm->in_thinking_prefix()) : use_think_wrap;
        bool wrap_triggered = false;
        std::string think_tail_text;
        std::vector<int32_t> solo_emitted_ids;
        std::vector<int32_t> solo_think_ids;
        solo_emitted_ids.reserve(static_cast<size_t>(std::min(max_gen, 4096)));

        auto check_think_closed = [&](int32_t tid) {
            if (!in_think) return;
            if (think_end_tok_ >= 0) {
                if (tid == think_end_tok_) {
                    in_think = false;
                    think_tail_text.clear();
                    solo_think_ids.clear();
                }
                return;
            }
            const std::string piece = tok_->decode_token(tid);
            if (!piece.empty()) {
                think_tail_text += piece;
                if (!think_close_tag_.empty() && think_tail_text.find(think_close_tag_) != std::string::npos) {
                    in_think = false;
                    think_tail_text.clear();
                    solo_think_ids.clear();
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
        bool promoted_out = false;

        auto can_promote_solo_now = [&]() -> bool {
            return !has_fsm &&
                   solo_promote_requested_.load(std::memory_order_acquire) &&
                   client_ok && !hit_eos && !hit_user_stop &&
                   st.completion_tokens < max_gen &&
                   (cur_pos_ + 2 < max_ctx_) &&
                   can_solo_promote_fit_locked(cur_pos_);
        };

        const bool sam_active = !has_fsm && sam_enabled_ && (use_pen == 0) && (session_sam_ != nullptr);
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

        const int req_lp_top_k = req.logprobs
            ? std::max(0, std::min(req.top_logprobs, kMaxTopLogprobs))
            : 0;
        bool solo_raw_logits_valid = false;
        if (req.logprobs) {
            init_logprobs_scratch_locked();
            st.token_logprobs.reserve(static_cast<size_t>(std::min(max_gen, 8192)));
        }

        // Exp #4: Training-free context-copy logit bias ring (0 B / 0 ns when OPTC_HYDRA_COPY_BIAS == 0!)
        const bool hydra_copy_bias_on = hydra_enabled_ && (hydra_.config().default_copy_bias > 0.0f);
        const int  hydra_copy_window  = hydra_copy_bias_on ? optc_nemo_hydra_copy_window() : 0;
        std::vector<int32_t> hydra_copy_ring;
        bool hydra_copy_dirty = false;
        auto hydra_copy_push_span = [&](const int32_t* ptr, size_t n) {
            if (!hydra_copy_bias_on || ptr == nullptr || n == 0) return;
            const size_t w = static_cast<size_t>(hydra_copy_window);
            if (n >= w) {
                hydra_copy_ring.assign(ptr + (n - w), ptr + n);
            } else {
                hydra_copy_ring.insert(hydra_copy_ring.end(), ptr, ptr + n);
                if (hydra_copy_ring.size() > w) {
                    hydra_copy_ring.erase(
                        hydra_copy_ring.begin(),
                        hydra_copy_ring.begin() + static_cast<ptrdiff_t>(hydra_copy_ring.size() - w));
                }
            }
            hydra_copy_dirty = true;
        };
        if (hydra_copy_bias_on) {
            hydra_.clear_copy_context();
            hydra_copy_ring.reserve(static_cast<size_t>(hydra_copy_window) + 64ULL);
            hydra_copy_push_span(prompt_ids.data(), prompt_ids.size());
        }

        auto emit_token = [&](int32_t tid, const GpuTokenLogprobPod* precomputed_pod = nullptr,
                              bool push_sam = true, bool push_hydra_copy = true) -> bool {
            if (is_eos_token(tid)) {
                hit_eos = true;
                return false;
            }
            if (req.logprobs) {
                GpuTokenLogprobPod pod{};
                if (precomputed_pod != nullptr) {
                    pod = *precomputed_pod;
                } else if (d_logits_ != nullptr) {
                    const float* logits_src = (solo_raw_logits_valid && d_lp_raw_logits_ != nullptr)
                        ? d_lp_raw_logits_
                        : d_logits_;
                    solo_raw_logits_valid = false;
                    pod = extract_single_row_logprob_locked(logits_src, tid, req_lp_top_k);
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
            if (sam_active && push_sam) session_sam_->push_token(tid);
            if (hydra_copy_bias_on && push_hydra_copy) hydra_copy_push_span(&tid, 1);
            solo_emitted_ids.push_back(tid);
            if (solo_fsm) {
                (void)solo_fsm->advance_token(tid);
                in_think = use_think_wrap && solo_fsm->in_thinking_prefix();
            }
            st.completion_tokens += 1;
            hooks_.emit_tokens(1);
            check_think_closed(tid);
            if (in_think) {
                solo_think_ids.push_back(tid);
                if (solo_think_ids.size() > 1024ULL) {
                    solo_think_ids.erase(
                        solo_think_ids.begin(),
                        solo_think_ids.begin() + static_cast<ptrdiff_t>(solo_think_ids.size() - 512ULL));
                }
            }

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
            think_tail_text.clear();
            solo_think_ids.clear();
            live_has_logits_ = false;
            live_has_next_tok_ = false;
            solo_raw_logits_valid = false;

            std::vector<int32_t> inject_seq;
            if (pending_anchor >= 0) inject_seq.push_back(pending_anchor);
            for (int32_t wtid : wrap_safe_ids) inject_seq.push_back(wtid);

            if (!cb(think_wrap_str_)) client_ok = false;
            const int counted_wrap = std::min<int>(static_cast<int>(wrap_safe_ids.size()), std::max(1, wrap_cost));
            st.completion_tokens += counted_wrap;
            if (counted_wrap > 0) {
                hooks_.emit_tokens(counted_wrap);
            }
            for (int32_t wtid : wrap_safe_ids) {
                solo_emitted_ids.push_back(wtid);
                if (solo_fsm) (void)solo_fsm->advance_token(wtid);
                if (use_solo_rep_pen && !solo_rep_overflow && wtid >= 0 && wtid < V_) {
                    auto it = solo_rep_counts.find(wtid);
                    if (it != solo_rep_counts.end()) it->second += 1;
                    else if (solo_rep_counts.size() < static_cast<size_t>(nemo_batch::kNemoBatchMaxPenaltyEntriesPerSlot)) {
                        solo_rep_counts.emplace(wtid, 1);
                    } else {
                        solo_rep_overflow = true;
                        solo_rep_counts.clear();
                    }
                }
            }
            const int32_t pf_use_pen = use_solo_rep_pen ? 0 : use_pen;
            int32_t tok_after = prefill_sequence_locked(inject_seq, sp, greedy, pf_use_pen);
            if (use_solo_rep_pen && !solo_rep_overflow && !solo_rep_counts.empty()) {
                init_batch_scratch_locked();
                nemo_batch::NemoBatchSampleParamsDevice sp_wrap = bsp_solo;
                sp_wrap.pos = std::max(0, cur_pos_ - 1);
                std::memset(h_batch_step_desc_pinned_, 0, sizeof(nemo_batch::NemoBatchStepDescDevice));
                h_batch_step_desc_pinned_->emit_slot_ids[0] = 0;
                h_batch_step_desc_pinned_->emit_pos_ids[0]  = sp_wrap.pos;
                h_batch_sp_pinned_[0]                       = sp_wrap;
                OPTC_CK(cudaMemcpyAsync(d_batch_step_desc_, h_batch_step_desc_pinned_,
                                        sizeof(nemo_batch::NemoBatchStepDescDevice), cudaMemcpyHostToDevice, st_main_));
                OPTC_CK(cudaMemcpyAsync(d_batch_sp_, h_batch_sp_pinned_,
                                        sizeof(nemo_batch::NemoBatchSampleParamsDevice), cudaMemcpyHostToDevice, st_main_));
                std::vector<nemo_batch::NemoBatchPenaltyEntry> entries;
                entries.reserve(solo_rep_counts.size());
                for (const auto& kv : solo_rep_counts) {
                    if (kv.second > 0) entries.push_back(nemo_batch::NemoBatchPenaltyEntry{kv.first, kv.second});
                }
                int32_t row_off[2]   = {0, static_cast<int32_t>(entries.size())};
                int32_t use_pen_f[1] = {entries.empty() ? 0 : 1};
                int32_t ovf_f[1]     = {0};
                nemo_batch::NemoBatchPenaltyCsrDesc csr{};
                (void)upload_batch_sparse_penalties_locked(1, entries.data(), entries.size(), row_off, use_pen_f, ovf_f, csr);
                if (req.logprobs && !has_fsm && use_pen_f[0] != 0) {
                    ensure_lp_raw_logits_stash_locked(1);
                    OPTC_CK(cudaMemcpyAsync(
                        d_lp_raw_logits_, d_logits_,
                        static_cast<size_t>(V_) * sizeof(float),
                        cudaMemcpyDeviceToDevice, st_main_));
                    solo_raw_logits_valid = true;
                }
                nemo_batch::launch_nemo_batch_apply_sparse_penalties(
                    d_logits_, d_batch_sp_, d_batch_step_desc_->emit_slot_ids, csr,
                    /*n_emit=*/1, V_, /*max_slots=*/1, st_main_);
                nemo_batch::launch_nemo_batch_sample_topk(
                    d_logits_, d_samp_blk_val_, d_samp_blk_idx_,
                    d_batch_sp_, d_batch_step_desc_->emit_pos_ids, d_batch_step_desc_->emit_slot_ids,
                    d_out_tok_, nullptr, /*n_emit=*/1, V_, /*max_slots=*/1, st_main_);
                OPTC_CK(cudaMemcpyAsync(&tok_after, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                wddm_safe_wait_event(ev_done_);
            }
            if (sam_active && !wrap_safe_ids.empty()) {
                session_sam_->push_tokens(wrap_safe_ids.data(), wrap_safe_ids.size());
            }
            if (hydra_copy_bias_on && !wrap_safe_ids.empty()) {
                hydra_copy_push_span(wrap_safe_ids.data(), wrap_safe_ids.size());
            }
            if (live_valid_) {
                live_tokens_.insert(live_tokens_.end(), inject_seq.begin(), inject_seq.end());
            }
            if (solo_fsm) {
                if (const uint32_t* d_mask = fsm_mask_buf_.upload_single(*solo_fsm, V_, st_main_)) {
                    nemo_launch::launch_nemo_apply_token_bitmask(d_logits_, d_mask, V_, st_main_);
                    tok_after = sample_existing_logits_locked(std::max(0, cur_pos_ - 1), sp, greedy, pf_use_pen);
                }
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
        const bool can_use_dflash = drafter_enabled_ && (use_pen == 0) && !has_fsm;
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
            // Safe-boundary check for zero-loss c=1 -> c=2 promotion (Contract §1.4)
            if (can_promote_solo_now()) {
                promoted_out = true;
                break;
            }

            // Check answer_room wrap trigger (budget OR loop) before decoding more tokens
            if (in_think && !wrap_triggered && !wrap_safe_ids.empty() &&
                (st.completion_tokens >= think_budget ||
                 detect_thinking_loop(solo_think_ids, cfg_.thinking_loop_tokens)) &&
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

                            if (req.logprobs && n_commit > 0) {
                                const int lp_n = std::min(n_commit, kLogprobsMaxRows);
                                nemo_launch::launch_nemo_gpu_top_logprobs(
                                    d_logits_, nullptr, d_out_tok_, nullptr, d_lp_out_,
                                    lp_n, V_, static_cast<size_t>(V_), req_lp_top_k, st_main_);
                                OPTC_CK(cudaMemcpyAsync(
                                    h_lp_out_pinned_, d_lp_out_,
                                    static_cast<size_t>(lp_n) * sizeof(GpuTokenLogprobPod),
                                    cudaMemcpyDeviceToHost, st_main_));
                                OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                                wddm_safe_wait_event(ev_done_);
                            }

                            for (int k = 0; k < n_commit; ++k) {
                                next_tok = sam_emitted[k];
                                if (!emit_token(next_tok, (req.logprobs && k < kLogprobsMaxRows) ? &h_lp_out_pinned_[k] : nullptr)) break;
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

            // Path A0: Hydra-EAGLE Arch C (`hydra_eagle_archc_v1`) CUDA-Graphed Chain + Bucketed Linear Verify
            // OP-1/3: Overlaps `st_hydra_` (`extract_h0 + Hydra graph`) || `st_main_` (32L GDP commit), AND
            // pipelines next round's `sam_verify_launch_locked` on `st_main_` before host `emit_token` SSE callbacks!
            // Exp #4: Feeds recent context tokens into `hydra_.set_copy_context(...)` when `OPTC_HYDRA_COPY_BIAS > 0`.
            if (hydra_enabled_ && hydra_.h0_valid() &&
                (d_embed_w_ != nullptr || (vb1_embed_ && optc_nemo_hydra_vb1())) &&
                greedy && !has_fsm &&
                use_pen == 0 && !cold_kv_tier3_active() && chunk_token_cap >= 2 &&
                cur_pos_ + hydra_.block_size() + 2 <= max_ctx_) {
                const bool hydra_ovl_on = optc_nemo_hydra_overlap() && (st_hydra_ != nullptr);
                cudaStream_t hydra_st = hydra_ovl_on ? st_hydra_ : st_main_;
                auto sync_hydra_copy_ctx = [&]() {
                    if (hydra_copy_bias_on && hydra_copy_dirty) {
                        hydra_.set_copy_context(
                            hydra_copy_ring.data(), static_cast<int>(hydra_copy_ring.size()), hydra_st);
                        hydra_copy_dirty = false;
                    }
                };
                // SS-4: Zero-copy `vocab-block-v1` 1-token BF16 decoder when dense `d_embed_w_` is freed
                HydraEagleArchCRuntime::Embed1TokFn hydra_decode_vb1{};
                if (d_embed_w_ == nullptr && vb1_embed_) {
                    hydra_decode_vb1 = [&](const int32_t* d_tok, __nv_bfloat16* d_row_out, cudaStream_t st_cb) {
                        nemo_launch::launch_vb1_embed_to_bf16(vb1_embed_.get(), d_tok, d_row_out, /*T=*/1, st_cb);
                    };
                }

                int32_t hydra_cands[hydra_launch::kMaxHydraHeads];
                int hydra_k = 0;
                sync_hydra_copy_ctx();
                hydra_.draft_chain_to_host(next_tok, hydra_cands, hydra_k, d_embed_w_, hydra_decode_vb1, hydra_st);
                if (hydra_st == st_hydra_ && hydra_k > 0) hydra_h0_event_pending_ = false;
                const int k_run = std::min(hydra_k, std::min(chunk_token_cap - 1, max_ctx_ - cur_pos_ - 3));
                if (k_run >= 1) {
                    const bool can_pipeline_loop =
                        hydra_ovl_on && !req.logprobs && !stop_filter.active() && !in_think;
                    if (!can_pipeline_loop) {
                        int32_t hydra_emitted[nemo_launch::kMaxSamTokens];
                        int hydra_acc = 0;
                        const int n_commit = sam_verify_burst_locked(
                            next_tok, hydra_cands, k_run, sp, /*greedy=*/true, hydra_emitted, hydra_acc);
                        st.spec_rounds   += 1;
                        st.spec_drafted  += k_run;
                        st.spec_accepted += hydra_acc;
                        st.spec_emitted  += n_commit;
                        if (req.logprobs && n_commit > 0) {
                            const int lp_n = std::min(n_commit, kLogprobsMaxRows);
                            nemo_launch::launch_nemo_gpu_top_logprobs(
                                d_logits_, nullptr, d_out_tok_, nullptr, d_lp_out_,
                                lp_n, V_, static_cast<size_t>(V_), req_lp_top_k, st_main_);
                            OPTC_CK(cudaMemcpyAsync(
                                h_lp_out_pinned_, d_lp_out_,
                                static_cast<size_t>(lp_n) * sizeof(GpuTokenLogprobPod),
                                cudaMemcpyDeviceToHost, st_main_));
                            OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                            wddm_safe_wait_event(ev_done_);
                        }
                        for (int k = 0; k < n_commit; ++k) {
                            next_tok = hydra_emitted[k];
                            if (!emit_token(next_tok, (req.logprobs && k < kLogprobsMaxRows) ? &h_lp_out_pinned_[k] : nullptr)) break;
                            if (st.completion_tokens >= max_gen) break;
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

                    // Pipelined OP-1/3 loop:
                    //   1) `sam_verify_finish_locked` launches 32L GDP commit (`st_main_`) || `extract_h0` (`st_hydra_`)
                    //   2) Next Hydra graph runs on `st_hydra_` CONCURRENTLY with 32L GDP commit on `st_main_`
                    //   3) Next `sam_verify_launch_locked` starts on `st_main_` BEFORE CPU `emit_token` SSE callbacks!
                    SamVerifyInFlight inflight{};
                    sam_verify_launch_locked(next_tok, hydra_cands, k_run, sp, /*greedy=*/true, inflight);
                    while (true) {
                        int32_t hydra_emitted[nemo_launch::kMaxSamTokens];
                        int hydra_acc = 0;
                        const int n_commit = sam_verify_finish_locked(inflight, hydra_emitted, hydra_acc);
                        st.spec_rounds   += 1;
                        st.spec_drafted  += inflight.K;
                        st.spec_accepted += hydra_acc;
                        st.spec_emitted  += n_commit;

                        bool eos_in_batch = false;
                        for (int k = 0; k < n_commit; ++k) {
                            if (is_eos_token(hydra_emitted[k])) {
                                eos_in_batch = true;
                                break;
                            }
                        }
                        const int rem_after = max_gen - (st.completion_tokens + n_commit);
                        const bool basic_next_ok =
                            !eos_in_batch &&
                            (rem_after >= 2) &&
                            (cur_pos_ + hydra_.block_size() + 2 <= max_ctx_) &&
                            !can_promote_solo_now();

                        bool pushed_sam = false;
                        bool sam_wants_next = false;
                        if (basic_next_ok && sam_active) {
                            session_sam_->push_tokens(hydra_emitted, static_cast<size_t>(n_commit));
                            pushed_sam = true;
                            if (rem_after >= sam_min_k_prop + 1) {
                                const int probe_rem = std::min(
                                    sam_max_k_, std::min(rem_after - 1, max_ctx_ - cur_pos_ - 3));
                                if (probe_rem >= sam_min_k_prop) {
                                    int32_t probe_buf[nemo_launch::kMaxSamTokens];
                                    SamMatchInfo pinfo{};
                                    const int kp = sam_propose_bounded(
                                        probe_buf, probe_rem, eff_sam_min_match, &pinfo);
                                    if (kp >= sam_min_k_prop &&
                                        (!bayesian_on || bayesian_would_prefer_sam_const(
                                            /*is_sampled=*/false, can_use_dflash, kp, pinfo.match_len, probe_rem))) {
                                        sam_wants_next = true;
                                    }
                                }
                            }
                        }

                        bool pushed_copy = false;
                        if (basic_next_ok && !sam_wants_next && hydra_copy_bias_on) {
                            hydra_copy_push_span(hydra_emitted, static_cast<size_t>(n_commit));
                            pushed_copy = true;
                        }

                        bool launched_next = false;
                        if (basic_next_ok && !sam_wants_next) {
                            const int32_t next_anchor = hydra_emitted[n_commit - 1];
                            sync_hydra_copy_ctx();
                            int32_t next_cands[hydra_launch::kMaxHydraHeads];
                            int next_k = 0;
                            hydra_.draft_chain_to_host(next_anchor, next_cands, next_k, d_embed_w_, hydra_decode_vb1, hydra_st);
                            if (hydra_st == st_hydra_ && next_k > 0) hydra_h0_event_pending_ = false;
                            const int next_k_run = std::min(next_k, std::min(rem_after - 1, max_ctx_ - cur_pos_ - 3));
                            if (next_k_run >= 1) {
                                sam_verify_launch_locked(next_anchor, next_cands, next_k_run, sp, /*greedy=*/true, inflight);
                                launched_next = true;
                            }
                        }

                        for (int k = 0; k < n_commit; ++k) {
                            next_tok = hydra_emitted[k];
                            if (!emit_token(next_tok, nullptr, /*push_sam=*/!pushed_sam, /*push_hydra_copy=*/!pushed_copy)) break;
                            if (st.completion_tokens >= max_gen) break;
                        }

                        if (!launched_next) {
                            break;
                        }
                        if (!client_ok || hit_eos || hit_user_stop || st.completion_tokens >= max_gen) {
                            wddm_safe_wait_event(ev_done_);
                            live_valid_ = false;
                            hydra_.invalidate_h0();
                            break;
                        }
                    }
                    continue;
                }
            }

            // Path A: DFlash-2 SPEC_WHILE multi-round CUDA Graph
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            if (!req.logprobs && can_use_dflash && optc_nemo_spec_while() && !cold_kv_tier3_active() &&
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

                // Dekker guard: check promote before & after clearing host_cancel so signal_solo_promote() is never missed!
                if (can_promote_solo_now()) {
                    promoted_out = true;
                    break;
                }
                std::atomic_ref<int32_t>(h_spec_while_io_->host_cancel).store(kCancelNone, std::memory_order_seq_cst);
                if (can_promote_solo_now()) {
                    promoted_out = true;
                    break;
                }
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
                uint32_t poll_spins = 0;
                const bool n5_throttle_q = optc_nemo_n5_outgraph();
                auto t_poll0 = std::chrono::steady_clock::now();
                auto t_round_prev = t_poll0;
                while (r_idx < max_rounds) {
                    const volatile int32_t ready = h_spec_while_io_->rounds[r_idx].n_commit_ready;
                    if (ready > 0) {
                        poll_spins = 0;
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
                            std::atomic_ref<int32_t>(h_spec_while_io_->host_cancel).store(
                                kCancelClientAbort, std::memory_order_release);
                            r_idx += 1;
                            break;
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
                                int32_t exp_zero = kCancelNone;
                                (void)std::atomic_ref<int32_t>(h_spec_while_io_->host_cancel).compare_exchange_strong(
                                    exp_zero, kCancelClientAbort, std::memory_order_acq_rel, std::memory_order_relaxed);
                                sam_wakeup = true;
                            }
                        }
                        r_idx += 1;
                        continue;
                    }
                    if (!n5_throttle_q || ((++poll_spins & 255u) == 0u)) {
                        if (cudaEventQuery(ev_done_) == cudaSuccess) {
                            break;
                        }
                    }
                    NEMO_CPU_PAUSE();
                    if ((poll_spins & 4095u) == 0u) {
                        auto now = std::chrono::steady_clock::now();
                        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t_poll0).count() > 25) {
                            std::this_thread::yield();
                            t_poll0 = now;
                        }
                    }
                }
                wddm_safe_wait_event(ev_done_);
                std::atomic_thread_fence(std::memory_order_acquire);

                // Drain any remaining completed rounds AFTER ev_done_ (zero dropped tokens under WDDM!)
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
                    if (client_ok && !hit_eos && !hit_user_stop && st.completion_tokens < max_gen) {
                        for (int k = 0; k < rec.n_commit_ready; ++k) {
                            const int32_t tk = rec.pred_tok[k];
                            next_tok = tk;
                            if (!emit_token(tk) || st.completion_tokens >= max_gen) break;
                        }
                    }
                    r_idx += 1;
                }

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
            if (can_use_dflash && optc_nemo_spec_graph() && !cold_kv_tier3_active() &&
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

                    if (req.logprobs && n_commit > 0) {
                        const int lp_n = std::min(n_commit, kLogprobsMaxRows);
                        nemo_launch::launch_nemo_gpu_top_logprobs(
                            d_logits_, d_tree_win_path_, d_tree_emit_tokens_, nullptr, d_lp_out_,
                            lp_n, V_, static_cast<size_t>(V_), req_lp_top_k, st_main_);
                        OPTC_CK(cudaMemcpyAsync(
                            h_lp_out_pinned_, d_lp_out_,
                            static_cast<size_t>(lp_n) * sizeof(GpuTokenLogprobPod),
                            cudaMemcpyDeviceToHost, st_main_));
                        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                        wddm_safe_wait_event(ev_done_);
                    }

                    for (int k = 0; k < n_commit; ++k) {
                        next_tok = rec.pred_tok[k];
                        if (!emit_token(next_tok, (req.logprobs && k < kLogprobsMaxRows) ? &h_lp_out_pinned_[k] : nullptr)) break;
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
                    if (optc_nemo_dflash_l4_sparse() && d_dflash_l4_topk_ != nullptr && n_qsa_layers_ > 0 && cur_pos_ + accepted >= idx_budget_) {
                        const bool stride_on = (kv_retrieve_stride_ > 1) && (B_spec <= stride_topk_cap_) && (d_dsa_topk_prev_ != nullptr);
                        const int32_t* last_qsa_topk = stride_on
                            ? (d_dsa_topk_prev_ + static_cast<size_t>(n_qsa_layers_ - 1) * stride_topk_layer_elems_)
                            : d_dsa_topk_;
                        nemo_launch::launch_nemo_copy_dsa_topk_win_row(
                            last_qsa_topk, nullptr, nullptr, nullptr,
                            d_dflash_l4_topk_, idx_budget_, B_spec, accepted, st_main_);
                    }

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

                    if (req.logprobs && n_commit > 0) {
                        const int lp_n = std::min(n_commit, kLogprobsMaxRows);
                        nemo_launch::launch_nemo_gpu_top_logprobs(
                            d_logits_, nullptr, d_out_tok_, nullptr, d_lp_out_,
                            lp_n, V_, static_cast<size_t>(V_), req_lp_top_k, st_main_);
                        OPTC_CK(cudaMemcpyAsync(
                            h_lp_out_pinned_, d_lp_out_,
                            static_cast<size_t>(lp_n) * sizeof(GpuTokenLogprobPod),
                            cudaMemcpyDeviceToHost, st_main_));
                        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                        wddm_safe_wait_event(ev_done_);
                    }

                    for (int k = 0; k < n_commit; ++k) {
                        next_tok = h_mapped_io_->out_tok[k];
                        if (!emit_token(next_tok, (req.logprobs && k < kLogprobsMaxRows) ? &h_lp_out_pinned_[k] : nullptr)) break;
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

            // Path C: Plain T=1 WHILE CUDA Graph (when drafter is OFF, no rep_pen, and WHILE is enabled)
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
            if (!req.logprobs && !has_fsm && !drafter_enabled_ && !use_solo_rep_pen &&
                optc_nemo_while_decode() && !cold_kv_tier3_active() && chunk_token_cap >= 2) {
                sync_hydra_h0_to_main_locked();
                hydra_.invalidate_h0();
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

                // Dekker guard: check promote before & after clearing host_cancel so signal_solo_promote() is never missed!
                if (can_promote_solo_now()) {
                    promoted_out = true;
                    break;
                }
                std::atomic_ref<int32_t>(h_while_io_->host_cancel).store(kCancelNone, std::memory_order_seq_cst);
                if (can_promote_solo_now()) {
                    promoted_out = true;
                    break;
                }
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
                uint32_t while_spins = 0;
                const bool n5_throttle_while_q = optc_nemo_n5_outgraph();
                auto t_poll0 = std::chrono::steady_clock::now();
                auto t_step_prev = t_poll0;
                while (s_idx < steps) {
                    const volatile int32_t tk = h_while_io_->out_ring[s_idx];
                    if (tk >= 0) {
                        while_spins = 0;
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
                            std::atomic_ref<int32_t>(h_while_io_->host_cancel).store(
                                kCancelClientAbort, std::memory_order_release);
                            s_idx += 1;
                            break;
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
                                int32_t exp_zero = kCancelNone;
                                (void)std::atomic_ref<int32_t>(h_while_io_->host_cancel).compare_exchange_strong(
                                    exp_zero, kCancelClientAbort, std::memory_order_acq_rel, std::memory_order_relaxed);
                                sam_wakeup = true;
                            }
                        }
                        s_idx += 1;
                        continue;
                    }
                    if (!n5_throttle_while_q || ((++while_spins & 255u) == 0u)) {
                        if (cudaEventQuery(ev_done_) == cudaSuccess) {
                            break;
                        }
                    }
                    NEMO_CPU_PAUSE();
                    if ((while_spins & 4095u) == 0u) {
                        auto now = std::chrono::steady_clock::now();
                        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t_poll0).count() > 25) {
                            std::this_thread::yield();
                            t_poll0 = now;
                        }
                    }
                }
                wddm_safe_wait_event(ev_done_);
                std::atomic_thread_fence(std::memory_order_acquire);

                // Drain any remaining completed tokens AFTER ev_done_ (zero dropped tokens under WDDM!)
                while (s_idx < steps && h_while_io_->out_ring[s_idx] >= 0) {
                    const int32_t tk2 = h_while_io_->out_ring[s_idx];
                    next_tok = tk2;
                    st.t1_tail_rounds += 1;
                    if (client_ok && !hit_eos && !hit_user_stop && st.completion_tokens < max_gen) {
                        (void)emit_token(tk2);
                    }
                    s_idx += 1;
                }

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

            // Path G: Zero-Sync Parallel Grammar-Collapsed Speculative Verification (`TVD = 0` exact!)
            // Out-of-line helper preserves zero overhead on unconstrained decode.
            if (has_fsm && !use_solo_rep_pen && use_pen == 0 && !cold_kv_tier3_active() &&
                !solo_fsm->is_dead() && !solo_fsm->is_finished() &&
                chunk_token_cap >= 2 && cur_pos_ + 4 <= max_ctx_) {
                int32_t g_emitted[nemo_launch::kMaxSamTokens];
                int g_drafted = 0, g_acc = 0;
                const int n_commit = run_grammar_collapsed_spec_step_locked(
                    next_tok, chunk_token_cap, sp, greedy, req.logprobs, req_lp_top_k,
                    *solo_fsm, g_emitted, g_drafted, g_acc);
                if (n_commit > 0) {
                    st.spec_rounds   += 1;
                    st.spec_drafted  += g_drafted;
                    st.spec_accepted += g_acc;
                    st.spec_emitted  += n_commit;
                    for (int k = 0; k < n_commit; ++k) {
                        next_tok = g_emitted[k];
                        if (!emit_token(next_tok, (req.logprobs && k < kLogprobsMaxRows) ? &h_lp_out_pinned_[k] : nullptr)) break;
                        if (st.completion_tokens >= max_gen) break;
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
            }

            // Path D: Single-step T=1 CUDA Graph (or eager CSR-penalty / FSM-masked step)
            const int32_t fed_tok = next_tok;
            const auto t_t1_0 = std::chrono::steady_clock::now();
            solo_raw_logits_valid = false;
            if (use_solo_rep_pen || has_fsm) {
                next_tok = decode_step_t1_rep_pen_locked(
                    fed_tok, bsp_solo, solo_rep_counts, solo_rep_overflow,
                    req.logprobs && !has_fsm, &solo_raw_logits_valid, solo_fsm.get());
            } else {
                next_tok = decode_step_t1_graphed_locked(fed_tok, sp, greedy, use_pen);
            }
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

        auto t_dec1 = std::chrono::steady_clock::now();
        st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        sync_hydra_h0_to_main_locked();

        // Zero-loss c=1 -> c=2 Promotion Handoff (DO NOT flush utf8_carry / stop_filter!)
        if (promoted_out) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
            pending_solo_handoff_                   = SoloPromoteHandoff{};
            pending_solo_handoff_.slot_id           = 0;
            pending_solo_handoff_.committed_pos     = cur_pos_;
            pending_solo_handoff_.prompt_tokens     = st.prompt_tokens;
            pending_solo_handoff_.cache_n           = st.cache_n;
            pending_solo_handoff_.emitted_tokens    = st.completion_tokens;
            pending_solo_handoff_.next_anchor_tok   = next_tok;
            if (live_valid_ && static_cast<int>(live_tokens_.size()) == cur_pos_) {
                pending_solo_handoff_.live_tokens = live_tokens_;
            } else {
                pending_solo_handoff_.live_tokens = prompt_ids;
                const size_t need_extra = (cur_pos_ > prompt_n) ? static_cast<size_t>(cur_pos_ - prompt_n) : 0ULL;
                const size_t avail_extra = (solo_emitted_ids.size() > 1)
                    ? std::min(need_extra, solo_emitted_ids.size() - 1) : 0ULL;
                pending_solo_handoff_.live_tokens.insert(
                    pending_solo_handoff_.live_tokens.end(),
                    solo_emitted_ids.begin(),
                    solo_emitted_ids.begin() + static_cast<ptrdiff_t>(avail_extra));
            }
            pending_solo_handoff_.solo_prefill_ms   = st.prefill_ms;
            pending_solo_handoff_.solo_decode_ms    = st.decode_ms;
            pending_solo_handoff_.utf8_carry        = std::move(utf8_carry);
            pending_solo_handoff_.pending_stop_text = std::move(stop_filter.pending);

            bsp_solo.pos               = cur_pos_;
            pending_solo_sp_           = bsp_solo;
            pending_solo_use_pen_      = (!greedy) && (use_pen != 0);
            pending_solo_pen_overflow_ = false;
            pending_solo_pen_counts_.clear();
            if (pending_solo_use_pen_) {
                for (int32_t tk : solo_emitted_ids) {
                    if (tk < 0 || tk >= V_) continue;
                    auto it = pending_solo_pen_counts_.find(tk);
                    if (it != pending_solo_pen_counts_.end()) {
                        it->second += 1;
                    } else if (pending_solo_pen_counts_.size() <
                               static_cast<size_t>(nemo_batch::kNemoBatchMaxPenaltyEntriesPerSlot)) {
                        pending_solo_pen_counts_.emplace(tk, 1);
                    } else {
                        pending_solo_pen_overflow_ = true;
                        pending_solo_pen_counts_.clear();
                        break;
                    }
                }
            }

            pending_solo_think_.reset();
            pending_solo_think_.use_think_wrap  = use_think_wrap;
            pending_solo_think_.in_think        = in_think;
            pending_solo_think_.wrap_triggered  = wrap_triggered;
            pending_solo_think_.max_gen         = max_gen;
            pending_solo_think_.gen_n           = st.completion_tokens;
            pending_solo_think_.think_budget    = think_budget;
            pending_solo_think_.think_tail_text = std::move(think_tail_text);
            if (in_think && !solo_think_ids.empty()) {
                pending_solo_think_.think_gen_ids = std::move(solo_think_ids);
            }

            solo_promoted_pending_ = true;
            st.finish_reason       = "promoted";
            return st;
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

        st.finish_reason = (hit_eos || hit_user_stop) ? "stop"
                         : (st.completion_tokens >= max_gen ? "length" : "stop");

        // Enqueue deferred append-only Phase 2 KV-snapshot D2H asynchronously on `st_snap_` after decode!
        enqueue_deferred_snapshot_phase2_locked();

        // Wave 2B Lever #5 + Track D3a-1/D3a-2: Write-through newly saved RadixPrefixPool snapshots to NVMe (`PHYLKV02`)
        // (runs AFTER `t_dec1` and client streaming so TTFT & decode throughput see 0 ms disk stall!)
        if (disk_kv_cache_ != nullptr) {
            const size_t cap = prefix_pool_.arena_capacity();
            bool any_unpersisted = false;
            for (size_t i = 1; i < cap; ++i) {
                const auto nid = static_cast<RadixPrefixPool<PrefixSnapshot>::NodeId>(i);
                const PrefixSnapshot* s = prefix_pool_.get_payload(nid);
                if (s && !s->disk_persisted) { any_unpersisted = true; break; }
            }
            if (any_unpersisted) {
                sync_pending_snapshot_locked();
                for (size_t i = 1; i < cap; ++i) {
                    const auto nid = static_cast<RadixPrefixPool<PrefixSnapshot>::NodeId>(i);
                    PrefixSnapshot* s = prefix_pool_.get_payload(nid);
                    if (s && !s->disk_persisted) {
                        if (persist_snapshot_to_disk_locked(*s)) {
                            (void)prefix_pool_.set_disk_hash(nid, DiskKvCache::hash_tokens_hex(s->tokens));
                        }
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

            if (sam_max_k_ >= 3 && !check_sam_parity(sp, /*is_greedy_chk=*/true, 3, "greedy-b4")) return false;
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

    // ========================================================================
    // Phylotic v3 D1 Phase 4a: Continuous Batching (`c=2..64`) Interface
    // ========================================================================
    bool supports_continuous_batching() const noexcept override {
        return batch_ready_ && (batch_max_slots_configured_ >= 2);
    }

    BatchCapabilities batch_capabilities() const override {
        return batch_caps_;
    }

    bool tokenize_for_batch(
        const GenerateRequest& req,
        std::vector<int32_t>& out_tokens,
        std::string& err_out) const override
    {
        out_tokens.clear();
        err_out.clear();
        if (!tok_ || !chat_tmpl_) {
            err_out = "NemoChonkRunner tokenizer/chat_template unavailable";
            return false;
        }
        try {
            const std::string prompt = req.use_raw_prompt
                ? req.raw_prompt
                : chat_tmpl_->format_prompt_with_options(
                      req.messages, req.enable_thinking, req.tools_json,
                      req.reasoning_effort, req.preserve_thinking);
            std::vector<int32_t> ids = tok_->encode(prompt);
            if (ids.empty()) {
                ids.push_back(normalize_tok_id(shape_.bos_token_id));
            }
            for (int32_t& id : ids) id = normalize_tok_id(id);
            if (static_cast<int>(ids.size()) >= max_ctx_ - 2) {
                err_out = "Prompt length (" + std::to_string(ids.size()) +
                          ") exceeds max_context (" + std::to_string(max_ctx_) + ")";
                return false;
            }
            out_tokens = std::move(ids);
            return true;
        } catch (const std::exception& ex) {
            err_out = ex.what();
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
            return std::string{};
        }
        return tok_->decode_token(token_id);
    }

    bool is_eos_token_id(int32_t token_id) const noexcept override {
        return is_eos_token(token_id);
    }

    bool batch_admit_slot(const BatchSlotInit& init, int32_t& out_cache_n, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mu_);
        out_cache_n = 0;
        err_out.clear();
        if (!batch_ready_) {
            err_out = "NemoChonkRunner continuous batching resources not initialized";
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
        if (!tl_loaded_ && init.has_thinkingless_scale &&
            canonicalize_thinkingless_scale(init.thinkingless_scale) != 0.0f) {
            err_out = "Per-request thinkingless_scale requires starting the server with --thinkingless <adapter.safetensors>";
            return false;
        }

        sync_pending_snapshot_locked();
        init_batch_scratch_locked();

        const int sid = init.slot_id;
        if (solo_promoted_pending_) {
            err_out = "batch_admit_slot: solo promotion handoff pending";
            return false;
        }
        if (batch_slots_[static_cast<size_t>(sid)].active) {
            release_batch_slot_locked(sid);
        }

        // Reclaim solo VMM KV pages before batch growth so solo + batch never stay doubly committed!
        if (sid == 0 || vmm_kv_committed_bytes() > 0ULL) {
            sync_pending_snapshot_locked();
            if (st_main_) {
                OPTC_CK(cudaStreamSynchronize(st_main_));
            }
            live_valid_ = false;
            live_tokens_.clear();
            inplace_prefix_.valid = false;
            inplace_prefix_.tokens.clear();
            live_has_logits_ = false;
            live_has_next_tok_ = false;
            trim_solo_vmm_kv_to_zero_locked();
        }

        // Acquire per-slot GDP recurrent state slab (`Slot[0]` aliases `solo_gdp_slab_base_` with 0 VMM commits!).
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
                        if (state_slab_.is_valid()) {
                            (void)state_slab_.trim_unused_tail();
                        }
                        if (draft_kv_slab_.is_valid()) {
                            (void)draft_kv_slab_.trim_unused_tail();
                        }
                        if (qsa_kv_pool_.is_valid()) {
                            qsa_kv_pool_.evict_all_prefix_cache();
                            (void)qsa_kv_pool_.trim_unused_vmm_tail();
                        }
                        recycle_all_cow_gdp_cache_locked();
                        if (!check_unified_vram_headroom_locked(est_extra)) {
                            release_batch_spec_resources_locked();
                        }
                    }
                    if (!check_unified_vram_headroom_locked(est_extra)) {
                        err_out = "batch_admit_slot: unified VRAM budget ceiling reached before GDP slab commit";
                        return false;
                    }
                }
            }
            if (!state_slab_.acquire_slot(sid, slot_ptr, /*zero_on_acquire=*/false)) {
                err_out = "batch_admit_slot: failed to acquire GDP state slab: " + state_slab_.last_error();
                return false;
            }
            state_slab_ptrs_dirty_ = true;
        }

        // Resolve per-slot Thinkingless scale + KV prefix isolation salt (pre-validated above before any slab acquire)
        const float slot_tl_scale = resolve_thinkingless_scale(
            tl_loaded_, tl_default_scale_, tl_gate_,
            init.has_thinkingless_scale, init.thinkingless_scale,
            init.enable_thinking, init.reasoning_effort, cfg_.reasoning_effort,
            ReasoningEffortLevel::Unknown, /*treat_default_thinking_as_high=*/true);
        const uint64_t slot_steering_salt = thinkingless_prefix_salt(slot_tl_scale, tl_fingerprint_);

        // CoW prefix block reuse on full 512-token boundaries strictly < prompt_n:
        // Requires BOTH QSA KV pages in `qsa_kv_pool_` AND matching GDP boundary slab in `batch_cow_gdp_cache_`!
        int32_t           cow_blocks_hit  = 0;
        uint64_t          last_hit_hash   = slot_steering_salt;
        BatchCowGdpEntry* matched_gdp_ent = nullptr;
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

            int32_t max_gdp_supported_blocks = 0;
            std::vector<BatchCowGdpEntry*> gdp_entries(static_cast<size_t>(max_cow_blocks), nullptr);
            if (n_gdp_layers_ > 0 && batch_slot_slab_bytes_ > 0ULL) {
                for (int32_t b = 1; b <= max_cow_blocks; ++b) {
                    BatchCowGdpEntry* ent = lookup_cow_gdp_entry_locked(
                        block_hashes[static_cast<size_t>(b - 1)], b * kKvPageTokens);
                    if (ent != nullptr && ent->slab.buf.ptr != nullptr &&
                        ent->slab.buf.bytes == batch_slot_slab_bytes_) {
                        gdp_entries[static_cast<size_t>(b - 1)] = ent;
                        max_gdp_supported_blocks = b;
                    }
                }
            } else {
                max_gdp_supported_blocks = max_cow_blocks;
            }

            if (max_gdp_supported_blocks > 0) {
                int32_t acquired_blocks = 0;
                for (int32_t b = 0; b < max_gdp_supported_blocks; ++b) {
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
                    BatchCowGdpEntry* best_ent = nullptr;
                    if (n_gdp_layers_ > 0 && batch_slot_slab_bytes_ > 0ULL) {
                        for (int32_t b = acquired_blocks; b >= 1; --b) {
                            BatchCowGdpEntry* ent = gdp_entries[static_cast<size_t>(b - 1)];
                            if (ent != nullptr) {
                                best_b   = b;
                                best_ent = ent;
                                break;
                            }
                        }
                    } else {
                        best_b = acquired_blocks;
                    }

                    if (best_b == acquired_blocks && (n_gdp_layers_ == 0 || best_ent != nullptr)) {
                        cow_blocks_hit  = best_b;
                        last_hit_hash   = block_hashes[static_cast<size_t>(cow_blocks_hit - 1)];
                        matched_gdp_ent = best_ent;
                    } else if (best_b > 0 && (n_gdp_layers_ == 0 || best_ent != nullptr)) {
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
                            matched_gdp_ent = best_ent;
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
            lease_pages = std::max<int32_t>(0, prompt_pages - cow_blocks_hit);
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

        // Restore CoW GDP slab OR zero fresh slot slab cleanly on `st_main_`!
        if (slot_ptr != nullptr && batch_slot_slab_bytes_ > 0ULL) {
            if (cow_blocks_hit > 0 && matched_gdp_ent != nullptr) {
                if (matched_gdp_ent->slab.ev != nullptr) {
                    OPTC_CK(cudaStreamWaitEvent(st_main_, matched_gdp_ent->slab.ev, 0));
                }
                const cudaError_t ce = cudaMemcpyAsync(
                    slot_ptr, matched_gdp_ent->slab.buf.ptr, batch_slot_slab_bytes_,
                    cudaMemcpyHostToDevice, st_main_);
                if (ce != cudaSuccess) {
                    if (st_main_) (void)cudaStreamSynchronize(st_main_);
                    if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                        qsa_kv_pool_.release_slot_pages(sid, lease_id, /*keep_cow_prefix=*/true);
                        (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                    }
                    state_slab_.release_slot(sid);
                    state_slab_ptrs_dirty_ = true;
                    err_out = std::string("batch_admit_slot: pinned GDP H2D restore failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                if (matched_gdp_ent->slab.ev != nullptr) {
                    OPTC_CK(cudaEventRecord(matched_gdp_ent->slab.ev, st_main_));
                }
                note_cow_gdp_hit_locked(last_hit_hash);
            } else {
                const cudaError_t ce = cudaMemsetAsync(slot_ptr, 0, batch_slot_slab_bytes_, st_main_);
                if (ce != cudaSuccess) {
                    if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                        qsa_kv_pool_.release_slot_pages(sid, lease_id, /*keep_cow_prefix=*/true);
                        (void)qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_);
                    }
                    state_slab_.release_slot(sid);
                    state_slab_ptrs_dirty_ = true;
                    err_out = std::string("batch_admit_slot: GDP slab cudaMemsetAsync failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }

        // Resolve per-slot sampling parameters identically to solo `generate()` (including `has_min_p` & `top_k <= 64`)
        const float raw_temp = init.has_temperature ? init.temperature : cfg_.default_temperature;
        const float eff_temp = (raw_temp < 0.0f) ? 0.0f : raw_temp;
        const float eff_top_p = init.has_top_p ? init.top_p : cfg_.default_top_p;
        const float raw_min_p = init.has_min_p
            ? std::max(0.0f, std::min(0.9999f, init.min_p))
            : optc_nemo_min_p_default();
        const int raw_top_k = init.has_top_k ? init.top_k : cfg_.default_top_k;
        const int eff_top_k = (eff_temp <= 0.0f)
            ? 1
            : ((!init.has_top_k && raw_min_p > 0.0f)
                ? nemo_batch::kNemoBatchSamplerMaxTopK
                : std::max(1, std::min(raw_top_k, nemo_batch::kNemoBatchSamplerMaxTopK)));
        const bool is_greedy = (eff_temp <= 0.0f || eff_top_k <= 1);
        const uint64_t eff_seed = (init.has_seed && init.seed != 0ULL)
            ? init.seed
            : nemo_batch::kNemoBatchDefaultSeed;
        const float eff_pres = init.has_presence_penalty   ? init.presence_penalty   : cfg_.default_presence_penalty;
        const float eff_freq = init.has_frequency_penalty  ? init.frequency_penalty  : cfg_.default_frequency_penalty;
        const float eff_rep_raw = init.has_repetition_penalty ? init.repetition_penalty : cfg_.default_repetition_penalty;
        const float eff_rep = (eff_rep_raw > 0.0f && eff_rep_raw != 1.0f) ? eff_rep_raw : 1.0f;

        nemo_batch::NemoBatchSampleParamsDevice sp{};
        sp.temperature        = is_greedy ? 0.0f : eff_temp;
        sp.top_k              = is_greedy ? 1 : eff_top_k;
        sp.top_p              = std::max(0.01f, std::min(1.0f, eff_top_p));
        sp.min_p              = is_greedy ? 0.0f : raw_min_p;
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
        sl.pen_overflow       = false;
        sl.prompt_tokens      = init.prompt_tokens;
        if (init.response_format.active()) {
            std::string fsm_err;
            sl.fsm = create_configured_fsm(
                init.response_format, *tok_, fsm_vcache_, "nemochonk_latent_moe",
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
        const int slot_avail_ctx = std::max(1, max_ctx_ - prompt_n - 2);
        if (slot_max_gen > slot_avail_ctx) slot_max_gen = slot_avail_ctx;
        const bool slot_think_wrap = init.enable_thinking && supports_think_ &&
                                     !think_wrap_str_.empty() && !think_wrap_raw_ids_.empty();
        const int slot_reserve = slot_think_wrap ? compute_answer_room_reserve(slot_max_gen) : 0;
        const int wrap_len     = static_cast<int>(think_wrap_raw_ids_.size());
        const int wrap_cost    = slot_think_wrap
            ? std::min<int>(wrap_len, std::max(1, slot_max_gen / 4))
            : 0;
        sl.use_think_wrap      = slot_think_wrap;
        sl.in_think            = slot_think_wrap;
        sl.wrap_triggered      = false;
        sl.max_gen             = slot_max_gen;
        sl.gen_n               = 0;
        sl.think_budget        = (slot_reserve > 0 && slot_max_gen > slot_reserve + wrap_cost + 1)
            ? (slot_max_gen - slot_reserve - wrap_cost)
            : ((slot_reserve > 0 && slot_max_gen >= 32) ? std::max(1, slot_max_gen / 4) : slot_max_gen);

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
        sync_hydra_h0_to_main_locked();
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

        // Independent `decode_rows` & `varlen_rows` validation (`separate_decode_prefill_budget = true`)
        const int64_t max_row_cap = static_cast<int64_t>(
            std::min(nemo_batch::kNemoBatchMaxTokBudget, T_max_));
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
        if (n_ops > nemo_batch::kNemoBatchMaxSlots ||
            decode_rows > static_cast<int64_t>(batch_max_slots_configured_) ||
            decode_rows > max_row_cap ||
            varlen_rows > max_row_cap) {
            res.ok = false;
            populate_batch_pool_stats(res);
            return res;
        }

        init_batch_scratch_locked();

        // Step 1: Validate ops and allocate/CoW-guard QSA KV pages.
        std::array<bool, nemo_batch::kNemoBatchMaxSlots>        op_failed{};
        std::array<std::string, nemo_batch::kNemoBatchMaxSlots> op_err{};
        std::array<bool, nemo_batch::kNemoBatchMaxSlots>        slot_bt_dirty{};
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
            if (op.n_tokens <= 0 || op.start_pos < 0 || (op.start_pos + op.n_tokens) > max_ctx_ ||
                op.token_offset < 0 ||
                (op.token_offset + op.n_tokens) > static_cast<int32_t>(plan.flat_token_ids.size())) {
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
                // Copy-on-Write fault guard on any write touching shared registered pages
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

        const nemo_batch::NemoBatchKvPoolDesc kv_desc =
            (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid())
                ? to_nemo_kv_desc(qsa_kv_pool_.device_view())
                : nemo_batch::NemoBatchKvPoolDesc{};

        // Step 2: Partition valid ops into pure 1-token decode ops vs varlen prefill ops.
        std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> decode_op_indices{};
        std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> varlen_op_indices{};
        int n_decode_ops = 0;
        int n_varlen_ops = 0;
        bool any_decode_logprobs = false;
        bool any_varlen_logprobs = false;
        bool any_decode_rf = false;
        bool any_varlen_rf = false;
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0 || op_failed[static_cast<size_t>(i)]) continue;
            const bool slot_rf = (batch_slots_[static_cast<size_t>(op.slot_id)].fsm != nullptr);
            if (!op.is_prefill && op.n_tokens == 1 && op.emit_logits) {
                decode_op_indices[static_cast<size_t>(n_decode_ops++)] = i;
                if (op.logprobs) any_decode_logprobs = true;
                if (slot_rf) any_decode_rf = true;
            } else {
                varlen_op_indices[static_cast<size_t>(n_varlen_ops++)] = i;
                if (op.emit_logits && op.logprobs) any_varlen_logprobs = true;
                if (op.emit_logits && slot_rf) any_varlen_rf = true;
            }
        }
        const bool any_step_logprobs = any_decode_logprobs || any_varlen_logprobs;

        const int active_slots = count_active_batch_slots_locked();
        const bool will_try_grammar_spec =
            any_decode_rf &&
            !any_step_logprobs &&
            optc_env_bool_flag("OPTC_BATCH_GRAMMAR_SPEC", true) &&
            (plan.spec_draft_k > 0) &&
            (n_varlen_ops == 0) &&
            (n_decode_ops >= 1) &&
            (n_decode_ops <= nemo_batch::kNemoBatchSpecMaxSlots) &&
            (active_slots <= nemo_batch::kNemoBatchSpecMaxSlots);

        // Reclaim lazy batch-spec VRAM to strictly 0 B when concurrency exceeds active spec max slots (`c > 8`),
        // without evicting the verify-only arena on drafterless batched grammar-collapsed steps!
        const int evict_max_slots = will_try_grammar_spec
            ? std::max(batch_caps_.batch_spec_max_slots, nemo_batch::kNemoBatchSpecMaxSlots)
            : batch_caps_.batch_spec_max_slots;
        if (n_decode_ops > evict_max_slots &&
            (batch_spec_arena_bytes_ > 0ULL || (draft_kv_slab_.is_valid() && draft_kv_slab_.committed_bytes() > 0ULL))) {
            if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
            release_batch_spec_resources_locked();
        }

        // Zero-sync parallel batched grammar-collapsed speculation (`c = 1..8`, `100% TVD = 0`).
        // Works in Auto mode even when neural `batch_spec_default_on == false` (0 B draft KV for pure-bridge!).
        if (will_try_grammar_spec &&
            run_batched_grammar_spec_step_locked(
                plan, op_failed, op_err, decode_op_indices, n_decode_ops, kv_desc, res)) {
            populate_batch_pool_stats(res);
            res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            return res;
        }

        // Batched Speculation (`c = 1..8`, opt-in via OPTC_BATCH_SPEC=1; auto-disabled on logprobs/RF/c>max)
        const int eff_max_spec_slots = optc_batch_spec_effective_max_slots(batch_caps_);
        const int min_spec_decode_ops = std::max<int>(1, batch_caps_.batch_spec_min_decode_ops);
        const bool try_batch_spec =
            !any_step_logprobs &&
            !any_decode_rf &&
            (plan.spec_draft_k > 0) &&
            optc_batch_spec_is_active_for_caps(batch_caps_) &&
            batch_caps_.supports_batch_speculation &&
            (n_varlen_ops == 0) &&
            (n_decode_ops >= min_spec_decode_ops) &&
            (n_decode_ops <= eff_max_spec_slots) &&
            (active_slots <= eff_max_spec_slots);
        if (try_batch_spec &&
            run_batched_spec_step_locked(plan, op_failed, op_err, decode_op_indices, n_decode_ops, kv_desc, res)) {
            populate_batch_pool_stats(res);
            res.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            return res;
        }

        std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> op_sampled_tok{};
        std::array<bool, nemo_batch::kNemoBatchMaxSlots>    op_has_sampled_tok{};
        std::array<bool, nemo_batch::kNemoBatchMaxSlots>    op_has_lp_pod{};
        std::vector<GpuTokenLogprobPod>                     op_lp_pods;
        if (any_step_logprobs) {
            init_logprobs_scratch_locked();
            op_lp_pods.resize(static_cast<size_t>(n_ops));
        }

        // Sub-step 2A: Pure batched decode ops (11 CUDA-Graphed buckets {1,2,4,8,16,24,32,40,48,56,64})
        if (n_decode_ops > 0) {
            const int bucket_b = select_batch_graph_bucket(n_decode_ops);
            const int B = (bucket_b <= static_cast<int>(max_row_cap) && bucket_b <= logits_rows_)
                ? bucket_b
                : n_decode_ops;

            nemo_batch::NemoBatchStepDescDevice desc{};
            std::memset(&desc, 0, sizeof(desc));
            for (int r = 0; r < nemo_batch::kNemoBatchMaxTokBudget; ++r) desc.row_slot_ids[r] = -1;
            for (int s = 0; s < nemo_batch::kNemoBatchMaxSlots; ++s) {
                desc.seq_slot_ids[s]  = -1;
                desc.emit_slot_ids[s] = -1;
            }
            desc.n_rows = B;
            desc.n_seqs = 0;
            desc.n_emit = B;

            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> flat_toks{};
            std::array<nemo_batch::NemoBatchSampleParamsDevice, nemo_batch::kNemoBatchMaxSlots> sp_rows{};
            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                int32_t tk = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                if (tk < 0 || tk >= V_) tk = 0;
                flat_toks[static_cast<size_t>(r)] = tk;
                desc.row_slot_ids[r]     = op.slot_id;
                desc.row_pos_ids[r]      = op.start_pos;
                desc.emit_row_indices[r] = r;
                desc.emit_slot_ids[r]    = op.slot_id;
                desc.emit_pos_ids[r]     = op.start_pos;
                sp_rows[static_cast<size_t>(r)]     = sl.sample_params;
                sp_rows[static_cast<size_t>(r)].pos = op.start_pos;
            }
            for (int r = n_decode_ops; r < B; ++r) {
                flat_toks[static_cast<size_t>(r)] = 0;
                sp_rows[static_cast<size_t>(r)]   = nemo_batch::NemoBatchSampleParamsDevice{};
            }

            std::vector<nemo_batch::NemoBatchPenaltyEntry> pen_entries;
            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots + 1> pen_row_offsets{};
            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> pen_use_pen{};
            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> pen_overflow{};
            pack_sparse_penalties_to_host(
                desc.emit_slot_ids, B, pen_entries, pen_row_offsets, pen_use_pen, pen_overflow);

            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> dec_out{};
            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> dec_lp_top_ks{};
            std::vector<GpuTokenLogprobPod> dec_lp_out;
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
                dec_lp_out.resize(static_cast<size_t>(B));
            }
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
                B, flat_toks.data(), desc, sp_rows.data(),
                pen_entries.data(), pen_entries.size(),
                pen_row_offsets.data(), pen_use_pen.data(), pen_overflow.data(),
                kv_desc, dec_out.data(),
                any_decode_logprobs ? dec_lp_top_ks.data() : nullptr,
                any_decode_logprobs ? dec_lp_out.data() : nullptr,
                (dec_fsm_up.n_active_rows > 0) ? &dec_fsm_up : nullptr);

            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op_dec = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl_dec = batch_slots_[static_cast<size_t>(op_dec.slot_id)];
                sl_dec.draft_kv_valid = false;
                sl_dec.draft_kv_len   = 0;
                op_sampled_tok[static_cast<size_t>(op_i)]     = dec_out[static_cast<size_t>(r)];
                op_has_sampled_tok[static_cast<size_t>(op_i)] = true;
                if (any_decode_logprobs && op_dec.logprobs) {
                    op_lp_pods[static_cast<size_t>(op_i)]    = dec_lp_out[static_cast<size_t>(r)];
                    op_has_lp_pod[static_cast<size_t>(op_i)] = true;
                }
            }
        }

        // Sub-step 2B: Eager varlen prefill / mixed ops (`R_total <= recommended_b_tok <= 512`)
        if (n_varlen_ops > 0) {
            nemo_batch::NemoBatchStepDescDevice desc{};
            std::memset(&desc, 0, sizeof(desc));
            for (int r = 0; r < nemo_batch::kNemoBatchMaxTokBudget; ++r) desc.row_slot_ids[r] = -1;
            for (int s = 0; s < nemo_batch::kNemoBatchMaxSlots; ++s) {
                desc.seq_slot_ids[s]  = -1;
                desc.emit_slot_ids[s] = -1;
            }

            std::vector<int32_t> flat_toks;
            flat_toks.reserve(static_cast<size_t>(std::max<int64_t>(1, varlen_rows)));
            std::array<nemo_batch::NemoBatchSampleParamsDevice, nemo_batch::kNemoBatchMaxSlots> sp_rows{};
            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> varlen_emit_op_i{};
            int row_cursor      = 0;
            int seq_cursor      = 0;
            int emit_cursor     = 0;
            int max_pos_in_step = 0;

            for (int vi = 0; vi < n_varlen_ops; ++vi) {
                const int op_i = varlen_op_indices[static_cast<size_t>(vi)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                desc.seq_slot_ids[seq_cursor]    = op.slot_id;
                desc.seq_row_offsets[seq_cursor] = row_cursor;
                desc.seq_row_lens[seq_cursor]    = op.n_tokens;

                for (int k = 0; k < op.n_tokens; ++k) {
                    int32_t tk = plan.flat_token_ids[static_cast<size_t>(op.token_offset + k)];
                    if (tk < 0 || tk >= V_) tk = 0;
                    flat_toks.push_back(tk);
                    const int32_t p = op.start_pos + k;
                    desc.row_slot_ids[row_cursor] = op.slot_id;
                    desc.row_pos_ids[row_cursor]  = p;
                    if (p > max_pos_in_step) max_pos_in_step = p;
                    ++row_cursor;
                }

                if (op.emit_logits) {
                    const int last_row = row_cursor - 1;
                    desc.emit_row_indices[emit_cursor] = last_row;
                    desc.emit_slot_ids[emit_cursor]    = op.slot_id;
                    desc.emit_pos_ids[emit_cursor]     = desc.row_pos_ids[last_row];
                    sp_rows[static_cast<size_t>(emit_cursor)]     = sl.sample_params;
                    sp_rows[static_cast<size_t>(emit_cursor)].pos = desc.row_pos_ids[last_row];
                    varlen_emit_op_i[static_cast<size_t>(emit_cursor)] = op_i;
                    ++emit_cursor;
                }
                ++seq_cursor;
            }
            desc.seq_row_offsets[seq_cursor] = row_cursor;
            desc.n_rows = row_cursor;
            desc.n_seqs = seq_cursor;
            desc.n_emit = emit_cursor;

            std::vector<nemo_batch::NemoBatchPenaltyEntry> pen_entries;
            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots + 1> pen_row_offsets{};
            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> pen_use_pen{};
            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> pen_overflow{};
            if (emit_cursor > 0) {
                pack_sparse_penalties_to_host(
                    desc.emit_slot_ids, emit_cursor, pen_entries, pen_row_offsets, pen_use_pen, pen_overflow);
            }

            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> varlen_out{};
            std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> varlen_lp_top_ks{};
            std::vector<GpuTokenLogprobPod> varlen_lp_out;
            const bool do_varlen_lp = any_varlen_logprobs && (emit_cursor > 0);
            if (do_varlen_lp) {
                varlen_lp_top_ks.fill(-1);
                for (int e = 0; e < emit_cursor; ++e) {
                    const int op_i = varlen_emit_op_i[static_cast<size_t>(e)];
                    const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                    if (op.logprobs) {
                        varlen_lp_top_ks[static_cast<size_t>(e)] =
                            std::max(0, std::min(static_cast<int>(op.top_logprobs), kMaxTopLogprobs));
                    }
                }
                varlen_lp_out.resize(static_cast<size_t>(emit_cursor));
            }
            FsmGpuMaskBuffer::BatchUpload varlen_fsm_up{};
            if (any_varlen_rf && emit_cursor > 0) {
                std::vector<JsonSchemaFsm*> row_fsms(static_cast<size_t>(emit_cursor), nullptr);
                for (int e = 0; e < emit_cursor; ++e) {
                    const int32_t esid = desc.emit_slot_ids[e];
                    if (esid >= 0) row_fsms[static_cast<size_t>(e)] = batch_slots_[static_cast<size_t>(esid)].fsm.get();
                }
                varlen_fsm_up = fsm_mask_buf_.upload_batch(row_fsms, V_, st_main_);
            }
            run_batched_varlen_step_locked(
                row_cursor, seq_cursor, emit_cursor, max_pos_in_step,
                flat_toks.data(), desc, sp_rows.data(),
                pen_entries.data(), pen_entries.size(),
                pen_row_offsets.data(), pen_use_pen.data(), pen_overflow.data(),
                kv_desc, varlen_out.data(),
                do_varlen_lp ? varlen_lp_top_ks.data() : nullptr,
                do_varlen_lp ? varlen_lp_out.data() : nullptr,
                (varlen_fsm_up.n_active_rows > 0) ? &varlen_fsm_up : nullptr);

            for (int vi = 0; vi < n_varlen_ops; ++vi) {
                const int op_i = varlen_op_indices[static_cast<size_t>(vi)];
                const auto& op_vl = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl_vl = batch_slots_[static_cast<size_t>(op_vl.slot_id)];
                sl_vl.draft_kv_valid = false;
                sl_vl.draft_kv_len   = 0;
            }

            for (int e = 0; e < emit_cursor; ++e) {
                const int op_i = varlen_emit_op_i[static_cast<size_t>(e)];
                op_sampled_tok[static_cast<size_t>(op_i)]     = varlen_out[static_cast<size_t>(e)];
                op_has_sampled_tok[static_cast<size_t>(op_i)] = true;
                if (do_varlen_lp && plan.seq_ops[static_cast<size_t>(op_i)].logprobs) {
                    op_lp_pods[static_cast<size_t>(op_i)]    = varlen_lp_out[static_cast<size_t>(e)];
                    op_has_lp_pod[static_cast<size_t>(op_i)] = true;
                }
            }
        }

        // Step 3: Update per-slot state, register newly completed 512-token CoW prefix blocks + GDP snapshots,
        // apply thinking answer-room wrap & loop detection, and emit raw tokens.
        res.ok = true;
        res.slot_outputs.reserve(static_cast<size_t>(n_ops));

        auto record_slot_pen_token = [this](NemoBatchSlotState& sl, int32_t tk) {
            if (!sl.use_pen || sl.pen_overflow || tk < 0 || tk >= V_) return;
            auto it = sl.pen_counts.find(tk);
            if (it != sl.pen_counts.end()) {
                it->second += 1;
            } else if (sl.pen_counts.size() < static_cast<size_t>(nemo_batch::kNemoBatchMaxPenaltyEntriesPerSlot)) {
                sl.pen_counts.emplace(tk, 1);
            } else {
                sl.pen_overflow = true;
                sl.pen_counts.clear();
            }
        };

        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0) continue;

            BatchStepSlotOutput out{};
            out.slot_id = op.slot_id;
            if (op_failed[static_cast<size_t>(i)]) {
                out.failed    = true;
                out.error_msg = op_err[static_cast<size_t>(i)];
                res.slot_outputs.push_back(std::move(out));
                continue;
            }

            auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int32_t new_pos = op.start_pos + op.n_tokens;
            sl.cur_pos            = new_pos;
            out.new_pos           = new_pos;
            out.pages_allocated   = sl.num_qsa_pages;

            if (op.is_prefill) {
                res.prefill_tokens_processed += op.n_tokens;
                if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid() && !sl.prompt_tokens.empty()) {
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
                                // Capture GDP snapshots every 512 tok up to 4096, then every 2048 tok
                                // (matching Nano's `max_prefill_b_tok == 2048`) while still registering
                                // all intermediate 512-tok QSA KV prefix blocks so long suffixes never
                                // trigger redundant D2H copies or self-evict shared system prompts.
                                const bool want_gdp = (blk_end <= 4096) || ((blk_end % 2048) == 0);
                                if (n_gdp_layers_ > 0 && want_gdp && new_pos == blk_end &&
                                    lookup_cow_gdp_entry_locked(h, blk_end) == nullptr) {
                                    (void)capture_cow_gdp_entry_locked(op.slot_id, h, blk_end);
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
                const bool is_synthetic_mini_b = (n_layers_ <= 6 && V_ <= 2048);
                auto arm_slot_think_wrap = [&]() {
                    sl.pending_wrap_ids.resize(think_wrap_raw_ids_.size());
                    for (size_t wi = 0; wi < think_wrap_raw_ids_.size(); ++wi) {
                        int32_t wtid = think_wrap_raw_ids_[wi];
                        if (wtid < 0 || wtid >= V_) {
                            wtid = is_synthetic_mini_b ? (((wtid % V_) + V_) % V_) : 0;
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
                    if (think_end_tok_ >= 0) {
                        if (tid_chk == think_end_tok_) {
                            sl.in_think = false;
                            sl.think_tail_text.clear();
                            sl.think_gen_ids.clear();
                        }
                        return;
                    }
                    const std::string piece = tok_ ? tok_->decode_token(tid_chk) : std::string{};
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

                auto make_wrap_logprob_pod = [&](int32_t wtok) -> GpuTokenLogprobPod {
                    GpuTokenLogprobPod wpod{};
                    wpod.chosen_id      = wtok;
                    wpod.chosen_logprob = -100.0f;
                    wpod.top_k          = 0;
                    if (op_has_lp_pod[static_cast<size_t>(i)]) {
                        const auto& spod = op_lp_pods[static_cast<size_t>(i)];
                        if (spod.chosen_id == wtok) {
                            return spod;
                        }
                        wpod.top_k = spod.top_k;
                        for (int k = 0; k < spod.top_k && k < kMaxTopLogprobs; ++k) {
                            wpod.top_ids[k]      = spod.top_ids[k];
                            wpod.top_logprobs[k] = spod.top_logprobs[k];
                            if (spod.top_ids[k] == wtok) {
                                wpod.chosen_logprob = spod.top_logprobs[k];
                            }
                        }
                    }
                    return wpod;
                };

                if (sl.pending_wrap_pos < sl.pending_wrap_ids.size()) {
                    // Drain forced `<think>` wrap-up tokens one per decode step so each token is GPU-ingested
                    // through QSA KV and GDP S/conv before resuming real answer sampling!
                    const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                    if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                        sl.pending_wrap_ids.clear();
                        sl.pending_wrap_pos = 0;
                    }
                    out.n_emitted         = 1;
                    out.emitted_tokens[0] = wtok;
                    if (op.logprobs) {
                        out.emitted_logprobs.push_back(make_wrap_logprob_pod(wtok));
                    }
                    out.hit_eos           = false;
                    sl.gen_n             += 1;
                    res.decode_tokens_emitted += 1;
                    if (sl.fsm) {
                        (void)sl.fsm->advance_token(wtok);
                        sl.in_think = sl.use_think_wrap && sl.fsm->in_thinking_prefix();
                    }
                    record_slot_pen_token(sl, wtok);
                } else {
                    const int32_t tok = op_sampled_tok[static_cast<size_t>(i)];
                    const bool is_eos = (tok < 0 || tok >= V_ || is_eos_token(tok));
                    const int wrap_sz = static_cast<int>(think_wrap_raw_ids_.size());
                    const bool full_wrap_fits = (wrap_sz > 0) &&
                                                (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                (new_pos + wrap_sz + 2 < max_ctx_);
                    const bool short_close_fits = (!full_wrap_fits) && (think_end_tok_ >= 0) &&
                                                  (sl.gen_n + 2 < sl.max_gen) &&
                                                  (new_pos + 3 < max_ctx_);
                    const bool can_wrap = sl.use_think_wrap && sl.in_think && !sl.wrap_triggered &&
                                          (full_wrap_fits || short_close_fits);
                    auto arm_fitted_wrap = [&]() {
                        if (full_wrap_fits) {
                            arm_slot_think_wrap();
                        } else {
                            sl.pending_wrap_ids = {normalize_tok_id(think_end_tok_)};
                            sl.pending_wrap_pos = 0;
                            sl.wrap_triggered   = true;
                            sl.in_think         = false;
                            sl.think_tail_text.clear();
                            sl.think_gen_ids.clear();
                        }
                    };
                    if (is_eos && can_wrap) {
                        // Match solo EOS-in-`<think>` wrap: force `</think>` wrap instead of empty answer!
                        arm_fitted_wrap();
                        const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                        if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                            sl.pending_wrap_ids.clear();
                            sl.pending_wrap_pos = 0;
                        }
                        out.n_emitted         = 1;
                        out.emitted_tokens[0] = wtok;
                        if (op.logprobs) {
                            out.emitted_logprobs.push_back(make_wrap_logprob_pod(wtok));
                        }
                        out.hit_eos           = false;
                        sl.gen_n             += 1;
                        res.decode_tokens_emitted += 1;
                        if (sl.fsm) {
                            (void)sl.fsm->advance_token(wtok);
                            sl.in_think = sl.use_think_wrap && sl.fsm->in_thinking_prefix();
                        }
                        record_slot_pen_token(sl, wtok);
                    } else if (is_eos) {
                        out.n_emitted = 0;
                        out.hit_eos   = true;
                    } else {
                        out.n_emitted         = 1;
                        out.emitted_tokens[0] = tok;
                        if (op.logprobs && op_has_lp_pod[static_cast<size_t>(i)]) {
                            out.emitted_logprobs.push_back(op_lp_pods[static_cast<size_t>(i)]);
                        }
                        out.hit_eos           = false;
                        sl.gen_n             += 1;
                        res.decode_tokens_emitted += 1;
                        if (sl.fsm) {
                            (void)sl.fsm->advance_token(tok);
                            sl.in_think = sl.use_think_wrap && sl.fsm->in_thinking_prefix();
                        }
                        record_slot_pen_token(sl, tok);
                        if (sl.in_think) {
                            update_slot_think_closed(tok);
                            if (sl.in_think) {
                                sl.think_gen_ids.push_back(tok);
                                if (sl.think_gen_ids.size() > 1024ULL) {
                                    sl.think_gen_ids.erase(
                                        sl.think_gen_ids.begin(),
                                        sl.think_gen_ids.begin() + static_cast<ptrdiff_t>(sl.think_gen_ids.size() - 512ULL));
                                }
                                const bool full_after_fits = (wrap_sz > 0) &&
                                                             (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                             (new_pos + wrap_sz + 2 < max_ctx_);
                                const bool short_after_fits = (!full_after_fits) && (think_end_tok_ >= 0) &&
                                                              (sl.gen_n + 2 < sl.max_gen) &&
                                                              (new_pos + 3 < max_ctx_);
                                const bool can_wrap_after = sl.use_think_wrap && !sl.wrap_triggered &&
                                                            (full_after_fits || short_after_fits);
                                if (can_wrap_after &&
                                    (sl.gen_n >= sl.think_budget ||
                                     detect_thinking_loop(sl.think_gen_ids, cfg_.thinking_loop_tokens))) {
                                    if (full_after_fits) {
                                        arm_slot_think_wrap();
                                    } else {
                                        sl.pending_wrap_ids = {normalize_tok_id(think_end_tok_)};
                                        sl.pending_wrap_pos = 0;
                                        sl.wrap_triggered   = true;
                                        sl.in_think         = false;
                                        sl.think_tail_text.clear();
                                        sl.think_gen_ids.clear();
                                    }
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
        if (h_while_io_ != nullptr) {
            int32_t expected = kCancelNone;
            std::atomic_ref<int32_t>(h_while_io_->host_cancel)
                .compare_exchange_strong(expected, kCancelPromoteToBatch,
                                         std::memory_order_acq_rel, std::memory_order_relaxed);
        }
        if (h_spec_while_io_ != nullptr) {
            int32_t expected = kCancelNone;
            std::atomic_ref<int32_t>(h_spec_while_io_->host_cancel)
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
        sync_hydra_h0_to_main_locked();
        if (st_main_) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }

        const int32_t committed_pos = pending_solo_handoff_.committed_pos;
        const int32_t n_pages = (n_qsa_layers_ > 0 && committed_pos > 0)
            ? ((committed_pos + kKvPageTokens - 1) / kKvPageTokens)
            : 0;

        if (!can_solo_promote_fit_locked(committed_pos)) {
            solo_promoted_pending_ = false;
            return false;
        }
        if (n_qsa_layers_ > 0 && n_pages > ((max_ctx_ + kKvPageTokens - 1) / kKvPageTokens)) {
            solo_promoted_pending_ = false;
            return false;
        }

        init_batch_scratch_locked();

        // Acquire Slot[0] in `state_slab_` (zero-copy aliased in FP32 mode; converted Solo FP32 -> Slot[0] FP16 in FP16 mode!).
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

        // Under OPTC_NEMO_BATCH_STATE_FP16=1, Slot[0] is non-aliased FP16 S: convert solo FP32 S -> Slot[0] FP16 S
        // and copy conv_live tail onto Slot[0] cleanly on st_main_!
        if (batch_state_fp16_ && state_slab_.is_valid() && slot0_ptr != nullptr &&
            n_gdp_layers_ > 0 && solo_gdp_slab_base_ != nullptr) {
            auto* dst_u8 = static_cast<uint8_t*>(slot0_ptr);
            nemo_batch::launch_nemo_batch_convert_solo_gdp_s_to_fp16(
                solo_gdp_slab_base_, solo_gdp_s_stride_bytes_,
                dst_u8, batch_gdp_s_stride_bytes_,
                gdp_h_, n_gdp_layers_, st_main_);
            const size_t conv_total_b = static_cast<size_t>(n_gdp_layers_) * solo_gdp_conv_stride_bytes_;
            if (conv_total_b > 0ULL) {
                OPTC_CK(cudaMemcpyAsync(
                    dst_u8 + batch_gdp_off_conv_bytes_,
                    solo_gdp_slab_base_ + solo_gdp_off_conv_bytes_,
                    conv_total_b, cudaMemcpyDeviceToDevice, st_main_));
            }
        }

        // Bit-lossless Solo -> Paged QSA KV + DSA migration -> Slot[0], then trim solo VMM KV to 0 B!
        if (n_qsa_layers_ > 0 && n_pages > 0 && qsa_kv_pool_.is_valid()) {
            const auto kv_desc = to_nemo_kv_desc(qsa_kv_pool_.device_view());
            migrate_solo_qsa_kv_to_slot0_locked(kv_desc, n_pages);
        }
        if (st_main_) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }

        trim_solo_vmm_kv_to_zero_locked();
        live_valid_ = false;
        live_tokens_.clear();
        live_has_logits_ = false;
        live_has_next_tok_ = false;
        inplace_prefix_.valid = false;
        inplace_prefix_.tokens.clear();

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
        sl.pen_overflow       = pending_solo_pen_overflow_;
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
        if (st_main_) {
            OPTC_CK(cudaStreamSynchronize(st_main_));
        }
        release_batch_spec_resources_locked();
        if (qsa_kv_pool_.is_valid()) {
            (void)qsa_kv_pool_.trim_unused_vmm_tail();
        }
        if (state_slab_.is_valid()) {
            (void)state_slab_.trim_unused_tail();
        }
        return true;
    }

    size_t batch_committed_slab_bytes() const noexcept override {
        // Report only mandatory per-slot state slabs (`state_slab_`); exclude evictable
        // `draft_kv_slab_` + `batch_spec_arena_bytes_` (still tracked in `batch_vmm_committed_bytes()`
        // for the runner's GPU OOM guard) so optional drafter memory never causes BatchScheduler
        // to refuse admission or truncate requests.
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
        if (d_embed_w_ == nullptr) {
            err_out = "NemoChonkRunner: d_embed_w_ not resident on GPU (disable --vocab-block for tap extraction)";
            return false;
        }
        for (int32_t tid : token_ids) {
            if (tid < 0 || tid >= V_) {
                err_out = "NemoChonkRunner: token_id out of vocab range in embed-rows";
                return false;
            }
        }
        hidden_size_out = H_;
        out_bf16.resize(token_ids.size() * static_cast<size_t>(H_));
        for (size_t i = 0; i < token_ids.size(); ++i) {
            const int32_t tid = token_ids[i];
            OPTC_CK(cudaMemcpyAsync(
                out_bf16.data() + i * static_cast<size_t>(H_),
                d_embed_w_ + static_cast<size_t>(tid) * static_cast<size_t>(H_),
                static_cast<size_t>(H_) * sizeof(uint16_t),
                cudaMemcpyDeviceToHost, st_main_));
        }
        OPTC_CK(cudaStreamSynchronize(st_main_));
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
        sync_pending_snapshot_locked();
        const bool use_custom_layers = !tap_layers_override.empty() &&
            (!drafter_enabled_ || tap_layers_override != dflash_cfg_.target_layer_ids);
        if (!use_custom_layers && (!drafter_enabled_ || d_tap_buf_ == nullptr || dflash_cfg_.target_layer_ids.empty())) {
            res.error = "NemoChonkRunner: d_tap_buf_ requires --drafter + --enable-tap-extract (or explicit tap_layers)";
            return res;
        }
        if (!tap_mode_override.empty()) {
            const NemoTapMode cur_mode = optc_nemo_tap_mode();
            const bool mode_ok =
                ((tap_mode_override == "block_readout" || tap_mode_override == "readout") && cur_mode == NemoTapMode::READOUT) ||
                (tap_mode_override == "mean" && cur_mode == NemoTapMode::MEAN) ||
                (tap_mode_override == "next_reader" && cur_mode == NemoTapMode::NEXT_READER);
            if (!mode_ok) {
                res.error = "NemoChonkRunner: tap_mode_override='" + tap_mode_override +
                            "' mismatches active OPTC_NEMOCHONK_TAP_MODE (set OPTC_NEMOCHONK_TAP_MODE=readout for block_readout)";
                return res;
            }
        }
        const std::vector<int> eff_layers = use_custom_layers ? tap_layers_override : dflash_cfg_.target_layer_ids;
        if (eff_layers.empty() || static_cast<int>(eff_layers.size()) > n_layers_) {
            res.error = "NemoChonkRunner: invalid tap_layers size";
            return res;
        }
        std::vector<uint8_t> seen_layers(static_cast<size_t>(n_layers_), 0u);
        int last_layer_slot = -1;
        for (size_t s = 0; s < eff_layers.size(); ++s) {
            const int lid = eff_layers[s];
            if (lid < 0 || lid >= n_layers_) {
                res.error = "NemoChonkRunner: tap layer id out of [0, n_layers-1]";
                return res;
            }
            if (seen_layers[static_cast<size_t>(lid)]) {
                res.error = "NemoChonkRunner: duplicate layer id in tap_layers_override";
                return res;
            }
            seen_layers[static_cast<size_t>(lid)] = 1u;
            if (lid == n_layers_ - 1) last_layer_slot = static_cast<int>(s);
        }
        const int T = static_cast<int>(token_ids.size());
        const int n_taps = static_cast<int>(eff_layers.size());
        if (T <= 0 || T > max_ctx_) {
            res.error = "NemoChonkRunner: token_ids length out of [1, max_ctx]";
            return res;
        }
        for (int32_t tid : token_ids) {
            if (tid < 0 || tid >= V_) { res.error = "NemoChonkRunner: token_id out of vocab range"; return res; }
        }
        for (int32_t ap : anchor_positions) {
            if (ap < 0 || ap >= T) { res.error = "NemoChonkRunner: anchor_position out of [0, T-1]"; return res; }
        }

        const int n_anchors = static_cast<int>(anchor_positions.size());
        const size_t taps_elems = static_cast<size_t>(n_anchors) * static_cast<size_t>(n_taps) * static_cast<size_t>(H_);
        const size_t hid_elems  = static_cast<size_t>(n_anchors) * static_cast<size_t>(H_);
        if ((taps_elems + hid_elems) * sizeof(uint16_t) > 512ULL * 1024ULL * 1024ULL) {
            res.error = "NemoChonkRunner: tap extraction payload exceeds 512 MiB cap";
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

        struct NemoTapGuard {
            NemoChonkRunner* self = nullptr;
            bool             dirty = false;
            bool             swapped = false;
            bool             saved_drafter_enabled = false;
            __nv_bfloat16*   saved_d_tap_buf = nullptr;
            __nv_bfloat16*   tmp_d_tap_buf = nullptr;
            std::vector<int> saved_target_layers;
            std::vector<int> saved_layer_tap_slots;
            ~NemoTapGuard() noexcept {
                if (!self) return;
                (void)cudaStreamSynchronize(self->st_main_);
                if (swapped) {
                    self->drafter_enabled_ = saved_drafter_enabled;
                    self->d_tap_buf_ = saved_d_tap_buf;
                    self->dflash_cfg_.target_layer_ids = std::move(saved_target_layers);
                    for (size_t l = 0; l < saved_layer_tap_slots.size() && l < self->layers_.size(); ++l) {
                        self->layers_[l].tap_slot = saved_layer_tap_slots[l];
                    }
                }
                if (tmp_d_tap_buf) (void)cudaFree(tmp_d_tap_buf);
                if (dirty) {
                    self->live_valid_ = false;
                    self->live_tokens_.clear();
                    self->live_has_logits_ = false;
                    self->live_has_next_tok_ = false;
                    try {
                        self->reset_live_state_locked();
                    } catch (...) {
                        // Best-effort cleanup during stack unwinding; never std::terminate()
                    }
                }
            }
        } guard;
        guard.self = this;

        // Reset live state BEFORE swapping `dflash_cfg_.target_layer_ids` so `d_tap_compact_` memset
        // always uses the drafter's original tap count and never overruns when `eff_layers.size()` is larger!
        guard.dirty = true;
        live_valid_ = false;
        live_tokens_.clear();
        live_has_logits_ = false;
        live_has_next_tok_ = false;
        reset_live_state_locked();
        ensure_qsa_kv_committed_locked(T);

        if (use_custom_layers) {
            const size_t tmp_bytes = static_cast<size_t>(eff_chunk) * static_cast<size_t>(n_taps) *
                                     static_cast<size_t>(H_) * sizeof(__nv_bfloat16);
            if (cudaMalloc(&guard.tmp_d_tap_buf, tmp_bytes) != cudaSuccess) {
                res.error = "NemoChonkRunner: cudaMalloc failed for temporary custom tap buffer";
                return res;
            }
            guard.saved_drafter_enabled = drafter_enabled_;
            guard.saved_d_tap_buf = d_tap_buf_;
            guard.saved_target_layers = dflash_cfg_.target_layer_ids;
            guard.saved_layer_tap_slots.resize(layers_.size());
            for (size_t l = 0; l < layers_.size(); ++l) {
                guard.saved_layer_tap_slots[l] = layers_[l].tap_slot;
                layers_[l].tap_slot = -1;
            }
            guard.swapped = true;

            drafter_enabled_ = true;
            d_tap_buf_ = guard.tmp_d_tap_buf;
            dflash_cfg_.target_layer_ids = eff_layers;
            for (int s = 0; s < n_taps; ++s) {
                layers_[static_cast<size_t>(eff_layers[static_cast<size_t>(s)])].tap_slot = s;
            }
        }

        // If `n_layers_ - 1` is not in `eff_layers`, fetch the 3 readout logits once for exact WideResidual h_last!
        float h_readout_w[3] = {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};
        if (last_layer_slot < 0 && d_readout_logit_ != nullptr) {
            float logits3[3] = {0.0f, 0.0f, 0.0f};
            OPTC_CK(cudaMemcpy(logits3, d_readout_logit_, 3 * sizeof(float), cudaMemcpyDeviceToHost));
            for (int s = 0; s < 3; ++s) {
                h_readout_w[s] = 1.0f / (1.0f + std::exp(-logits3[s]));
            }
        }
        auto f32_to_bf16 = [](float f) noexcept -> uint16_t {
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(float));
            if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
            const uint32_t lsb = (bits >> 16) & 1u;
            return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
        };

        std::vector<int32_t> pos_buf(static_cast<size_t>(eff_chunk));

        for (int off = 0; off < T; off += eff_chunk) {
            const int len = (std::min)(eff_chunk, T - off);
            for (int i = 0; i < len; ++i) pos_buf[static_cast<size_t>(i)] = cur_pos_ + i;
            OPTC_CK(cudaMemcpyAsync(d_tok_in_, token_ids.data() + off,
                                    static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            OPTC_CK(cudaMemcpyAsync(d_pos_ids_, pos_buf.data(),
                                    static_cast<size_t>(len) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
            forward_target(len, /*is_spec_verify=*/false, /*compute_all_logits=*/false,
                           /*capture_taps=*/true, st_main_, /*prefill_kv_len=*/cur_pos_ + len,
                           /*compute_logits=*/false);
            cur_pos_ += len;

            std::vector<int> chunk_anchors;
            for (int ai = 0; ai < n_anchors; ++ai) {
                const int ap = anchor_positions[static_cast<size_t>(ai)];
                if (ap >= off && ap < off + len) chunk_anchors.push_back(ai);
            }
            if (!chunk_anchors.empty()) {
                std::vector<float> streams_chunk;
                if (last_layer_slot < 0) {
                    streams_chunk.resize(chunk_anchors.size() * 3ULL * static_cast<size_t>(H_));
                }
                for (size_t ci = 0; ci < chunk_anchors.size(); ++ci) {
                    const int ai = chunk_anchors[ci];
                    const int r = anchor_positions[static_cast<size_t>(ai)] - off;
                    OPTC_CK(cudaMemcpyAsync(
                        res.anchor_taps_bf16.data() + static_cast<size_t>(ai) * static_cast<size_t>(n_taps) * static_cast<size_t>(H_),
                        d_tap_buf_ + static_cast<size_t>(r) * static_cast<size_t>(n_taps) * static_cast<size_t>(H_),
                        static_cast<size_t>(n_taps) * static_cast<size_t>(H_) * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, st_main_));
                    if (last_layer_slot < 0) {
                        OPTC_CK(cudaMemcpyAsync(
                            streams_chunk.data() + ci * 3ULL * static_cast<size_t>(H_),
                            d_streams_ + static_cast<size_t>(r) * 3ULL * static_cast<size_t>(H_),
                            3ULL * static_cast<size_t>(H_) * sizeof(float),
                            cudaMemcpyDeviceToHost, st_main_));
                    }
                }
                OPTC_CK(cudaStreamSynchronize(st_main_));
                for (size_t ci = 0; ci < chunk_anchors.size(); ++ci) {
                    const int ai = chunk_anchors[ci];
                    uint16_t* dst_h = res.anchor_hidden_bf16.data() + static_cast<size_t>(ai) * static_cast<size_t>(H_);
                    if (last_layer_slot >= 0) {
                        const uint16_t* last_tap = res.anchor_taps_bf16.data() +
                            (static_cast<size_t>(ai) * static_cast<size_t>(n_taps) + static_cast<size_t>(last_layer_slot)) * static_cast<size_t>(H_);
                        std::memcpy(dst_h, last_tap, static_cast<size_t>(H_) * sizeof(uint16_t));
                    } else {
                        const float* s0 = streams_chunk.data() + ci * 3ULL * static_cast<size_t>(H_);
                        const float* s1 = s0 + static_cast<size_t>(H_);
                        const float* s2 = s1 + static_cast<size_t>(H_);
                        for (int d = 0; d < H_; ++d) {
                            const float v = h_readout_w[0] * s0[d] + h_readout_w[1] * s1[d] + h_readout_w[2] * s2[d];
                            dst_h[d] = f32_to_bf16(v);
                        }
                    }
                }
            }
        }
        return res;
    }

private:
    // ========================================================================
    // Phase 4a Continuous Batching Helpers, Forward Pass, 11-Bucket CUDA Graphs
    // ========================================================================
    void clear_solo_promote_cancel() noexcept {
        solo_promote_requested_.store(false, std::memory_order_release);
        if (h_while_io_ != nullptr) {
            int32_t expected = kCancelPromoteToBatch;
            std::atomic_ref<int32_t>(h_while_io_->host_cancel)
                .compare_exchange_strong(expected, kCancelNone,
                                         std::memory_order_acq_rel, std::memory_order_relaxed);
        }
        if (h_spec_while_io_ != nullptr) {
            int32_t expected = kCancelPromoteToBatch;
            std::atomic_ref<int32_t>(h_spec_while_io_->host_cancel)
                .compare_exchange_strong(expected, kCancelNone,
                                         std::memory_order_acq_rel, std::memory_order_relaxed);
        }
    }

    bool any_batch_slot_active_locked() const noexcept {
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            if (batch_slots_[static_cast<size_t>(s)].active) return true;
        }
        return false;
    }

    size_t batch_vmm_committed_bytes() const noexcept {
        size_t tot = 0ULL;
        if (qsa_kv_pool_.is_valid())   tot += qsa_kv_pool_.stats().committed_bytes;
        if (state_slab_.is_valid())    tot += state_slab_.stats().committed_bytes;
        if (draft_kv_slab_.is_valid()) tot += draft_kv_slab_.stats().committed_bytes;
        tot += batch_spec_arena_bytes_;
        return tot;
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

    // Ensures `delta_pages` of QSA KV growth fits within the unified VRAM budget.
    // Counts BOTH active and cached prefix pages so CoW cache never hides physical VMM growth;
    // when growth would exceed the elastic dynamic budget, trims unused trailing slabs/KV and
    // evicts CoW prefix pages first so already-committed pages are reused before failing.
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

        // Reclaim unused trailing dynamic slabs and evict CoW prefix cache before committing new VMM pages.
        if (st_main_) {
            (void)cudaStreamSynchronize(st_main_);
        }
        if (state_slab_.is_valid()) {
            (void)state_slab_.trim_unused_tail();
        }
        if (draft_kv_slab_.is_valid()) {
            (void)draft_kv_slab_.trim_unused_tail();
        }
        qsa_kv_pool_.evict_all_prefix_cache();
        (void)qsa_kv_pool_.trim_unused_vmm_tail();
        recycle_all_cow_gdp_cache_locked();

        est_extra = compute_est_extra(new_commit_pages);
        if (new_commit_pages <= 0) return true;
        if (allow_evict_draft &&
            !check_unified_vram_headroom_locked(est_extra) &&
            (batch_spec_arena_bytes_ > 0ULL || (draft_kv_slab_.is_valid() && draft_kv_slab_.committed_bytes() > 0ULL))) {
            release_batch_spec_resources_locked();
        }
        return check_unified_vram_headroom_locked(est_extra);
    }

    bool solo_vmm_growth_guard_locked(size_t delta_bytes) {
        if (!batch_ready_ || batch_vram_budget_bytes_ == 0ULL || delta_bytes == 0ULL) return true;
        if (!any_batch_slot_active_locked()) {
            // 0 batch slots active: only evict/trim idle batch CoW caches when headroom actually needs it
            // (preserves warm batch CoW prefixes across short solo hops while still letting 512K/1M solo reclaim to 0 B!).
            if (!check_unified_vram_headroom_locked(delta_bytes) &&
                (batch_vmm_committed_bytes() > 0ULL || !batch_cow_gdp_cache_.empty())) {
                if (st_main_) {
                    (void)cudaStreamSynchronize(st_main_);
                }
                release_batch_spec_resources_locked();
                if (state_slab_.is_valid()) {
                    (void)state_slab_.trim_unused_tail();
                }
                if (qsa_kv_pool_.is_valid()) {
                    qsa_kv_pool_.evict_all_prefix_cache();
                    (void)qsa_kv_pool_.trim_unused_vmm_tail();
                }
                recycle_all_cow_gdp_cache_locked();
            }
            return true;
        }
        if (check_unified_vram_headroom_locked(delta_bytes)) return true;
        if (st_main_) {
            (void)cudaStreamSynchronize(st_main_);
        }
        if (state_slab_.is_valid()) {
            (void)state_slab_.trim_unused_tail();
        }
        if (draft_kv_slab_.is_valid()) {
            (void)draft_kv_slab_.trim_unused_tail();
        }
        if (qsa_kv_pool_.is_valid()) {
            qsa_kv_pool_.evict_all_prefix_cache();
            (void)qsa_kv_pool_.trim_unused_vmm_tail();
        }
        recycle_all_cow_gdp_cache_locked();
        if (!check_unified_vram_headroom_locked(delta_bytes)) {
            release_batch_spec_resources_locked();
        }
        return check_unified_vram_headroom_locked(delta_bytes);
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

    bool can_solo_promote_fit_locked(int32_t committed_pos) const noexcept {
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
        const auto st_p       = qsa_kv_pool_.stats();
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

    BatchCowGdpEntry* lookup_cow_gdp_entry_locked(uint64_t block_hash, int32_t seq_len) {
        auto it = batch_cow_gdp_cache_.find(block_hash);
        if (it == batch_cow_gdp_cache_.end()) return nullptr;
        if (it->second.seq_len != seq_len) return nullptr;
        it->second.lru_tick = ++batch_cow_gdp_tick_;
        return &it->second;
    }

    void note_cow_gdp_hit_locked(uint64_t block_hash) noexcept {
        auto it = batch_cow_gdp_cache_.find(block_hash);
        if (it == batch_cow_gdp_cache_.end()) return;
        ++it->second.hit_count;
        it->second.lru_tick = ++batch_cow_gdp_tick_;
    }

    void recycle_all_cow_gdp_cache_locked() noexcept {
        for (auto& kv : batch_cow_gdp_cache_) {
            kv.second.slab.sync_event();
            if (kv.second.slab.buf.ptr != nullptr &&
                kv.second.slab.buf.bytes == batch_slot_slab_bytes_) {
                batch_cow_pinned_pool_.push_back(std::move(kv.second.slab));
            }
        }
        batch_cow_gdp_cache_.clear();
        batch_cow_gdp_bytes_ = 0ULL;
    }

    void clear_cow_gdp_cache_and_pool_locked() noexcept {
        for (auto& kv : batch_cow_gdp_cache_) {
            kv.second.slab.reset();
        }
        batch_cow_gdp_cache_.clear();
        batch_cow_gdp_bytes_ = 0ULL;
        for (auto& s : batch_cow_pinned_pool_) {
            s.reset();
        }
        batch_cow_pinned_pool_.clear();
    }

    bool capture_cow_gdp_entry_locked(int32_t slot_id, uint64_t block_hash, int32_t seq_len) {
        if (n_gdp_layers_ <= 0 || batch_slot_slab_bytes_ == 0ULL || max_cow_gdp_bytes_ == 0ULL) return false;
        if (batch_slot_slab_bytes_ > max_cow_gdp_bytes_) return false;
        void* src_ptr = state_slab_.slot_ptr(slot_id);
        if (src_ptr == nullptr) return false;

        if (auto existing = batch_cow_gdp_cache_.find(block_hash); existing != batch_cow_gdp_cache_.end()) {
            if (existing->second.seq_len == seq_len &&
                existing->second.slab.buf.ptr != nullptr &&
                existing->second.slab.buf.bytes == batch_slot_slab_bytes_) {
                existing->second.lru_tick = ++batch_cow_gdp_tick_;
                return true;
            }
            existing->second.slab.sync_event();
            batch_cow_gdp_bytes_ -= std::min(batch_cow_gdp_bytes_, existing->second.slab.buf.bytes);
            if (existing->second.slab.buf.ptr != nullptr &&
                existing->second.slab.buf.bytes == batch_slot_slab_bytes_) {
                batch_cow_pinned_pool_.push_back(std::move(existing->second.slab));
            }
            batch_cow_gdp_cache_.erase(existing);
        }

        // Sync per-entry `cudaEvent_t` BEFORE recycling any evicted pinned host buffer (zero in-flight H2D/D2H UAF!).
        while (!batch_cow_gdp_cache_.empty() &&
               (batch_cow_gdp_bytes_ + batch_slot_slab_bytes_) > max_cow_gdp_bytes_) {
            auto lru_it = batch_cow_gdp_cache_.begin();
            for (auto it = batch_cow_gdp_cache_.begin(); it != batch_cow_gdp_cache_.end(); ++it) {
                const bool it_unhit  = (it->second.hit_count == 0u);
                const bool lru_unhit = (lru_it->second.hit_count == 0u);
                if (it_unhit != lru_unhit) {
                    if (it_unhit) lru_it = it;
                } else if (it->second.lru_tick < lru_it->second.lru_tick) {
                    lru_it = it;
                }
            }
            lru_it->second.slab.sync_event();
            batch_cow_gdp_bytes_ -= std::min(batch_cow_gdp_bytes_, lru_it->second.slab.buf.bytes);
            if (lru_it->second.slab.buf.ptr != nullptr &&
                lru_it->second.slab.buf.bytes == batch_slot_slab_bytes_) {
                batch_cow_pinned_pool_.push_back(std::move(lru_it->second.slab));
            }
            batch_cow_gdp_cache_.erase(lru_it);
        }

        BatchCowGdpEntry ent;
        ent.block_hash = block_hash;
        ent.seq_len    = seq_len;
        ent.lru_tick   = ++batch_cow_gdp_tick_;
        while (!batch_cow_pinned_pool_.empty()) {
            PinnedCowSlab cand = std::move(batch_cow_pinned_pool_.back());
            batch_cow_pinned_pool_.pop_back();
            if (cand.buf.ptr != nullptr && cand.buf.bytes == batch_slot_slab_bytes_ && cand.ev != nullptr) {
                cand.sync_event();
                ent.slab = std::move(cand);
                break;
            }
        }
        if (ent.slab.buf.ptr == nullptr) {
            if (!ent.slab.init(batch_slot_slab_bytes_)) {
                return false;
            }
        }

        const cudaError_t ce = cudaMemcpyAsync(
            ent.slab.buf.ptr, src_ptr, batch_slot_slab_bytes_, cudaMemcpyDeviceToHost, st_main_);
        if (ce != cudaSuccess) {
            batch_cow_pinned_pool_.push_back(std::move(ent.slab));
            (void)cudaGetLastError();
            return false;
        }
        OPTC_CK(cudaEventRecord(ent.slab.ev, st_main_));
        batch_cow_gdp_bytes_ += ent.slab.buf.bytes;
        batch_cow_gdp_cache_[block_hash] = std::move(ent);
        return true;
    }

    void release_batch_slot_locked(int32_t slot_id) {
        auto& sl = batch_slots_[static_cast<size_t>(slot_id)];
        if (!sl.active) return;
        release_slot_draft_kv_slab_locked(slot_id);
        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
            qsa_kv_pool_.release_slot_pages(slot_id, sl.lease_id, /*keep_cow_prefix=*/true);
            (void)qsa_kv_pool_.sync_slot_block_table_to_device(slot_id, st_main_);
        }
        if (state_slab_.is_valid()) {
            state_slab_.release_slot(slot_id);
            state_slab_ptrs_dirty_ = true;
        }
        sl.reset();
        if (slot_id == 0) {
            live_valid_ = false;
            live_tokens_.clear();
            inplace_prefix_.valid = false;
            inplace_prefix_.tokens.clear();
            live_has_logits_ = false;
            live_has_next_tok_ = false;
        }
        if (!any_batch_slot_active_locked()) {
            if (st_main_) {
                OPTC_CK(cudaStreamSynchronize(st_main_));
            }
            release_batch_spec_resources_locked();
            if (state_slab_.is_valid()) {
                (void)state_slab_.trim_unused_tail();
            }
            if (qsa_kv_pool_.is_valid()) {
                (void)qsa_kv_pool_.trim_unused_vmm_tail();
            }
        } else {
            const bool trim_slab  = state_slab_.is_valid() && state_slab_.has_trimmable_tail();
            const bool trim_kv    = qsa_kv_pool_.is_valid() && qsa_kv_pool_.has_trimmable_vmm_tail();
            const bool trim_draft = draft_kv_slab_.is_valid() && draft_kv_slab_.has_trimmable_tail();
            if (trim_slab || trim_kv || trim_draft) {
                if (st_main_) {
                    OPTC_CK(cudaStreamSynchronize(st_main_));
                }
                if (trim_slab)  (void)state_slab_.trim_unused_tail();
                if (trim_kv)    (void)qsa_kv_pool_.trim_unused_vmm_tail();
                if (trim_draft) (void)draft_kv_slab_.trim_unused_tail();
            }
        }
    }

    void init_batch_scratch_locked() {
        if (batch_scratch_initialized_) return;
        OPTC_CK(cudaMalloc(&d_batch_step_desc_, sizeof(nemo_batch::NemoBatchStepDescDevice)));
        OPTC_CK(cudaHostAlloc(
            reinterpret_cast<void**>(&h_batch_step_desc_pinned_),
            sizeof(nemo_batch::NemoBatchStepDescDevice), cudaHostAllocDefault));
        OPTC_CK(cudaMalloc(&d_batch_sp_,
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(nemo_batch::NemoBatchSampleParamsDevice)));
        OPTC_CK(cudaHostAlloc(
            reinterpret_cast<void**>(&h_batch_sp_pinned_),
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(nemo_batch::NemoBatchSampleParamsDevice),
            cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(
            reinterpret_cast<void**>(&h_batch_tok_in_pinned_),
            static_cast<size_t>(nemo_batch::kNemoBatchMaxTokBudget) * sizeof(int32_t),
            cudaHostAllocDefault));
        OPTC_CK(cudaHostAlloc(
            reinterpret_cast<void**>(&h_batch_out_tok_mapped_),
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(int32_t),
            cudaHostAllocMapped));
        OPTC_CK(cudaHostGetDevicePointer(&d_batch_out_tok_mapped_, h_batch_out_tok_mapped_, 0));

        // Fixed-address CSR penalty buffers (capacity 65,536 entries = 512 KiB for CUDA Graph safety!)
        const size_t pen_entries_bytes =
            static_cast<size_t>(nemo_batch::kNemoBatchGraphPenEntriesCap) * sizeof(nemo_batch::NemoBatchPenaltyEntry);
        OPTC_CK(cudaMalloc(&d_batch_pen_entries_, pen_entries_bytes));
        OPTC_CK(cudaHostAlloc(
            reinterpret_cast<void**>(&h_batch_pen_entries_pinned_), pen_entries_bytes, cudaHostAllocDefault));
        OPTC_CK(cudaMalloc(&d_batch_pen_row_offsets_,
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots + 1) * sizeof(int32_t)));
        OPTC_CK(cudaHostAlloc(
            reinterpret_cast<void**>(&h_batch_pen_row_offsets_pinned_),
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots + 1) * sizeof(int32_t), cudaHostAllocDefault));
        OPTC_CK(cudaMalloc(&d_batch_pen_use_pen_,
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(int32_t)));
        OPTC_CK(cudaHostAlloc(
            reinterpret_cast<void**>(&h_batch_pen_use_pen_pinned_),
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(int32_t), cudaHostAllocDefault));
        OPTC_CK(cudaMalloc(&d_batch_pen_overflow_flags_,
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(int32_t)));
        OPTC_CK(cudaHostAlloc(
            reinterpret_cast<void**>(&h_batch_pen_overflow_flags_pinned_),
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(int32_t), cudaHostAllocDefault));

        OPTC_CK(cudaMemset(d_batch_pen_row_offsets_, 0,
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots + 1) * sizeof(int32_t)));
        OPTC_CK(cudaMemset(d_batch_pen_use_pen_, 0,
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(int32_t)));
        OPTC_CK(cudaMemset(d_batch_pen_overflow_flags_, 0,
            static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(int32_t)));
        batch_pen_device_zeroed_   = true;
        batch_scratch_initialized_ = true;

        // Track D3b (`A7-v2`): Lazily allocate shared multi-request Cold-KV pool ONLY when batching activates
        // (0 B VRAM overhead at boot and during c=1 solo 1M/2M!)
        if (cold_kv_enabled_ && n_qsa_layers_ > 0 && !batch_cold_kv_ && batch_cold_blks_per_slot_ > 0) {
            const int total_blks = std::max(64, batch_max_slots_configured_ * batch_cold_blks_per_slot_);
            const int batch_hot  = std::min(total_blks, (cfg_.cold_kv_hot_blocks > 0) ? cfg_.cold_kv_hot_blocks : 16384);
            const auto t3_params = make_cold_kv_tier3_params();
            size_t bvram = 0, bhost = 0;
            batch_cold_kv_.reset(nemo_launch::create_cold_kv_v2(
                n_qsa_layers_, (kv_mode_ == KvMode::K4V4),
                total_blks, batch_hot, batch_max_slots_configured_, idx_budget_,
                /*io_depth=*/256, kv_retrieve_stride_, /*max_scatter_T=*/T_max_,
                &bvram, &bhost, &t3_params));
            std::vector<int32_t> h_bases(static_cast<size_t>(batch_max_slots_configured_), 0);
            for (int s = 0; s < batch_max_slots_configured_; ++s) {
                h_bases[static_cast<size_t>(s)] = s * batch_cold_blks_per_slot_;
            }
            OPTC_CK(cudaMemcpy(
                nemo_launch::cold_kv_v2_req_bases(batch_cold_kv_.get()),
                h_bases.data(), h_bases.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
    }

    void destroy_batch_scratch_locked() noexcept {
        if (d_batch_step_desc_)            { cudaFree(d_batch_step_desc_);            d_batch_step_desc_ = nullptr; }
        if (h_batch_step_desc_pinned_)     { cudaFreeHost(h_batch_step_desc_pinned_); h_batch_step_desc_pinned_ = nullptr; }
        if (d_batch_sp_)                   { cudaFree(d_batch_sp_);                   d_batch_sp_ = nullptr; }
        if (h_batch_sp_pinned_)            { cudaFreeHost(h_batch_sp_pinned_);        h_batch_sp_pinned_ = nullptr; }
        if (h_batch_tok_in_pinned_)        { cudaFreeHost(h_batch_tok_in_pinned_);    h_batch_tok_in_pinned_ = nullptr; }
        if (h_batch_out_tok_mapped_)       { cudaFreeHost(h_batch_out_tok_mapped_);   h_batch_out_tok_mapped_ = nullptr; d_batch_out_tok_mapped_ = nullptr; }
        if (d_batch_pen_entries_)          { cudaFree(d_batch_pen_entries_);          d_batch_pen_entries_ = nullptr; }
        if (h_batch_pen_entries_pinned_)   { cudaFreeHost(h_batch_pen_entries_pinned_); h_batch_pen_entries_pinned_ = nullptr; }
        if (d_batch_pen_overflow_)         { cudaFree(d_batch_pen_overflow_);         d_batch_pen_overflow_ = nullptr; d_batch_pen_overflow_cap_ = 0; }
        if (d_batch_pen_row_offsets_)      { cudaFree(d_batch_pen_row_offsets_);      d_batch_pen_row_offsets_ = nullptr; }
        if (h_batch_pen_row_offsets_pinned_) { cudaFreeHost(h_batch_pen_row_offsets_pinned_); h_batch_pen_row_offsets_pinned_ = nullptr; }
        if (d_batch_pen_use_pen_)          { cudaFree(d_batch_pen_use_pen_);          d_batch_pen_use_pen_ = nullptr; }
        if (h_batch_pen_use_pen_pinned_)   { cudaFreeHost(h_batch_pen_use_pen_pinned_); h_batch_pen_use_pen_pinned_ = nullptr; }
        if (d_batch_pen_overflow_flags_)   { cudaFree(d_batch_pen_overflow_flags_);   d_batch_pen_overflow_flags_ = nullptr; }
        if (h_batch_pen_overflow_flags_pinned_) { cudaFreeHost(h_batch_pen_overflow_flags_pinned_); h_batch_pen_overflow_flags_pinned_ = nullptr; }
        if (d_solo_qsa_layer_srcs_)        { cudaFree(d_solo_qsa_layer_srcs_);        d_solo_qsa_layer_srcs_ = nullptr; d_solo_qsa_layer_srcs_cap_ = 0; }
        batch_pen_device_zeroed_   = false;
        batch_scratch_initialized_ = false;
    }

    // Track D5: Lazy GPU top-K logprobs scratch (0 B VRAM & 0 B pinned RAM when `logprobs == false`)
    static constexpr int kLogprobsMaxRows = 64;

    void init_logprobs_scratch_locked() {
        if (lp_scratch_initialized_) return;
        try {
            OPTC_CK(cudaMalloc(&d_lp_out_, static_cast<size_t>(kLogprobsMaxRows) * sizeof(GpuTokenLogprobPod)));
            OPTC_CK(cudaHostAlloc(
                reinterpret_cast<void**>(&h_lp_out_pinned_),
                static_cast<size_t>(kLogprobsMaxRows) * sizeof(GpuTokenLogprobPod),
                cudaHostAllocDefault));
            OPTC_CK(cudaMalloc(&d_lp_row_idx_, static_cast<size_t>(kLogprobsMaxRows) * sizeof(int32_t)));
            OPTC_CK(cudaHostAlloc(
                reinterpret_cast<void**>(&h_lp_row_idx_),
                static_cast<size_t>(kLogprobsMaxRows) * sizeof(int32_t),
                cudaHostAllocDefault));
            OPTC_CK(cudaMalloc(&d_lp_chosen_, static_cast<size_t>(kLogprobsMaxRows) * sizeof(int32_t)));
            OPTC_CK(cudaHostAlloc(
                reinterpret_cast<void**>(&h_lp_chosen_),
                static_cast<size_t>(kLogprobsMaxRows) * sizeof(int32_t),
                cudaHostAllocDefault));
            // Double capacity: [0..63] unpenalized rows, [64..127] penalized stashed rows
            OPTC_CK(cudaMalloc(&d_lp_top_ks_, static_cast<size_t>(kLogprobsMaxRows * 2) * sizeof(int32_t)));
            OPTC_CK(cudaHostAlloc(
                reinterpret_cast<void**>(&h_lp_top_ks_),
                static_cast<size_t>(kLogprobsMaxRows * 2) * sizeof(int32_t),
                cudaHostAllocDefault));
            lp_scratch_initialized_ = true;
        } catch (...) {
            destroy_logprobs_scratch_locked();
            throw;
        }
    }

    void ensure_lp_raw_logits_stash_locked(int need_rows) {
        if (need_rows <= 0) return;
        const int clamped = std::min(need_rows, kLogprobsMaxRows);
        if (d_lp_raw_logits_ != nullptr && lp_raw_logits_rows_ >= clamped) return;
        if (d_lp_raw_logits_ != nullptr) {
            if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
            OPTC_CK(cudaFree(d_lp_raw_logits_));
            d_lp_raw_logits_    = nullptr;
            lp_raw_logits_rows_ = 0;
        }
        OPTC_CK(cudaMalloc(&d_lp_raw_logits_, static_cast<size_t>(clamped) * static_cast<size_t>(V_) * sizeof(float)));
        lp_raw_logits_rows_ = clamped;
    }

    void destroy_logprobs_scratch_locked() noexcept {
        if (d_lp_out_)        { cudaFree(d_lp_out_);        d_lp_out_ = nullptr; }
        if (h_lp_out_pinned_) { cudaFreeHost(h_lp_out_pinned_); h_lp_out_pinned_ = nullptr; }
        if (d_lp_row_idx_)    { cudaFree(d_lp_row_idx_);    d_lp_row_idx_ = nullptr; }
        if (h_lp_row_idx_)    { cudaFreeHost(h_lp_row_idx_); h_lp_row_idx_ = nullptr; }
        if (d_lp_chosen_)     { cudaFree(d_lp_chosen_);     d_lp_chosen_ = nullptr; }
        if (h_lp_chosen_)     { cudaFreeHost(h_lp_chosen_); h_lp_chosen_ = nullptr; }
        if (d_lp_top_ks_)     { cudaFree(d_lp_top_ks_);     d_lp_top_ks_ = nullptr; }
        if (h_lp_top_ks_)     { cudaFreeHost(h_lp_top_ks_); h_lp_top_ks_ = nullptr; }
        if (d_lp_raw_logits_) { cudaFree(d_lp_raw_logits_); d_lp_raw_logits_ = nullptr; lp_raw_logits_rows_ = 0; }
        lp_scratch_initialized_ = false;
    }

    GpuTokenLogprobPod extract_single_row_logprob_locked(const float* logits_row, int32_t chosen_id, int top_k) {
        init_logprobs_scratch_locked();
        h_lp_chosen_[0] = chosen_id;
        OPTC_CK(cudaMemcpyAsync(d_lp_chosen_, h_lp_chosen_, sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        nemo_launch::launch_nemo_gpu_top_logprobs(
            logits_row, nullptr, d_lp_chosen_, nullptr, d_lp_out_,
            /*n_rows=*/1, V_, static_cast<size_t>(V_), top_k, st_main_);
        OPTC_CK(cudaMemcpyAsync(
            h_lp_out_pinned_, d_lp_out_, sizeof(GpuTokenLogprobPod),
            cudaMemcpyDeviceToHost, st_main_));
        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        wddm_safe_wait_event(ev_done_);
        return h_lp_out_pinned_[0];
    }

    struct BatchLogprobStashPlan {
        int     n_stash = 0;
        int32_t src_rows[kLogprobsMaxRows]{};
        int32_t row_to_stash[kLogprobsMaxRows]{};
        bool    row_mutated[kLogprobsMaxRows]{};
        int     n_unpen_lp = 0;
        int     n_pen_lp   = 0;
        bool    any_lp     = false;
    };

    BatchLogprobStashPlan build_batch_lp_plan(
        int n_emit,
        const int32_t* h_lp_top_ks,
        const int32_t* emit_slot_ids,
        const nemo_batch::NemoBatchSampleParamsDevice* h_sp,
        const int32_t* h_pen_row_offsets,
        const int32_t* h_pen_use_pen,
        const int32_t* h_pen_overflow
    ) const noexcept {
        BatchLogprobStashPlan p{};
        if (h_lp_top_ks == nullptr || n_emit <= 0) return p;
        const int lim = std::min(n_emit, kLogprobsMaxRows);
        for (int e = 0; e < lim; ++e) {
            p.row_to_stash[e] = 0;
            p.row_mutated[e]  = false;
            if (h_lp_top_ks[e] < 0) continue;
            p.any_lp = true;
            const bool mutated =
                (emit_slot_ids != nullptr && emit_slot_ids[e] >= 0) &&
                (h_pen_use_pen != nullptr && h_pen_use_pen[e] != 0) &&
                (h_pen_overflow == nullptr || h_pen_overflow[e] == 0) &&
                (h_pen_row_offsets != nullptr && h_pen_row_offsets[e + 1] > h_pen_row_offsets[e]) &&
                (h_sp != nullptr && h_sp[e].temperature > 0.0f && h_sp[e].top_k > 1) &&
                ((h_sp[e].repetition_penalty != 1.0f && h_sp[e].repetition_penalty > 0.0f) ||
                 h_sp[e].presence_penalty != 0.0f || h_sp[e].frequency_penalty != 0.0f);
            if (mutated) {
                p.row_mutated[e]          = true;
                p.row_to_stash[e]         = p.n_stash;
                p.src_rows[p.n_stash++]   = e;
                p.n_pen_lp               += 1;
            } else {
                p.n_unpen_lp             += 1;
            }
        }
        return p;
    }

    void enqueue_batch_logprobs_extract_locked(
        int n_emit,
        const int32_t* h_lp_top_ks,
        const BatchLogprobStashPlan& lp_plan,
        cudaStream_t stream
    ) {
        if (!lp_plan.any_lp || n_emit <= 0 || h_lp_top_ks == nullptr) return;
        const int lim = std::min(n_emit, kLogprobsMaxRows);
        if (lp_plan.n_unpen_lp > 0) {
            for (int e = 0; e < lim; ++e) {
                h_lp_top_ks_[e] = (!lp_plan.row_mutated[e] && h_lp_top_ks[e] >= 0) ? h_lp_top_ks[e] : -1;
            }
            OPTC_CK(cudaMemcpyAsync(
                d_lp_top_ks_, h_lp_top_ks_,
                static_cast<size_t>(lim) * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream));
            nemo_launch::launch_nemo_gpu_top_logprobs(
                d_logits_, nullptr, d_out_tok_, d_lp_top_ks_, d_lp_out_,
                lim, V_, static_cast<size_t>(V_), 0, stream);
        }
        if (lp_plan.n_pen_lp > 0) {
            int32_t* h_pen_ks = h_lp_top_ks_ + kLogprobsMaxRows;
            int32_t* d_pen_ks = d_lp_top_ks_ + kLogprobsMaxRows;
            for (int e = 0; e < lim; ++e) {
                h_pen_ks[e]     = (lp_plan.row_mutated[e] && h_lp_top_ks[e] >= 0) ? h_lp_top_ks[e] : -1;
                h_lp_row_idx_[e]= lp_plan.row_mutated[e] ? lp_plan.row_to_stash[e] : 0;
            }
            OPTC_CK(cudaMemcpyAsync(
                d_pen_ks, h_pen_ks,
                static_cast<size_t>(lim) * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream));
            OPTC_CK(cudaMemcpyAsync(
                d_lp_row_idx_, h_lp_row_idx_,
                static_cast<size_t>(lim) * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream));
            nemo_launch::launch_nemo_gpu_top_logprobs(
                d_lp_raw_logits_, d_lp_row_idx_, d_out_tok_, d_pen_ks, d_lp_out_,
                lim, V_, static_cast<size_t>(V_), 0, stream);
        }
        OPTC_CK(cudaMemcpyAsync(
            h_lp_out_pinned_, d_lp_out_,
            static_cast<size_t>(lim) * sizeof(GpuTokenLogprobPod),
            cudaMemcpyDeviceToHost, stream));
    }

    void destroy_batch_spec_graphs() noexcept {
        for (auto& kv : batch_draft_graphs_) {
            if (kv.second != nullptr) {
                cudaGraphExecDestroy(kv.second);
            }
        }
        batch_draft_graphs_.clear();
        for (auto& kv : batch_spec_verify_graphs_) {
            if (kv.second != nullptr) {
                cudaGraphExecDestroy(kv.second);
            }
        }
        batch_spec_verify_graphs_.clear();
        batch_graph_spec_arena_      = nullptr;
        batch_graph_draft_slab_ptrs_ = nullptr;
        batch_graph_spec_logits_     = nullptr;
    }

    void destroy_batch_graphs() noexcept {
        for (int b = 0; b < nemo_batch::kNemoBatchNumBuckets; ++b) {
            if (batch_decode_graphs_[b].exec) {
                cudaGraphExecDestroy(batch_decode_graphs_[b].exec);
                batch_decode_graphs_[b].exec = nullptr;
            }
        }
        destroy_batch_spec_graphs();
        batch_graph_kv_pool_base_ = nullptr;
        batch_graph_block_tables_ = nullptr;
        batch_graph_max_slots_    = 0;
        batch_graph_bt_stride_    = 0;
        batch_graph_slab_ptrs_    = nullptr;
        batch_graph_cold_kv_      = nullptr;
    }

    static int batch_bucket_index(int B) noexcept {
        for (int i = 0; i < nemo_batch::kNemoBatchNumBuckets; ++i) {
            if (nemo_batch::kNemoBatchBuckets[i] == B) return i;
        }
        return -1;
    }

    void pack_sparse_penalties_to_host(
        const int32_t* emit_slot_ids,
        int n_emit,
        std::vector<nemo_batch::NemoBatchPenaltyEntry>& out_entries,
        std::array<int32_t, nemo_batch::kNemoBatchMaxSlots + 1>& out_offsets,
        std::array<int32_t, nemo_batch::kNemoBatchMaxSlots>& out_use_pen,
        std::array<int32_t, nemo_batch::kNemoBatchMaxSlots>& out_overflow
    ) const {
        out_entries.clear();
        out_offsets.fill(0);
        out_use_pen.fill(0);
        out_overflow.fill(0);
        for (int e = 0; e < n_emit; ++e) {
            out_offsets[static_cast<size_t>(e)] = static_cast<int32_t>(out_entries.size());
            const int32_t sid = emit_slot_ids[e];
            if (sid < 0 || sid >= batch_max_slots_configured_) continue;
            const auto& sl = batch_slots_[static_cast<size_t>(sid)];
            if (!sl.active || !sl.use_pen) continue;
            if (sl.sample_params.temperature <= 0.0f || sl.sample_params.top_k <= 1) continue;
            if (sl.pen_overflow) {
                out_overflow[static_cast<size_t>(e)] = 1;
                continue;
            }
            if (sl.pen_counts.empty()) continue;
            size_t added = 0;
            for (const auto& kv : sl.pen_counts) {
                if (kv.second <= 0) continue;
                nemo_batch::NemoBatchPenaltyEntry ent{};
                ent.token_id = kv.first;
                ent.count    = kv.second;
                out_entries.push_back(ent);
                ++added;
            }
            out_use_pen[static_cast<size_t>(e)] = (added > 0) ? 1 : 0;
        }
        out_offsets[static_cast<size_t>(n_emit)] = static_cast<int32_t>(out_entries.size());
    }

    // Uploads sparse CSR penalty descriptors to device; returns true if `n_entries > kNemoBatchGraphPenEntriesCap`
    // (requiring eager fallback instead of CUDA Graph replay).
    bool upload_batch_sparse_penalties_locked(
        int n_emit,
        const nemo_batch::NemoBatchPenaltyEntry* h_entries,
        size_t n_entries,
        const int32_t* h_row_offsets,
        const int32_t* h_use_pen,
        const int32_t* h_overflow,
        nemo_batch::NemoBatchPenaltyCsrDesc& out_csr
    ) {
        bool any_pen = false;
        bool any_ovf = false;
        for (int e = 0; e < n_emit; ++e) {
            if (h_use_pen && h_use_pen[e] != 0) any_pen = true;
            if (h_overflow && h_overflow[e] != 0) any_ovf = true;
        }

        if (!any_pen && !any_ovf) {
            if (!batch_pen_device_zeroed_) {
                OPTC_CK(cudaMemsetAsync(d_batch_pen_use_pen_, 0,
                    static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(int32_t), st_main_));
                OPTC_CK(cudaMemsetAsync(d_batch_pen_overflow_flags_, 0,
                    static_cast<size_t>(nemo_batch::kNemoBatchMaxSlots) * sizeof(int32_t), st_main_));
                batch_pen_device_zeroed_ = true;
            }
            out_csr.entries     = d_batch_pen_entries_;
            out_csr.row_offsets = d_batch_pen_row_offsets_;
            out_csr.use_pen     = d_batch_pen_use_pen_;
            out_csr.overflow    = d_batch_pen_overflow_flags_;
            return false;
        }

        batch_pen_device_zeroed_ = false;
        std::memcpy(h_batch_pen_row_offsets_pinned_, h_row_offsets,
                    static_cast<size_t>(n_emit + 1) * sizeof(int32_t));
        std::memcpy(h_batch_pen_use_pen_pinned_, h_use_pen,
                    static_cast<size_t>(n_emit) * sizeof(int32_t));
        std::memcpy(h_batch_pen_overflow_flags_pinned_, h_overflow,
                    static_cast<size_t>(n_emit) * sizeof(int32_t));

        OPTC_CK(cudaMemcpyAsync(
            d_batch_pen_row_offsets_, h_batch_pen_row_offsets_pinned_,
            static_cast<size_t>(n_emit + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(
            d_batch_pen_use_pen_, h_batch_pen_use_pen_pinned_,
            static_cast<size_t>(n_emit) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(
            d_batch_pen_overflow_flags_, h_batch_pen_overflow_flags_pinned_,
            static_cast<size_t>(n_emit) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));

        bool exceeds_graph_cap = false;
        const nemo_batch::NemoBatchPenaltyEntry* d_entries_ptr = d_batch_pen_entries_;
        if (n_entries > 0 && h_entries != nullptr) {
            if (n_entries <= static_cast<size_t>(nemo_batch::kNemoBatchGraphPenEntriesCap)) {
                std::memcpy(h_batch_pen_entries_pinned_, h_entries,
                            n_entries * sizeof(nemo_batch::NemoBatchPenaltyEntry));
                OPTC_CK(cudaMemcpyAsync(
                    d_batch_pen_entries_, h_batch_pen_entries_pinned_,
                    n_entries * sizeof(nemo_batch::NemoBatchPenaltyEntry),
                    cudaMemcpyHostToDevice, st_main_));
            } else {
                exceeds_graph_cap = true;
                if (n_entries > d_batch_pen_overflow_cap_) {
                    const size_t old_cap = d_batch_pen_overflow_cap_;
                    if (d_batch_pen_overflow_) {
                        OPTC_CK(cudaStreamSynchronize(st_main_));
                        OPTC_CK(cudaFree(d_batch_pen_overflow_));
                        d_batch_pen_overflow_ = nullptr;
                        d_batch_pen_overflow_cap_ = 0;
                    }
                    const size_t new_cap = std::max(n_entries, old_cap * 2ULL);
                    OPTC_CK(cudaMalloc(&d_batch_pen_overflow_,
                                       new_cap * sizeof(nemo_batch::NemoBatchPenaltyEntry)));
                    d_batch_pen_overflow_cap_ = new_cap;
                }
                OPTC_CK(cudaMemcpyAsync(
                    d_batch_pen_overflow_, h_entries,
                    n_entries * sizeof(nemo_batch::NemoBatchPenaltyEntry),
                    cudaMemcpyHostToDevice, st_main_));
                d_entries_ptr = d_batch_pen_overflow_;
            }
        }

        out_csr.entries     = d_entries_ptr;
        out_csr.row_offsets = d_batch_pen_row_offsets_;
        out_csr.use_pen     = d_batch_pen_use_pen_;
        out_csr.overflow    = d_batch_pen_overflow_flags_;
        return exceeds_graph_cap;
    }

    // Batched 40L NemoChonk Trunk (`is_decode=true`: 11-bucket CUDA-Graph safe; `is_decode=false`: eager varlen prefill)
    // Preserves 2-stream Shortcut-MoE overlap + async DSA stream + exact solo WideResidual/EXL3 numerics!
    // When `spec_read_only=true`: runs read-only GDP varlen caching into `batch_gdp_commit_cache_`,
    // Split-KV QSA decode (`R_total <= 32`), optional BF16 tap capture into `d_batch_tap_buf_`,
    // and routes `n_emit > logits_rows_` through lazy `d_batch_spec_logits_`.
    void forward_target_batch(
        int R_total,
        int n_seqs,
        int n_emit,
        bool is_decode,
        int max_pos_in_step,
        const nemo_batch::NemoBatchKvPoolDesc& kv_desc,
        const nemo_batch::NemoBatchPenaltyCsrDesc& pen_csr,
        int32_t* out_tokens_mapped,
        cudaStream_t stream,
        bool spec_read_only = false,
        bool capture_taps = false,
        const BatchLogprobStashPlan* lp_stash = nullptr,
        const FsmGpuMaskBuffer::BatchUpload* fsm_mask = nullptr,
        bool defer_mask_and_sample = false
    ) {
        using namespace nemo_launch;
        using namespace nemo_batch;

        const bool use_taps   = capture_taps && drafter_enabled_ && (d_batch_tap_buf_ != nullptr);
        const int  n_taps     = use_taps ? static_cast<int>(dflash_cfg_.target_layer_ids.size()) : 0;
        const NemoTapMode tap_mode = optc_nemo_tap_mode();
        const bool use_batched_proj = !has_mxfp4_weights_ && !has_non_exl3_weights_ &&
            optc_nemo_batched_proj() && (R_total <= 16 || optc_nemo_batched_proj_prefill());
        const int  m2s_bit = (R_total == 1) ? 1 : (R_total <= 8 ? 2 : (R_total <= 16 ? 4 : 8));
        const bool use_moe_2stream = (n_moe_layers_ > 0) && ((optc_nemo_moe_2stream_mask() & m2s_bit) != 0);
        const bool use_async_dsa   = ((optc_nemo_async_dsa_mask() & m2s_bit) != 0);

        const int32_t* d_row_slot_ids     = d_batch_step_desc_->row_slot_ids;
        const int32_t* d_row_pos_ids      = d_batch_step_desc_->row_pos_ids;
        const int32_t* d_seq_slot_ids     = d_batch_step_desc_->seq_slot_ids;
        const int32_t* d_seq_row_offsets  = d_batch_step_desc_->seq_row_offsets;
        const int32_t* d_seq_row_lens     = d_batch_step_desc_->seq_row_lens;
        const int32_t* d_emit_row_indices = d_batch_step_desc_->emit_row_indices;
        const int32_t* d_emit_slot_ids    = d_batch_step_desc_->emit_slot_ids;
        const int32_t* d_emit_pos_ids     = d_batch_step_desc_->emit_pos_ids;
        const int max_slots_eff           = batch_max_slots_configured_;

        // 0) Wide Residual ExpandStreams: broadcast BF16 embed_tokens[tok] -> [R_total, 3, H] FP32
        if (vb1_embed_) {
            nemo_launch::launch_vb1_embed_expand_3stream(vb1_embed_.get(), d_tok_in_, d_streams_, R_total, stream);
        } else {
            launch_embed_expand_3stream(d_embed_w_, d_tok_in_, d_streams_, R_total, H_, V_, stream);
        }

        // 0b) Layer-0 Pre-Attention Read (+ Shortcut-MoE Dual Read if Layer 0 is MoE)
        if (n_layers_ > 0) {
            const NemoChonkLayerW& L0 = layers_[0];
            if (L0.ffn == FfnKind::MOE) {
                wide_residual_dual_read_rmsnorm(
                    d_streams_,
                    L0.attn_read_logit, L0.attn_norm_w, d_x_norm_,
                    L0.shortcut_moe_read_logit, L0.shortcut_moe_pre_norm_w, d_alt_resid_,
                    R_total, H_, rms_norm_eps_, stream);
            } else {
                wide_residual_read_rmsnorm(
                    d_streams_, L0.attn_read_logit, L0.attn_norm_w, d_x_norm_, R_total, H_, rms_norm_eps_, stream);
            }
        }

        // Effective max KV length for DSA row-tiled scoring
        int eff_max_kv = is_decode
            ? std::min(max_ctx_, (batch_caps_.context_pool_tokens > 0 ? batch_caps_.context_pool_tokens : max_ctx_))
            : std::min(max_ctx_, max_pos_in_step + 1);
        const bool need_dsa_score = (n_qsa_layers_ > 0) && (eff_max_kv > idx_budget_) && (dsa_score_buf_floats_ > 0ULL);
        int dsa_score_stride = eff_max_kv;
        int dsa_tile_rows    = R_total;
        if (need_dsa_score) {
            const int stride_even = (eff_max_kv + 1) & ~1;
            dsa_score_stride = (static_cast<size_t>(stride_even) <= dsa_score_buf_floats_) ? stride_even : eff_max_kv;
            int fit = static_cast<int>(dsa_score_buf_floats_ / static_cast<size_t>(std::max(1, dsa_score_stride)));
            if (fit >= 32) fit &= ~31;
            dsa_tile_rows = std::max(1, std::min(R_total, fit));
        }
        const float idx_scale  = 1.0f / std::sqrt(static_cast<float>(idx_h_ * idx_d_));
        const float attn_scale = 0.0625f; // 256^-0.5
        const int   qsa_splits = nemo_batch_qsa_decode_splits(R_total);
        const bool  use_batch_stride = is_decode && !spec_read_only && (kv_retrieve_stride_ > 1) &&
                                       (R_total <= stride_topk_cap_) && (d_dsa_topk_prev_ != nullptr) &&
                                       (d_batch_stride_step_ != nullptr);
        const bool  use_batch_cold = cold_kv_enabled_ && (batch_cold_kv_ != nullptr) && (batch_cold_blks_per_slot_ > 0);
        if (use_batch_stride) {
            launch_nemo_batch_stride_record_prev_pos(
                d_row_slot_ids, d_row_pos_ids, d_batch_stride_step_, d_batch_stride_prev_pos_,
                R_total, max_slots_eff, kv_retrieve_stride_, stream);
        }

        // 1) 40-Layer Hybrid Trunk (identical EXL3/WideResidual/2-stream MoE math as solo!)
        if (n_gdp_layers_ > 0 && gdp_sub_cap_ > 0 && R_total > gdp_sub_cap_) {
            throw std::runtime_error(
                "NemoChonkRunner::forward_target_batch: R_total (" + std::to_string(R_total) +
                ") exceeds GDP phase scratch capacity gdp_sub_cap_ (" + std::to_string(gdp_sub_cap_) + ")");
        }
        for (int l = 0; l < n_layers_; ++l) {
            const NemoChonkLayerW& L = layers_[static_cast<size_t>(l)];

            // 1a) Fork `st_moe_` for Shortcut Routed-MoE || Mixer + Shared FFN
            // Allow register-direct INT8-TC EXL3 micro-tile MoE on batched-spec verify when `R_total >= 24` (`max_slots >= 240`).
            const bool allow_batch_i8reg = (is_decode && !spec_read_only) || (spec_read_only && R_total >= 24);
            if (L.ffn == FfnKind::MOE && use_moe_2stream) {
                OPTC_CK(cudaEventRecord(ev_fork_, stream));
                OPTC_CK(cudaStreamWaitEvent(st_moe_, ev_fork_, 0));
                run_routed_moe_branch(L, R_total, st_moe_, /*skip_latent_down=*/false, /*d_active_T=*/nullptr,
                                      /*allow_i8reg=*/allow_batch_i8reg);
                OPTC_CK(cudaEventRecord(ev_join_, st_moe_));
            }

            // 1b) Mixer (`GDP` or `SPARSE_MQA`)
            if (L.mixer == MixerKind::GDP) {
                if (use_batched_proj) {
                    Exl3BatchedProjItemHalf items[4] = {
                        {L.q_proj.trellis,      L.q_proj.suh,      L.q_proj.svh,      nullptr, d_gdp_q_raw_, L.q_proj.N,      L.q_proj.bits_x2},
                        {L.k_proj.trellis,      L.k_proj.suh,      L.k_proj.svh,      nullptr, d_gdp_k_raw_, L.k_proj.N,      L.k_proj.bits_x2},
                        {L.v_proj.trellis,      L.v_proj.suh,      L.v_proj.svh,      nullptr, d_gdp_v_raw_, L.v_proj.N,      L.v_proj.bits_x2},
                        {L.o_gate_proj.trellis, L.o_gate_proj.suh, L.o_gate_proj.svh, nullptr, d_gdp_z_,     L.o_gate_proj.N, L.o_gate_proj.bits_x2},
                    };
                    OPTC_CK(exl3_mul1_gemm_batched_proj_f16(
                        d_x_norm_, items, 4, R_total, H_, d_exl3_ws_, exl3_ws_bytes_, stream, PrefillMode::AUTO));
                } else {
                    run_exl3_linear(d_x_norm_, L.q_proj,      d_gdp_q_raw_, R_total, stream);
                    run_exl3_linear(d_x_norm_, L.k_proj,      d_gdp_k_raw_, R_total, stream);
                    run_exl3_linear(d_x_norm_, L.v_proj,      d_gdp_v_raw_, R_total, stream);
                    run_exl3_linear(d_x_norm_, L.o_gate_proj, d_gdp_z_,     R_total, stream);
                }
                if (tl_loaded_ && L.has_tl_gate()) {
                    nemo_launch::launch_nemo_rank1_add_f16_inplace(
                        d_x_norm_, d_gdp_z_, L.tl_gate_a, L.tl_gate_b,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        R_total, H_, gdp_h_ * gdp_dv_, H_, gdp_h_ * gdp_dv_, 0, stream);
                }

                small_fp16_proj_dual(
                    d_x_norm_,
                    L.beta_proj,  d_gdp_b_, gdp_h_ * gdp_p_,
                    L.decay_proj, d_gdp_a_, gdp_h_,
                    R_total, H_, stream);

                if (is_decode) {
                    launch_nemo_batch_gdp_conv1d_silu_decode(
                        d_gdp_q_raw_, d_gdp_k_raw_, d_gdp_v_raw_,
                        L.conv1d_w, nullptr,
                        slab_desc_, L.gdp_idx, d_row_slot_ids,
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        R_total, gdp_dq_, gdp_dk_tot_, gdp_dv_tot_, stream);

                    launch_nemo_batch_gdp_decode_fused(
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        d_gdp_z_, d_gdp_b_, d_gdp_a_,
                        L.A_log, L.dt_bias, L.o_norm_w,
                        slab_desc_, L.gdp_idx, d_row_slot_ids,
                        d_gdp_o_in_, R_total, gdp_h_, rms_norm_eps_, false, 0.0f, stream);
                } else {
                    __nv_bfloat16* conv_cache_l = spec_read_only
                        ? (batch_gdp_commit_cache_.conv_in +
                           static_cast<size_t>(L.gdp_idx) * batch_gdp_commit_cache_.conv_layer_elems)
                        : nullptr;
                    float* k_cache_l = spec_read_only
                        ? (batch_gdp_commit_cache_.k_norm +
                           static_cast<size_t>(L.gdp_idx) * batch_gdp_commit_cache_.k_layer_elems)
                        : nullptr;
                    float* v_cache_l = spec_read_only
                        ? (batch_gdp_commit_cache_.v_tilde +
                           static_cast<size_t>(L.gdp_idx) * batch_gdp_commit_cache_.v_layer_elems)
                        : nullptr;
                    float* bd_cache_l = spec_read_only
                        ? (batch_gdp_commit_cache_.beta_decay +
                           static_cast<size_t>(L.gdp_idx) * batch_gdp_commit_cache_.bd_layer_elems)
                        : nullptr;

                    launch_nemo_batch_gdp_conv1d_silu_varlen(
                        d_gdp_q_raw_, d_gdp_k_raw_, d_gdp_v_raw_,
                        L.conv1d_w, nullptr,
                        slab_desc_, L.gdp_idx, d_seq_slot_ids, d_seq_row_offsets, d_seq_row_lens,
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        n_seqs, gdp_dq_, gdp_dk_tot_, gdp_dv_tot_, stream,
                        spec_read_only, conv_cache_l);

                    launch_nemo_batch_gdp_varlen(
                        d_gdp_q_conv_, d_gdp_k_conv_, d_gdp_v_conv_,
                        d_gdp_z_, d_gdp_b_, d_gdp_a_,
                        L.A_log, L.dt_bias, L.o_norm_w,
                        slab_desc_, L.gdp_idx, d_seq_slot_ids, d_seq_row_offsets, d_seq_row_lens,
                        d_gdp_o_in_, n_seqs, gdp_h_, rms_norm_eps_, false, 0.0f, stream,
                        spec_read_only, k_cache_l, v_cache_l, bd_cache_l);
                }

                run_exl3_linear(d_gdp_o_in_, L.o_proj, d_attn_out_, R_total, stream);
                if (tl_loaded_ && L.has_tl_o()) {
                    nemo_launch::launch_nemo_rank1_add_f16_inplace(
                        d_gdp_o_in_, d_attn_out_, L.tl_o_a, L.tl_o_b,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        R_total, gdp_h_ * gdp_dv_, H_, gdp_h_ * gdp_dv_, H_, 0, stream);
                }
                if (tl_loaded_ && L.has_tl_res()) {
                    nemo_launch::launch_nemo_rank1_add_f16_inplace(
                        d_x_norm_, d_attn_out_, L.tl_res_a, L.tl_res_b,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        R_total, H_, H_, H_, H_, 0, stream);
                }
            } else {
                cudaStream_t dsa_st = use_async_dsa ? st_dsa_ : stream;
                if (use_async_dsa) {
                    OPTC_CK(cudaEventRecord(ev_dsa_fork_, stream));
                    OPTC_CK(cudaStreamWaitEvent(st_dsa_, ev_dsa_fork_, 0));
                }

                // DSA Lightning Indexer: LayerNorm -> triple proj -> paged K_idx scatter (unconditional!)
                dsa_layernorm(
                    d_x_norm_, L.idx_q_in_norm_w, L.idx_q_in_norm_b, d_idx_x_, R_total, H_, dsa_norm_eps_, dsa_st);
                small_fp16_proj_triple(
                    d_idx_x_,
                    L.idx_wq_b,      d_idx_q_,     idx_h_ * idx_d_,
                    L.idx_wk,        d_idx_k_raw_, idx_d_,
                    L.idx_weights_w, d_idx_w_,     idx_h_,
                    R_total, H_, dsa_st);
                if (use_fp8_dsa_) {
                    launch_nemo_batch_dsa_k_ln_quant_scatter_fp8(
                        d_idx_k_raw_, L.idx_k_norm_w, L.idx_k_norm_b,
                        kv_desc, L.qsa_idx, d_row_slot_ids, d_row_pos_ids,
                        R_total, dsa_norm_eps_, dsa_st);
                } else {
                    launch_nemo_batch_dsa_k_ln_scatter_fp16(
                        d_idx_k_raw_, L.idx_k_norm_w, L.idx_k_norm_b,
                        kv_desc, L.qsa_idx, d_row_slot_ids, d_row_pos_ids,
                        R_total, dsa_norm_eps_, dsa_st);
                }

                // Row-tiled DSA scoring + radix top-k into existing `d_dsa_scores_` & `d_dsa_topk_` (0 B extra VRAM!)
                int32_t* d_batch_topk_dst = use_batch_stride
                    ? (d_dsa_topk_prev_ + static_cast<size_t>(L.qsa_idx) * stride_topk_layer_elems_)
                    : d_dsa_topk_;
                if (need_dsa_score) {
                    for (int r0 = 0; r0 < R_total; r0 += dsa_tile_rows) {
                        const int nt = std::min(dsa_tile_rows, R_total - r0);
                        if (use_fp8_dsa_) {
                            if (use_batch_stride) {
                                launch_nemo_batch_dsa_score_fp8_strided(
                                    d_idx_q_ + static_cast<size_t>(r0) * idx_h_ * idx_d_,
                                    d_idx_w_ + static_cast<size_t>(r0) * idx_h_,
                                    kv_desc, L.qsa_idx,
                                    d_row_slot_ids + r0, d_row_pos_ids + r0,
                                    d_dsa_scores_, nt, eff_max_kv, dsa_score_stride,
                                    idx_budget_, idx_scale,
                                    kv_retrieve_stride_, d_batch_stride_step_, dsa_st);
                            } else {
                                launch_nemo_batch_dsa_score_fp8(
                                    d_idx_q_ + static_cast<size_t>(r0) * idx_h_ * idx_d_,
                                    d_idx_w_ + static_cast<size_t>(r0) * idx_h_,
                                    kv_desc, L.qsa_idx,
                                    d_row_slot_ids + r0, d_row_pos_ids + r0,
                                    d_dsa_scores_, nt, eff_max_kv, dsa_score_stride,
                                    idx_budget_, idx_scale, dsa_st);
                            }
                        } else {
                            launch_nemo_batch_dsa_score_fp16(
                                d_idx_q_ + static_cast<size_t>(r0) * idx_h_ * idx_d_,
                                d_idx_w_ + static_cast<size_t>(r0) * idx_h_,
                                kv_desc, L.qsa_idx,
                                d_row_slot_ids + r0, d_row_pos_ids + r0,
                                d_dsa_scores_, nt, eff_max_kv, dsa_score_stride,
                                idx_budget_, idx_scale, dsa_st);
                        }
                        if (use_batch_stride && use_fp8_dsa_) {
                            launch_nemo_batch_dsa_topk_select_strided(
                                d_dsa_scores_,
                                d_row_slot_ids + r0, d_row_pos_ids + r0,
                                d_batch_topk_dst + static_cast<size_t>(r0) * idx_budget_,
                                nt, dsa_score_stride, idx_budget_, max_slots_eff,
                                kv_retrieve_stride_, d_batch_stride_step_, dsa_st);
                        } else {
                            launch_nemo_batch_dsa_topk_select(
                                d_dsa_scores_,
                                d_row_slot_ids + r0, d_row_pos_ids + r0,
                                d_batch_topk_dst + static_cast<size_t>(r0) * idx_budget_,
                                nt, dsa_score_stride, idx_budget_, max_slots_eff, dsa_st);
                        }
                    }
                }

                if (use_async_dsa) {
                    OPTC_CK(cudaEventRecord(ev_dsa_join_, st_dsa_));
                }

                // QSA QKV projections + Paged KV scatter on `stream` (overlapped with `st_dsa_`!)
                if (use_batched_proj) {
                    Exl3BatchedProjItemHalf items[3] = {
                        {L.q_proj.trellis, L.q_proj.suh, L.q_proj.svh, nullptr, d_qsa_q_, L.q_proj.N, L.q_proj.bits_x2},
                        {L.k_proj.trellis, L.k_proj.suh, L.k_proj.svh, nullptr, d_qsa_k_, L.k_proj.N, L.k_proj.bits_x2},
                        {L.v_proj.trellis, L.v_proj.suh, L.v_proj.svh, nullptr, d_qsa_v_, L.v_proj.N, L.v_proj.bits_x2},
                    };
                    OPTC_CK(exl3_mul1_gemm_batched_proj_f16(
                        d_x_norm_, items, 3, R_total, H_, d_exl3_ws_, exl3_ws_bytes_, stream, PrefillMode::AUTO));
                } else {
                    run_exl3_linear(d_x_norm_, L.q_proj, d_qsa_q_, R_total, stream);
                    run_exl3_linear(d_x_norm_, L.k_proj, d_qsa_k_, R_total, stream);
                    run_exl3_linear(d_x_norm_, L.v_proj, d_qsa_v_, R_total, stream);
                }

                if (use_batch_cold) {
                    if (nemo_launch::cold_kv_v2_tier3_enabled(batch_cold_kv_.get())) {
                        std::vector<int32_t> sids(static_cast<size_t>(R_total));
                        std::vector<int32_t> poss(static_cast<size_t>(R_total));
                        OPTC_CK(cudaMemcpyAsync(sids.data(), d_row_slot_ids, static_cast<size_t>(R_total) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                        OPTC_CK(cudaMemcpyAsync(poss.data(), d_row_pos_ids, static_cast<size_t>(R_total) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                        OPTC_CK(cudaStreamSynchronize(stream));
                        std::vector<int32_t> blks;
                        blks.reserve(static_cast<size_t>(R_total));
                        for (int r = 0; r < R_total; ++r) {
                            if (sids[static_cast<size_t>(r)] >= 0 && poss[static_cast<size_t>(r)] >= 0) {
                                blks.push_back(sids[static_cast<size_t>(r)] * batch_cold_blks_per_slot_ + (poss[static_cast<size_t>(r)] >> 3));
                            }
                        }
                        if (!blks.empty()) {
                            if (!nemo_launch::cold_kv_v2_stage_tier3_blocks(
                                    batch_cold_kv_.get(), L.qsa_idx, blks.data(), static_cast<int>(blks.size()), stream)) {
                                throw std::runtime_error("NemochonkRunner: Tier-3 Cold-KV staging failed (batch scatter)");
                            }
                        }
                    }
                    launch_cold_kv_v2_scatter(
                        batch_cold_kv_.get(), L.qsa_idx, d_qsa_k_, d_qsa_v_,
                        d_row_pos_ids, d_row_slot_ids,
                        nemo_launch::cold_kv_v2_req_bases(batch_cold_kv_.get()),
                        R_total, stream);
                } else {
                    launch_nemo_batch_qsa_kv_scatter(
                        d_qsa_k_, d_qsa_v_, kv_desc, L.qsa_idx,
                        d_row_slot_ids, d_row_pos_ids, R_total, batch_kv_mode_, stream);
                }

                if (use_async_dsa) {
                    OPTC_CK(cudaStreamWaitEvent(stream, ev_dsa_join_, 0));
                }

                if (use_batch_stride && need_dsa_score) {
                    launch_nemo_batch_stride_patch_self_tokens(
                        d_batch_topk_dst, d_row_slot_ids, d_row_pos_ids,
                        d_batch_stride_step_, d_batch_stride_prev_pos_,
                        R_total, max_slots_eff, idx_budget_, kv_retrieve_stride_,
                        /*force_patch=*/use_batch_cold, stream);
                }

                const int32_t* sparse_idx_ptr = need_dsa_score ? d_batch_topk_dst : nullptr;
                if (use_batch_cold) {
                    if (need_dsa_score) {
                        const int cold_bs_cap = nemo_launch::cold_kv_v2_max_bs(batch_cold_kv_.get());
                        for (int r0 = 0; r0 < R_total; r0 += cold_bs_cap) {
                            const int nt = std::min(cold_bs_cap, R_total - r0);
                            if (nemo_launch::cold_kv_v2_tier3_enabled(batch_cold_kv_.get())) {
                                std::vector<int32_t> sids(static_cast<size_t>(nt));
                                std::vector<int32_t> topk_h(static_cast<size_t>(nt) * static_cast<size_t>(idx_budget_));
                                OPTC_CK(cudaMemcpyAsync(sids.data(), d_row_slot_ids + r0, static_cast<size_t>(nt) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                                OPTC_CK(cudaMemcpyAsync(topk_h.data(), d_batch_topk_dst + static_cast<size_t>(r0) * idx_budget_,
                                                        topk_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                                OPTC_CK(cudaStreamSynchronize(stream));
                                std::vector<int32_t> blks;
                                blks.reserve(topk_h.size());
                                for (int i = 0; i < nt; ++i) {
                                    const int sid = sids[static_cast<size_t>(i)];
                                    if (sid < 0) continue;
                                    const int base = sid * batch_cold_blks_per_slot_;
                                    for (int j = 0; j < idx_budget_; ++j) {
                                        const int p = topk_h[static_cast<size_t>(i) * idx_budget_ + j];
                                        if (p >= 0) blks.push_back(base + (p >> 3));
                                    }
                                }
                                if (!blks.empty()) {
                                    if (!nemo_launch::cold_kv_v2_stage_tier3_blocks(
                                            batch_cold_kv_.get(), L.qsa_idx, blks.data(), static_cast<int>(blks.size()), stream)) {
                                        throw std::runtime_error("NemochonkRunner: Tier-3 Cold-KV staging failed (batch prefetch)");
                                    }
                                }
                            }
                            launch_cold_kv_v2_prefetch_plan(
                                batch_cold_kv_.get(), L.qsa_idx,
                                d_batch_topk_dst + static_cast<size_t>(r0) * idx_budget_,
                                nullptr, nemo_launch::cold_kv_v2_req_bases(batch_cold_kv_.get()),
                                nt, idx_budget_, stream,
                                use_batch_stride ? kv_retrieve_stride_ : 1,
                                use_batch_stride ? d_batch_stride_step_ : nullptr,
                                /*run_update_price=*/true,
                                /*record_event=*/true,
                                /*d_row_req_ids=*/d_row_slot_ids + r0);
                            launch_cold_kv_v2_io_async(batch_cold_kv_.get(), L.qsa_idx);
                            launch_cold_kv_v2_wait_io(batch_cold_kv_.get(), L.qsa_idx, stream);
                        }
                    }
                    const int dec_chunk = std::min(64, nemo_batch::kNemoBatchMaxSlots);
                    for (int r0 = 0; r0 < R_total; r0 += dec_chunk) {
                        const int nr = std::min(dec_chunk, R_total - r0);
                        const int sp_nr = nemo_batch_qsa_decode_splits(nr);
                        launch_nemo_batch_qsa_decode_cold8(
                            d_qsa_q_ + static_cast<size_t>(r0) * qsa_hq_ * qsa_d_,
                            nemo_launch::cold_kv_v2_layer_hot_kv(batch_cold_kv_.get(), L.qsa_idx),
                            nemo_launch::cold_kv_v2_layer_hot_sc(batch_cold_kv_.get(), L.qsa_idx),
                            nemo_launch::cold_kv_v2_layer_blk_to_slot(batch_cold_kv_.get(), L.qsa_idx),
                            batch_cold_blks_per_slot_,
                            nemo_launch::cold_kv_v2_max_blocks(batch_cold_kv_.get()),
                            d_row_slot_ids + r0, d_row_pos_ids + r0,
                            (sparse_idx_ptr != nullptr) ? (sparse_idx_ptr + static_cast<size_t>(r0) * idx_budget_) : nullptr,
                            idx_budget_,
                            d_qsa_dec_scratch_,
                            d_qsa_o_ + static_cast<size_t>(r0) * qsa_hq_ * qsa_d_,
                            nr, qsa_hq_, sp_nr, max_slots_eff,
                            (kv_mode_ == KvMode::K4V4), attn_scale, stream);
                    }
                } else if (is_decode || (spec_read_only && R_total <= kNemoBatchSpecMaxTokens)) {
                    launch_nemo_batch_qsa_decode(
                        d_qsa_q_, kv_desc, L.qsa_idx,
                        d_row_slot_ids, d_row_pos_ids,
                        sparse_idx_ptr, idx_budget_,
                        d_qsa_dec_scratch_, d_qsa_o_,
                        R_total, qsa_hq_, qsa_splits, batch_kv_mode_, attn_scale, stream);
                } else {
                    launch_nemo_batch_qsa_varlen_prefill(
                        d_qsa_q_, kv_desc, L.qsa_idx,
                        d_row_slot_ids, d_row_pos_ids,
                        sparse_idx_ptr, idx_budget_,
                        d_qsa_o_, R_total, qsa_hq_, batch_kv_mode_, attn_scale, stream);
                }

                run_exl3_linear(d_qsa_o_, L.o_proj, d_attn_out_, R_total, stream);
                if (tl_loaded_ && L.has_tl_o()) {
                    nemo_launch::launch_nemo_rank1_add_f16_inplace(
                        d_qsa_o_, d_attn_out_, L.tl_o_a, L.tl_o_b,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        R_total, qsa_hq_ * qsa_d_, H_, qsa_hq_ * qsa_d_, H_, 0, stream);
                }
                if (tl_loaded_ && L.has_tl_res()) {
                    nemo_launch::launch_nemo_rank1_add_f16_inplace(
                        d_x_norm_, d_attn_out_, L.tl_res_a, L.tl_res_b,
                        d_tl_batch_row_scales_, nullptr, 0.0f,
                        R_total, H_, H_, H_, H_, 0, stream);
                }
            }

            // 1c) Post-Mixer WideResidual Write + FFN (`NONE`, `DENSE`, or `Shortcut Latent-MoE`)
            if (L.ffn != FfnKind::NONE) {
                wide_residual_write_then_read_rmsnorm(
                    d_streams_, d_streams_, d_attn_out_,
                    L.attn_write_logit, L.attn_retention_logit,
                    L.ffn_read_logit, L.ffn_norm_w, d_x_norm_,
                    R_total, H_, wide_max_forget_, rms_norm_eps_, nullptr, stream);

                if (L.ffn == FfnKind::DENSE) {
                    run_exl3_linear(d_x_norm_, L.ffn_w1, d_dense_inter_, R_total, stream,
                                    Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_);
                    run_exl3_linear(d_dense_inter_, L.ffn_w2, d_ffn_out_, R_total, stream);
                } else {
                    run_exl3_linear(d_x_norm_, L.shared_w1, d_dense_inter_, R_total, stream,
                                    Exl3Epilogue::CLAMPED_RELU2, relu2_clamp_scale_);
                    run_exl3_linear(d_dense_inter_, L.shared_w2, d_shared_out_, R_total, stream);

                    if (use_moe_2stream) {
                        OPTC_CK(cudaStreamWaitEvent(stream, ev_join_, 0));
                    } else {
                        run_routed_moe_branch(L, R_total, stream, /*skip_latent_down=*/false, /*d_active_T=*/nullptr,
                                              /*allow_i8reg=*/allow_batch_i8reg);
                    }
                }
            }

            // 1d) Layer-End WideResidual Write fused with Next-Layer Pre-Attn Read(s) + BF16 DFlash-2 Tap Capture
            const __half* end_upd     = (L.ffn == FfnKind::NONE) ? d_attn_out_  : d_ffn_out_;
            const __half* end_upd_add = (L.ffn == FfnKind::MOE)  ? d_shared_out_: nullptr;
            const float*  end_w_logit = (L.ffn == FfnKind::NONE) ? L.attn_write_logit     : L.ffn_write_logit;
            const float*  end_r_logit = (L.ffn == FfnKind::NONE) ? L.attn_retention_logit : L.ffn_retention_logit;

            __nv_bfloat16* tap_out_ptr = nullptr;
            const float*   tap_logit   = nullptr;
            int            tap_slot_w  = 0;
            int            tap_nt_w    = 0;
            if (use_taps && L.tap_slot >= 0) {
                tap_out_ptr = d_batch_tap_buf_;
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
                        R_total, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                        tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
                } else {
                    wide_residual_write_then_read_rmsnorm(
                        d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                        NL.attn_read_logit, NL.attn_norm_w, d_x_norm_,
                        R_total, H_, wide_max_forget_, rms_norm_eps_, end_upd_add, stream,
                        tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
                }
            } else {
                wide_residual_write(
                    d_streams_, d_streams_, end_upd, end_w_logit, end_r_logit,
                    R_total, H_, wide_max_forget_, end_upd_add, stream,
                    tap_out_ptr, tap_logit, tap_slot_w, tap_nt_w);
            }
        }

        if (use_batch_stride) {
            launch_nemo_batch_stride_advance(
                d_batch_stride_step_, d_row_slot_ids, d_row_pos_ids,
                R_total, max_slots_eff, idx_budget_, stream);
        }

        // 2) Gather `n_emit` rows -> HC3 readout + RMSNorm -> EXL3 `lm_head` -> CSR penalties -> Philox sampler
        if (n_emit > 0) {
            const bool use_spec_logits = spec_read_only && (d_batch_spec_logits_ != nullptr) && (n_emit > logits_rows_);
            float*   logits_ptr   = use_spec_logits ? d_batch_spec_logits_       : d_logits_;
            float*   samp_val_ptr = use_spec_logits ? d_batch_spec_samp_blk_val_ : d_samp_blk_val_;
            int32_t* samp_idx_ptr = use_spec_logits ? d_batch_spec_samp_blk_idx_ : d_samp_blk_idx_;
            int32_t* out_tok_ptr  = use_spec_logits ? d_batch_spec_out_tok_      : d_out_tok_;

            launch_nemo_batch_hc3_emit_read_rmsnorm(
                d_streams_, d_readout_logit_, d_final_norm_w_,
                (is_decode || spec_read_only) ? nullptr : d_emit_row_indices,
                d_emit_slot_ids, d_x_norm_,
                n_emit, H_, max_slots_eff, rms_norm_eps_, stream);

            run_lm_head_f16_f32(d_x_norm_, logits_ptr, n_emit, stream);

            if (lp_stash != nullptr && lp_stash->n_stash > 0 && d_lp_raw_logits_ != nullptr) {
                for (int s = 0; s < lp_stash->n_stash; ++s) {
                    const int e_row = lp_stash->src_rows[s];
                    float* dst_row = d_lp_raw_logits_ + static_cast<size_t>(s) * static_cast<size_t>(V_);
                    OPTC_CK(cudaMemcpyAsync(
                        dst_row,
                        logits_ptr + static_cast<size_t>(e_row) * static_cast<size_t>(V_),
                        static_cast<size_t>(V_) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream));
                    if (fsm_mask != nullptr && fsm_mask->n_active_rows > 0) {
                        nemo_launch::launch_nemo_apply_token_bitmask_batch(
                            dst_row,
                            fsm_mask->d_masks + static_cast<size_t>(e_row) * fsm_mask->mask_row_stride,
                            1, V_, static_cast<size_t>(V_), fsm_mask->mask_row_stride,
                            fsm_mask->d_active + e_row, stream);
                    }
                }
            }

            launch_nemo_batch_apply_sparse_penalties(
                logits_ptr, d_batch_sp_, d_emit_slot_ids, pen_csr,
                n_emit, V_, max_slots_eff, stream);

            if (!defer_mask_and_sample) {
                if (fsm_mask != nullptr && fsm_mask->n_active_rows > 0) {
                    nemo_launch::launch_nemo_apply_token_bitmask_batch(
                        logits_ptr, fsm_mask->d_masks, n_emit, V_,
                        static_cast<size_t>(V_), fsm_mask->mask_row_stride, fsm_mask->d_active, stream);
                }

                launch_nemo_batch_sample_topk(
                    logits_ptr, samp_val_ptr, samp_idx_ptr,
                    d_batch_sp_, d_emit_pos_ids, d_emit_slot_ids,
                    out_tok_ptr, out_tokens_mapped,
                    n_emit, V_, max_slots_eff, stream);
            }
        }
    }

    cudaGraphExec_t ensure_batch_decode_graph(int bucket_idx, const nemo_batch::NemoBatchKvPoolDesc& kv_desc) {
        if (bucket_idx < 0 || bucket_idx >= nemo_batch::kNemoBatchNumBuckets) return nullptr;

        // Invalidate cached graphs if backing pool/slab/Cold-KV descriptors changed
        if (batch_graph_kv_pool_base_ != kv_desc.pool_base ||
            batch_graph_block_tables_ != kv_desc.d_block_tables ||
            batch_graph_max_slots_    != kv_desc.max_slots ||
            batch_graph_bt_stride_    != kv_desc.bt_stride ||
            batch_graph_slab_ptrs_    != slab_desc_.d_slot_ptrs ||
            batch_graph_kv_mode_      != batch_kv_mode_ ||
            batch_graph_cold_kv_      != batch_cold_kv_.get()) {
            destroy_batch_graphs();
            batch_graph_kv_pool_base_ = kv_desc.pool_base;
            batch_graph_block_tables_ = kv_desc.d_block_tables;
            batch_graph_max_slots_    = kv_desc.max_slots;
            batch_graph_bt_stride_    = kv_desc.bt_stride;
            batch_graph_slab_ptrs_    = slab_desc_.d_slot_ptrs;
            batch_graph_kv_mode_      = batch_kv_mode_;
            batch_graph_cold_kv_      = batch_cold_kv_.get();
        }

        auto& entry = batch_decode_graphs_[static_cast<size_t>(bucket_idx)];
        if (entry.exec != nullptr) return entry.exec;

        const int B = nemo_batch::kNemoBatchBuckets[bucket_idx];

        // Capture with all-dummy `-1` rows so zero live slots/KV pages are touched if ever replayed verbatim
        std::memset(h_batch_step_desc_pinned_, 0, sizeof(nemo_batch::NemoBatchStepDescDevice));
        for (int r = 0; r < nemo_batch::kNemoBatchMaxTokBudget; ++r) {
            h_batch_step_desc_pinned_->row_slot_ids[r] = -1;
            h_batch_step_desc_pinned_->row_pos_ids[r]  = -1;
        }
        for (int s = 0; s < nemo_batch::kNemoBatchMaxSlots; ++s) {
            h_batch_step_desc_pinned_->seq_slot_ids[s]  = -1;
            h_batch_step_desc_pinned_->emit_slot_ids[s] = -1;
        }
        h_batch_step_desc_pinned_->n_rows = B;
        h_batch_step_desc_pinned_->n_emit = B;
        OPTC_CK(cudaMemcpyAsync(d_batch_step_desc_, h_batch_step_desc_pinned_,
                                sizeof(nemo_batch::NemoBatchStepDescDevice), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        nemo_batch::NemoBatchPenaltyCsrDesc graph_csr{};
        graph_csr.entries     = d_batch_pen_entries_;
        graph_csr.row_offsets = d_batch_pen_row_offsets_;
        graph_csr.use_pen     = d_batch_pen_use_pen_;
        graph_csr.overflow    = d_batch_pen_overflow_flags_;

        LocalGraphGuard gr_guard{};
        OPTC_CK(cudaStreamBeginCapture(st_main_, cudaStreamCaptureModeThreadLocal));
        forward_target_batch(
            /*R_total=*/B, /*n_seqs=*/0, /*n_emit=*/B, /*is_decode=*/true,
            /*max_pos_in_step=*/0, kv_desc, graph_csr, d_batch_out_tok_mapped_, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &gr_guard.g));
        OPTC_CK(cudaGraphInstantiate(&entry.exec, gr_guard.g, nullptr, nullptr, 0));
        return entry.exec;
    }

    void run_batched_decode_step_locked(
        int B,
        const int32_t* h_toks,
        const nemo_batch::NemoBatchStepDescDevice& h_desc,
        const nemo_batch::NemoBatchSampleParamsDevice* h_sp,
        const nemo_batch::NemoBatchPenaltyEntry* h_pen_entries,
        size_t n_pen_entries,
        const int32_t* h_pen_row_offsets,
        const int32_t* h_pen_use_pen,
        const int32_t* h_pen_overflow,
        const nemo_batch::NemoBatchKvPoolDesc& kv_desc,
        int32_t* out_toks,
        const int32_t* h_lp_top_ks = nullptr,
        GpuTokenLogprobPod* out_lp_pods = nullptr,
        const FsmGpuMaskBuffer::BatchUpload* fsm_mask = nullptr
    ) {
        const BatchLogprobStashPlan lp_plan = build_batch_lp_plan(
            B, h_lp_top_ks, h_desc.emit_slot_ids, h_sp,
            h_pen_row_offsets, h_pen_use_pen, h_pen_overflow);
        if (lp_plan.n_pen_lp > 0) {
            ensure_lp_raw_logits_stash_locked(lp_plan.n_pen_lp);
        }

        // Capture/validate CUDA graph FIRST because cold capture writes dummy `-1` rows into
        // `h_batch_step_desc_pinned_` & `d_batch_step_desc_` before we upload real step inputs!
        // Bypass CUDA graph ONLY when a logprob row ALSO has active in-place penalties so raw logits
        // can be stashed before `apply_sparse_penalties`. Unpenalized logprob decode stays 100% graphed!
        const bool pen_exceeds_graph =
            (n_pen_entries > static_cast<size_t>(nemo_batch::kNemoBatchGraphPenEntriesCap));
        const int bucket_idx = batch_bucket_index(B);
        const bool has_fsm_mask = (fsm_mask != nullptr && fsm_mask->n_active_rows > 0);
        const bool use_graph = !optc_nemo_batch_no_graph() && !pen_exceeds_graph &&
                               !batch_cold_kv_tier3_active() &&
                               (lp_plan.n_pen_lp == 0) && !has_fsm_mask && (bucket_idx >= 0);

        cudaGraphExec_t exec = nullptr;
        if (use_graph) {
            exec = ensure_batch_decode_graph(bucket_idx, kv_desc);
        }

        std::memcpy(h_batch_tok_in_pinned_, h_toks, static_cast<size_t>(B) * sizeof(int32_t));
        std::memcpy(h_batch_step_desc_pinned_, &h_desc, sizeof(nemo_batch::NemoBatchStepDescDevice));
        for (int r = 0; r < B; ++r) {
            if (h_batch_step_desc_pinned_->row_slot_ids[r] < 0) {
                h_batch_step_desc_pinned_->row_pos_ids[r] = -1;
            }
        }
        std::memcpy(h_batch_sp_pinned_, h_sp,
                    static_cast<size_t>(B) * sizeof(nemo_batch::NemoBatchSampleParamsDevice));

        if (d_batch_stride_step_ != nullptr && kv_retrieve_stride_ > 1) {
            bool need_reset = (last_batch_stride_B_ != B);
            for (int r = 0; !need_reset && r < B; ++r) {
                const int32_t sid = h_desc.row_slot_ids[r];
                const int32_t pos = h_desc.row_pos_ids[r];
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
                last_batch_stride_slots_[static_cast<size_t>(r)] = h_desc.row_slot_ids[r];
                last_batch_stride_pos_[static_cast<size_t>(r)]   = h_desc.row_pos_ids[r];
            }
            if (need_reset) {
                OPTC_CK(cudaMemsetAsync(d_batch_stride_step_, 0, sizeof(int32_t), st_main_));
                OPTC_CK(cudaMemsetAsync(
                    d_batch_stride_prev_pos_, 0xFF,
                    nemo_batch::kNemoBatchMaxSlots * sizeof(int32_t), st_main_));
            }
        }

        nemo_batch::NemoBatchPenaltyCsrDesc pen_csr{};
        const bool uploaded_overflow = upload_batch_sparse_penalties_locked(
            B, h_pen_entries, n_pen_entries, h_pen_row_offsets, h_pen_use_pen, h_pen_overflow, pen_csr);
        if (uploaded_overflow) {
            exec = nullptr;
        }

        OPTC_CK(cudaMemcpyAsync(d_tok_in_, h_batch_tok_in_pinned_,
                                static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_step_desc_, h_batch_step_desc_pinned_,
                                sizeof(nemo_batch::NemoBatchStepDescDevice), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_sp_, h_batch_sp_pinned_,
                                static_cast<size_t>(B) * sizeof(nemo_batch::NemoBatchSampleParamsDevice),
                                cudaMemcpyHostToDevice, st_main_));
        upload_batch_tl_row_scales_locked(h_batch_step_desc_pinned_->row_slot_ids, B, st_main_);

        for (int r = 0; r < B; ++r) h_batch_out_tok_mapped_[r] = -1;

        if (exec != nullptr) {
            OPTC_CK(cudaGraphLaunch(exec, st_main_));
        } else {
            forward_target_batch(
                /*R_total=*/B, /*n_seqs=*/0, /*n_emit=*/B, /*is_decode=*/true,
                /*max_pos_in_step=*/0, kv_desc, pen_csr, d_batch_out_tok_mapped_, st_main_,
                /*spec_read_only=*/false, /*capture_taps=*/false,
                (lp_plan.n_pen_lp > 0) ? &lp_plan : nullptr, fsm_mask);
        }

        if (lp_plan.any_lp && out_lp_pods != nullptr) {
            enqueue_batch_logprobs_extract_locked(B, h_lp_top_ks, lp_plan, st_main_);
        }

        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        wddm_safe_wait_event(ev_done_);
        std::atomic_thread_fence(std::memory_order_acquire);
        for (int r = 0; r < B; ++r) {
            out_toks[r] = h_batch_out_tok_mapped_[r];
        }
        if (lp_plan.any_lp && out_lp_pods != nullptr) {
            const int lim = std::min(B, kLogprobsMaxRows);
            for (int r = 0; r < lim; ++r) {
                if (h_lp_top_ks[r] >= 0) {
                    out_lp_pods[r] = h_lp_out_pinned_[r];
                }
            }
        }
    }

    void run_batched_varlen_step_locked(
        int R_total,
        int n_seqs,
        int n_emit,
        int max_pos_in_step,
        const int32_t* h_toks,
        const nemo_batch::NemoBatchStepDescDevice& h_desc,
        const nemo_batch::NemoBatchSampleParamsDevice* h_sp,
        const nemo_batch::NemoBatchPenaltyEntry* h_pen_entries,
        size_t n_pen_entries,
        const int32_t* h_pen_row_offsets,
        const int32_t* h_pen_use_pen,
        const int32_t* h_pen_overflow,
        const nemo_batch::NemoBatchKvPoolDesc& kv_desc,
        int32_t* out_toks,
        const int32_t* h_lp_top_ks = nullptr,
        GpuTokenLogprobPod* out_lp_pods = nullptr,
        const FsmGpuMaskBuffer::BatchUpload* fsm_mask = nullptr
    ) {
        const BatchLogprobStashPlan lp_plan = (n_emit > 0)
            ? build_batch_lp_plan(
                  n_emit, h_lp_top_ks, h_desc.emit_slot_ids, h_sp,
                  h_pen_row_offsets, h_pen_use_pen, h_pen_overflow)
            : BatchLogprobStashPlan{};
        if (lp_plan.n_pen_lp > 0) {
            ensure_lp_raw_logits_stash_locked(lp_plan.n_pen_lp);
        }

        std::memcpy(h_batch_tok_in_pinned_, h_toks, static_cast<size_t>(R_total) * sizeof(int32_t));
        std::memcpy(h_batch_step_desc_pinned_, &h_desc, sizeof(nemo_batch::NemoBatchStepDescDevice));
        OPTC_CK(cudaMemcpyAsync(d_tok_in_, h_batch_tok_in_pinned_,
                                static_cast<size_t>(R_total) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_step_desc_, h_batch_step_desc_pinned_,
                                sizeof(nemo_batch::NemoBatchStepDescDevice), cudaMemcpyHostToDevice, st_main_));
        upload_batch_tl_row_scales_locked(h_batch_step_desc_pinned_->row_slot_ids, R_total, st_main_);

        nemo_batch::NemoBatchPenaltyCsrDesc pen_csr{};
        if (n_emit > 0) {
            std::memcpy(h_batch_sp_pinned_, h_sp,
                        static_cast<size_t>(n_emit) * sizeof(nemo_batch::NemoBatchSampleParamsDevice));
            OPTC_CK(cudaMemcpyAsync(d_batch_sp_, h_batch_sp_pinned_,
                                    static_cast<size_t>(n_emit) * sizeof(nemo_batch::NemoBatchSampleParamsDevice),
                                    cudaMemcpyHostToDevice, st_main_));
            (void)upload_batch_sparse_penalties_locked(
                n_emit, h_pen_entries, n_pen_entries, h_pen_row_offsets, h_pen_use_pen, h_pen_overflow, pen_csr);
            for (int e = 0; e < n_emit; ++e) h_batch_out_tok_mapped_[e] = -1;
        }

        forward_target_batch(
            R_total, n_seqs, n_emit, /*is_decode=*/false, max_pos_in_step,
            kv_desc, pen_csr, (n_emit > 0) ? d_batch_out_tok_mapped_ : nullptr, st_main_,
            /*spec_read_only=*/false, /*capture_taps=*/false,
            (lp_plan.n_pen_lp > 0) ? &lp_plan : nullptr, fsm_mask);

        if (n_emit > 0 && lp_plan.any_lp && out_lp_pods != nullptr) {
            enqueue_batch_logprobs_extract_locked(n_emit, h_lp_top_ks, lp_plan, st_main_);
        }

        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        wddm_safe_wait_event(ev_done_);
        if (n_emit > 0) {
            std::atomic_thread_fence(std::memory_order_acquire);
            for (int e = 0; e < n_emit; ++e) {
                out_toks[e] = h_batch_out_tok_mapped_[e];
            }
            if (lp_plan.any_lp && out_lp_pods != nullptr) {
                const int lim = std::min(n_emit, kLogprobsMaxRows);
                for (int e = 0; e < lim; ++e) {
                    if (h_lp_top_ks[e] >= 0) {
                        out_lp_pods[e] = h_lp_out_pinned_[e];
                    }
                }
            }
        }
    }

    void migrate_solo_qsa_kv_to_slot0_locked(const nemo_batch::NemoBatchKvPoolDesc& kv_desc, int n_pages) {
        if (n_qsa_layers_ <= 0 || n_pages <= 0) return;
        if (d_solo_qsa_layer_srcs_cap_ < static_cast<size_t>(n_qsa_layers_)) {
            if (d_solo_qsa_layer_srcs_) {
                OPTC_CK(cudaFree(d_solo_qsa_layer_srcs_));
                d_solo_qsa_layer_srcs_ = nullptr;
                d_solo_qsa_layer_srcs_cap_ = 0;
            }
            OPTC_CK(cudaMalloc(
                &d_solo_qsa_layer_srcs_,
                static_cast<size_t>(n_qsa_layers_) * sizeof(nemo_batch::NemoSoloQsaLayerSrc)));
            d_solo_qsa_layer_srcs_cap_ = static_cast<size_t>(n_qsa_layers_);
        }

        std::vector<nemo_batch::NemoSoloQsaLayerSrc> h_srcs(static_cast<size_t>(n_qsa_layers_));
        for (int q = 0; q < n_qsa_layers_; ++q) {
            const QsaKvLayerState& kv = qsa_kv_[static_cast<size_t>(q)];
            auto& dst = h_srcs[static_cast<size_t>(q)];
            if (kv_mode_ == KvMode::FP16) {
                dst.k_pages = reinterpret_cast<const uint8_t*>(kv.K_pages_f16);
                dst.v_pages = reinterpret_cast<const uint8_t*>(kv.V_pages_f16);
            } else if (kv_mode_ == KvMode::K8V8) {
                dst.k_pages  = reinterpret_cast<const uint8_t*>(kv.K_pages_i8);
                dst.v_pages  = reinterpret_cast<const uint8_t*>(kv.V_pages_i8);
                dst.k_scales = kv.K_scales;
                dst.v_scales = kv.V_scales;
            } else {
                dst.k_pages  = kv.K_pages_u4;
                dst.v_pages  = kv.V_pages_u4;
                dst.k_scales = kv.K_scales;
                dst.v_scales = kv.V_scales;
            }
            if (use_fp8_dsa_) {
                dst.k_idx_pages        = kv.K_idx_pages_fp8;
                dst.k_idx_scales_ue8m0 = kv.K_idx_scales_ue8m0;
            } else {
                dst.k_idx_pages        = reinterpret_cast<const uint8_t*>(kv.K_idx_pages);
                dst.k_idx_scales_ue8m0 = nullptr;
            }
        }

        OPTC_CK(cudaMemcpyAsync(
            d_solo_qsa_layer_srcs_, h_srcs.data(),
            h_srcs.size() * sizeof(nemo_batch::NemoSoloQsaLayerSrc),
            cudaMemcpyHostToDevice, st_main_));

        nemo_batch::launch_nemo_batch_migrate_solo_to_paged_kv(
            d_solo_qsa_layer_srcs_, d_page_table_, kv_desc,
            /*d_dst_pages=*/nullptr, /*slot_id=*/0, n_pages, n_qsa_layers_,
            batch_kv_mode_, use_fp8_dsa_, st_main_);
    }

    // ========================================================================
    // PR #39 Batched Speculation (`c=2..8`) Lazy Arena, Draft KV Slab & Runner
    //   - `0 B` idle / `c=1` / `c>8` VRAM
    //   - Dedicated `batch_gdp_commit_cache_` (`T=32`, NEVER aliases solo SAM!)
    //   - Conditional `d_batch_spec_logits_` ONLY when `logits_rows_ < 32`
    //   - Uniform lazy 8-slot VMM `draft_kv_slab_` (`slot0_aliased = false`)
    // ========================================================================
    void release_slot_draft_kv_slab_locked(int32_t sid) noexcept {
        if (sid < 0 || sid >= batch_max_slots_configured_) return;
        auto& sl = batch_slots_[static_cast<size_t>(sid)];
        if (sl.draft_kv_slab_id >= 0 && sl.draft_kv_slab_id < nemo_batch::kNemoBatchSpecMaxSlots) {
            const int dsid = static_cast<int>(sl.draft_kv_slab_id);
            if (draft_kv_slab_.is_valid()) {
                draft_kv_slab_.release_slot(dsid);
                draft_kv_slab_ptrs_dirty_ = true;
            }
            if (draft_slab_owner_[static_cast<size_t>(dsid)] == sid) {
                draft_slab_owner_[static_cast<size_t>(dsid)] = -1;
            }
        }
        sl.draft_kv_slab_id  = -1;
        sl.draft_kv_valid    = false;
        sl.draft_kv_pos_base = 0;
        sl.draft_kv_len      = 0;
    }

    void release_batch_spec_resources_locked() noexcept {
        destroy_batch_spec_graphs();
        for (int s = 0; s < nemo_batch::kNemoBatchMaxSlots; ++s) {
            auto& sl = batch_slots_[static_cast<size_t>(s)];
            sl.draft_kv_slab_id  = -1;
            sl.draft_kv_valid    = false;
            sl.draft_kv_pos_base = 0;
            sl.draft_kv_len      = 0;
        }
        draft_slab_owner_.fill(-1);
        draft_kv_slab_ptrs_dirty_ = false;
        if (draft_kv_slab_.is_valid()) {
            draft_kv_slab_.reset();
        }
        if (d_batch_spec_arena_ != nullptr) {
            cudaFree(d_batch_spec_arena_);
            d_batch_spec_arena_ = nullptr;
        }
        batch_spec_arena_bytes_ = 0ULL;
        batch_gdp_commit_cache_ = nemo_batch::NemoBatchGdpCommitCacheDesc{};
        d_batch_tap_buf_            = nullptr;
        d_batch_tap_compact_        = nullptr;
        d_batch_ctx_proj_           = nullptr;
        d_batch_ctx_kv_             = nullptr;
        d_batch_draft_tok_ids_      = nullptr;
        d_batch_draft_abs_pos_      = nullptr;
        d_batch_draft_verify_toks_  = nullptr;
        d_batch_draft_h_            = nullptr;
        d_batch_draft_norm_         = nullptr;
        d_batch_draft_conv_out_     = nullptr;
        d_batch_draft_delta_        = nullptr;
        d_batch_draft_qkv_          = nullptr;
        d_batch_draft_q_            = nullptr;
        d_batch_draft_k_            = nullptr;
        d_batch_draft_v_            = nullptr;
        d_batch_draft_attn_out_     = nullptr;
        d_batch_draft_gu_           = nullptr;
        d_batch_draft_act_          = nullptr;
        d_batch_draft_sub_out_      = nullptr;
        d_batch_sel_z_              = nullptr;
        d_batch_sel_blk_val_        = nullptr;
        d_batch_sel_blk_idx_        = nullptr;
        d_batch_sel_cand_unary_     = nullptr;
        d_batch_sel_cand_ids_       = nullptr;
        d_batch_swa_part_m_         = nullptr;
        d_batch_swa_part_l_         = nullptr;
        d_batch_swa_part_o_         = nullptr;
        d_batch_spec_draft_meta_    = nullptr;
        d_batch_spec_commit_meta_   = nullptr;
        d_batch_spec_logits_        = nullptr;
        d_batch_spec_samp_blk_val_  = nullptr;
        d_batch_spec_samp_blk_idx_  = nullptr;
        d_batch_spec_out_tok_       = nullptr;

        if (h_batch_spec_draft_meta_pinned_ != nullptr) {
            cudaFreeHost(h_batch_spec_draft_meta_pinned_);
            h_batch_spec_draft_meta_pinned_ = nullptr;
        }
        if (h_batch_spec_commit_meta_pinned_ != nullptr) {
            cudaFreeHost(h_batch_spec_commit_meta_pinned_);
            h_batch_spec_commit_meta_pinned_ = nullptr;
        }
        if (h_batch_spec_verify_toks_mapped_ != nullptr) {
            cudaFreeHost(h_batch_spec_verify_toks_mapped_);
            h_batch_spec_verify_toks_mapped_ = nullptr;
            d_batch_spec_verify_toks_mapped_ = nullptr;
        }
    }

    bool ensure_batch_spec_resources_locked(bool need_full_drafter = true) {
        if (need_full_drafter && !batch_caps_.supports_batch_speculation) return false;
        if (!need_full_drafter) {
            // Minimal verify-only arena for pure-bridge / Auto-mode grammar speculation (zero `draft_kv_slab_`, zero DFlash-2 scratch!)
            if (d_batch_spec_arena_ != nullptr &&
                h_batch_spec_commit_meta_pinned_ != nullptr &&
                h_batch_spec_verify_toks_mapped_ != nullptr) {
                return true;
            }
            constexpr int kT = nemo_batch::kNemoBatchSpecMaxTokens;
            const bool need_spec_logits = (logits_rows_ < kT);
            size_t off = 0ULL;
            auto plan_buf = [&](size_t nb) noexcept -> size_t {
                const size_t cur = off;
                off += align256(nb);
                return cur;
            };
            const size_t off_gdp_cache   = (n_gdp_layers_ > 0)
                ? plan_buf(nemo_batch::nemo_batch_gdp_commit_cache_bytes(n_gdp_layers_, kT, gdp_h_, gdp_d_tot_)) : 0ULL;
            const size_t off_draft_meta  = plan_buf(sizeof(nemo_batch::NemoBatchSpecDraftMetaDevice));
            const size_t off_commit_meta = plan_buf(sizeof(nemo_batch::NemoBatchSpecCommitMetaDevice));
            const size_t off_spec_logits = need_spec_logits
                ? plan_buf(static_cast<size_t>(kT) * static_cast<size_t>(V_) * sizeof(float)) : 0ULL;
            const size_t off_spec_sbv    = need_spec_logits
                ? plan_buf(static_cast<size_t>(kT) * nemo_batch::kNemoBatchSamplerStage1Blks * nemo_batch::kNemoBatchSamplerMaxTopK * sizeof(float)) : 0ULL;
            const size_t off_spec_sbi    = need_spec_logits
                ? plan_buf(static_cast<size_t>(kT) * nemo_batch::kNemoBatchSamplerStage1Blks * nemo_batch::kNemoBatchSamplerMaxTopK * sizeof(int32_t)) : 0ULL;
            const size_t off_spec_otok   = need_spec_logits
                ? plan_buf(static_cast<size_t>(kT) * sizeof(int32_t)) : 0ULL;
            const size_t arena_bytes = off;
            if (!check_unified_vram_headroom_locked(arena_bytes)) return false;
            if (batch_caps_.dynamic_vram_budget_bytes > 0ULL &&
                (batch_vmm_committed_bytes() + arena_bytes) > batch_caps_.dynamic_vram_budget_bytes) {
                return false;
            }
            void* raw_ptr = nullptr;
            if (cudaMalloc(&raw_ptr, arena_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            d_batch_spec_arena_     = static_cast<uint8_t*>(raw_ptr);
            batch_spec_arena_bytes_ = arena_bytes;
            auto* base = d_batch_spec_arena_;
            if (n_gdp_layers_ > 0) {
                batch_gdp_commit_cache_ = nemo_batch::nemo_batch_gdp_bind_commit_cache(
                    base + off_gdp_cache, n_gdp_layers_, kT, gdp_h_, gdp_d_tot_);
            }
            d_batch_spec_draft_meta_  = reinterpret_cast<nemo_batch::NemoBatchSpecDraftMetaDevice*>(base + off_draft_meta);
            d_batch_spec_commit_meta_ = reinterpret_cast<nemo_batch::NemoBatchSpecCommitMetaDevice*>(base + off_commit_meta);
            if (need_spec_logits) {
                d_batch_spec_logits_       = reinterpret_cast<float*>(base + off_spec_logits);
                d_batch_spec_samp_blk_val_ = reinterpret_cast<float*>(base + off_spec_sbv);
                d_batch_spec_samp_blk_idx_ = reinterpret_cast<int32_t*>(base + off_spec_sbi);
                d_batch_spec_out_tok_      = reinterpret_cast<int32_t*>(base + off_spec_otok);
            }
            if (h_batch_spec_draft_meta_pinned_ == nullptr) {
                if (cudaHostAlloc(reinterpret_cast<void**>(&h_batch_spec_draft_meta_pinned_),
                                  sizeof(nemo_batch::NemoBatchSpecDraftMetaDevice), cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(reinterpret_cast<void**>(&h_batch_spec_commit_meta_pinned_),
                                  sizeof(nemo_batch::NemoBatchSpecCommitMetaDevice), cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(reinterpret_cast<void**>(&h_batch_spec_verify_toks_mapped_),
                                  static_cast<size_t>(kT) * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess ||
                    cudaHostGetDevicePointer(&d_batch_spec_verify_toks_mapped_, h_batch_spec_verify_toks_mapped_, 0) != cudaSuccess) {
                    (void)cudaGetLastError();
                    release_batch_spec_resources_locked();
                    return false;
                }
            }
            return true;
        }
        // Clean upgrade if a previous pure-bridge step allocated the verify-only minimal arena.
        if (d_batch_spec_arena_ != nullptr && d_batch_tap_buf_ == nullptr) {
            if (st_main_) OPTC_CK(cudaStreamSynchronize(st_main_));
            release_batch_spec_resources_locked();
        }
        if (d_batch_spec_arena_ != nullptr &&
            draft_kv_slab_.is_valid() &&
            h_batch_spec_draft_meta_pinned_ != nullptr &&
            h_batch_spec_commit_meta_pinned_ != nullptr &&
            h_batch_spec_verify_toks_mapped_ != nullptr) {
            return true;
        }

        constexpr int kT = nemo_batch::kNemoBatchSpecMaxTokens; // 32
        const int n_taps = static_cast<int>(dflash_cfg_.target_layer_ids.size());
        const int H_d    = dflash_cfg_.H;
        const int I_d    = dflash_cfg_.I;
        const int Hq_d   = dflash_cfg_.Hq;
        const int Hkv_d  = dflash_cfg_.Hkv;
        const int D_d    = dflash_cfg_.D;
        const int K_conv = dflash_cfg_.conv_kernel_size;
        const int G_d    = H_d / std::max(1, dflash_cfg_.conv_group_size);
        const int c_qkv  = (Hq_d + 2 * Hkv_d) * D_d;
        const int c_kv   = 2 * Hkv_d * D_d;
        const bool need_spec_logits = (logits_rows_ < kT);

        // Compute exact 256B-aligned LazyNemoBatchSpecArena layout
        size_t off = 0ULL;
        auto plan_buf = [&](size_t nb) noexcept -> size_t {
            const size_t cur = off;
            off += align256(nb);
            return cur;
        };

        const size_t off_gdp_cache   = (n_gdp_layers_ > 0)
            ? plan_buf(nemo_batch::nemo_batch_gdp_commit_cache_bytes(n_gdp_layers_, kT, gdp_h_, gdp_d_tot_))
            : 0ULL;
        const size_t off_tap_buf     = plan_buf(static_cast<size_t>(kT) * static_cast<size_t>(std::max(1, n_taps)) * H_ * sizeof(__nv_bfloat16));
        const size_t off_tap_compact = plan_buf(static_cast<size_t>(kT) * static_cast<size_t>(std::max(1, n_taps)) * H_ * sizeof(__nv_bfloat16));
        const size_t off_ctx_proj    = plan_buf(static_cast<size_t>(kT) * H_d * sizeof(__nv_bfloat16));
        const size_t off_ctx_kv      = plan_buf(static_cast<size_t>(dflash_cfg_.n_layers) * kT * c_kv * sizeof(__nv_bfloat16));
        const size_t off_tok_ids     = plan_buf(static_cast<size_t>(kT) * sizeof(int32_t));
        const size_t off_abs_pos     = plan_buf(static_cast<size_t>(kT) * sizeof(int32_t));
        const size_t off_verify_toks = plan_buf(static_cast<size_t>(kT) * sizeof(int32_t));
        const size_t off_h           = plan_buf(static_cast<size_t>(kT) * H_d * sizeof(__nv_bfloat16));
        const size_t off_norm        = plan_buf(static_cast<size_t>(kT) * H_d * sizeof(__nv_bfloat16));
        const size_t off_conv_out    = plan_buf(static_cast<size_t>(kT) * H_d * sizeof(__nv_bfloat16));
        const size_t off_delta       = plan_buf(static_cast<size_t>(kT) * 2 * K_conv * G_d * sizeof(__nv_bfloat16));
        const size_t off_qkv         = plan_buf(static_cast<size_t>(kT) * c_qkv * sizeof(__nv_bfloat16));
        const size_t off_q           = plan_buf(static_cast<size_t>(kT) * Hq_d * D_d * sizeof(__nv_bfloat16));
        const size_t off_k           = plan_buf(static_cast<size_t>(kT) * Hkv_d * D_d * sizeof(__nv_bfloat16));
        const size_t off_v           = plan_buf(static_cast<size_t>(kT) * Hkv_d * D_d * sizeof(__nv_bfloat16));
        const size_t off_attn_out    = plan_buf(static_cast<size_t>(kT) * Hq_d * D_d * sizeof(__nv_bfloat16));
        const size_t off_gu          = plan_buf(static_cast<size_t>(kT) * 2 * I_d * sizeof(__nv_bfloat16));
        const size_t off_act         = plan_buf(static_cast<size_t>(kT) * I_d * sizeof(__nv_bfloat16));
        const size_t off_sub_out     = plan_buf(static_cast<size_t>(kT) * H_d * sizeof(__nv_bfloat16));
        const size_t off_sel_z       = plan_buf(static_cast<size_t>(kT) * dflash_cfg_.selector_rank * sizeof(__nv_bfloat16));
        const size_t off_sel_bv      = plan_buf(static_cast<size_t>(kT) * nemo_batch::kNemoBatchDFlash2TopKBlocks * 32ULL * sizeof(float));
        const size_t off_sel_bi      = plan_buf(static_cast<size_t>(kT) * nemo_batch::kNemoBatchDFlash2TopKBlocks * 32ULL * sizeof(int32_t));
        const size_t off_sel_cu      = plan_buf(static_cast<size_t>(kT) * 32ULL * sizeof(float));
        const size_t off_sel_ci      = plan_buf(static_cast<size_t>(kT) * 32ULL * sizeof(int32_t));
        const size_t swa_ml_elems    = static_cast<size_t>(kT) * Hq_d * nemo_batch::kNemoBatchDFlash2SwaSplits;
        const size_t off_swa_pm      = plan_buf(swa_ml_elems * sizeof(float));
        const size_t off_swa_pl      = plan_buf(swa_ml_elems * sizeof(float));
        const size_t off_swa_po      = plan_buf(swa_ml_elems * D_d * sizeof(float));
        const size_t off_draft_meta  = plan_buf(sizeof(nemo_batch::NemoBatchSpecDraftMetaDevice));
        const size_t off_commit_meta = plan_buf(sizeof(nemo_batch::NemoBatchSpecCommitMetaDevice));
        const size_t off_spec_logits = need_spec_logits
            ? plan_buf(static_cast<size_t>(kT) * static_cast<size_t>(V_) * sizeof(float)) : 0ULL;
        const size_t off_spec_sbv    = need_spec_logits
            ? plan_buf(static_cast<size_t>(kT) * nemo_batch::kNemoBatchSamplerStage1Blks * nemo_batch::kNemoBatchSamplerMaxTopK * sizeof(float)) : 0ULL;
        const size_t off_spec_sbi    = need_spec_logits
            ? plan_buf(static_cast<size_t>(kT) * nemo_batch::kNemoBatchSamplerStage1Blks * nemo_batch::kNemoBatchSamplerMaxTopK * sizeof(int32_t)) : 0ULL;
        const size_t off_spec_otok   = need_spec_logits
            ? plan_buf(static_cast<size_t>(kT) * sizeof(int32_t)) : 0ULL;
        const size_t arena_bytes = off;

        // Check unified VRAM headroom BEFORE allocating the lazy arena (graceful fallback to K=0 on tight VRAM!)
        if (!check_unified_vram_headroom_locked(arena_bytes)) {
            return false;
        }
        if (batch_caps_.dynamic_vram_budget_bytes > 0ULL &&
            (batch_vmm_committed_bytes() + arena_bytes) > batch_caps_.dynamic_vram_budget_bytes) {
            return false;
        }

        // 1) Initialize uniform lazy 8-slot VMM `draft_kv_slab_` (`slot0_aliased = false`)
        if (!draft_kv_slab_.is_valid()) {
            const size_t chunk = VmmLazyKvArena::kDefaultChunkBytes;
            const bool force_malloc_fallback = !use_vmm_kv_;
            const size_t raw_budget = static_cast<size_t>(nemo_batch::kNemoBatchSpecMaxSlots) *
                                      paged_kv_align_up(draft_kv_slot_bytes_, kPagedKvAlignBytes);
            const size_t vmm_budget = force_malloc_fallback
                ? raw_budget
                : std::max(chunk, paged_kv_align_up_any(raw_budget, chunk));

            if (force_malloc_fallback && !check_unified_vram_headroom_locked(arena_bytes + vmm_budget)) {
                return false;
            }

            SlotStateSlabConfig dcfg{};
            dcfg.max_slots                  = nemo_batch::kNemoBatchSpecMaxSlots;
            dcfg.slot_bytes                 = draft_kv_slot_bytes_;
            dcfg.solo_slot0_alias           = nullptr; // uniform lazy VMM (`slot0_aliased = false`)
            dcfg.vram_budget_bytes          = vmm_budget;
            dcfg.vmm_chunk_bytes            = chunk;
            dcfg.device                     = 0;
            dcfg.force_cuda_malloc_fallback = force_malloc_fallback;
            if (!draft_kv_slab_.init(dcfg)) {
                return false;
            }
            draft_slab_owner_.fill(-1);
            draft_kv_slab_ptrs_dirty_ = true;
        }

        // 2) Allocate single contiguous `LazyNemoBatchSpecArena`
        if (d_batch_spec_arena_ == nullptr) {
            void* raw_ptr = nullptr;
            if (cudaMalloc(&raw_ptr, arena_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                draft_kv_slab_.reset();
                draft_slab_owner_.fill(-1);
                draft_kv_slab_ptrs_dirty_ = false;
                return false;
            }
            d_batch_spec_arena_     = static_cast<uint8_t*>(raw_ptr);
            batch_spec_arena_bytes_ = arena_bytes;

            auto* base = d_batch_spec_arena_;
            if (n_gdp_layers_ > 0) {
                batch_gdp_commit_cache_ = nemo_batch::nemo_batch_gdp_bind_commit_cache(
                    base + off_gdp_cache, n_gdp_layers_, kT, gdp_h_, gdp_d_tot_);
            }
            d_batch_tap_buf_            = reinterpret_cast<__nv_bfloat16*>(base + off_tap_buf);
            d_batch_tap_compact_        = reinterpret_cast<__nv_bfloat16*>(base + off_tap_compact);
            d_batch_ctx_proj_           = reinterpret_cast<__nv_bfloat16*>(base + off_ctx_proj);
            d_batch_ctx_kv_             = reinterpret_cast<__nv_bfloat16*>(base + off_ctx_kv);
            d_batch_draft_tok_ids_      = reinterpret_cast<int32_t*>(base + off_tok_ids);
            d_batch_draft_abs_pos_      = reinterpret_cast<int32_t*>(base + off_abs_pos);
            d_batch_draft_verify_toks_  = reinterpret_cast<int32_t*>(base + off_verify_toks);
            d_batch_draft_h_            = reinterpret_cast<__nv_bfloat16*>(base + off_h);
            d_batch_draft_norm_         = reinterpret_cast<__nv_bfloat16*>(base + off_norm);
            d_batch_draft_conv_out_     = reinterpret_cast<__nv_bfloat16*>(base + off_conv_out);
            d_batch_draft_delta_        = reinterpret_cast<__nv_bfloat16*>(base + off_delta);
            d_batch_draft_qkv_          = reinterpret_cast<__nv_bfloat16*>(base + off_qkv);
            d_batch_draft_q_            = reinterpret_cast<__nv_bfloat16*>(base + off_q);
            d_batch_draft_k_            = reinterpret_cast<__nv_bfloat16*>(base + off_k);
            d_batch_draft_v_            = reinterpret_cast<__nv_bfloat16*>(base + off_v);
            d_batch_draft_attn_out_     = reinterpret_cast<__nv_bfloat16*>(base + off_attn_out);
            d_batch_draft_gu_           = reinterpret_cast<__nv_bfloat16*>(base + off_gu);
            d_batch_draft_act_          = reinterpret_cast<__nv_bfloat16*>(base + off_act);
            d_batch_draft_sub_out_      = reinterpret_cast<__nv_bfloat16*>(base + off_sub_out);
            d_batch_sel_z_              = reinterpret_cast<__nv_bfloat16*>(base + off_sel_z);
            d_batch_sel_blk_val_        = reinterpret_cast<float*>(base + off_sel_bv);
            d_batch_sel_blk_idx_        = reinterpret_cast<int32_t*>(base + off_sel_bi);
            d_batch_sel_cand_unary_     = reinterpret_cast<float*>(base + off_sel_cu);
            d_batch_sel_cand_ids_       = reinterpret_cast<int32_t*>(base + off_sel_ci);
            d_batch_swa_part_m_         = reinterpret_cast<float*>(base + off_swa_pm);
            d_batch_swa_part_l_         = reinterpret_cast<float*>(base + off_swa_pl);
            d_batch_swa_part_o_         = reinterpret_cast<float*>(base + off_swa_po);
            d_batch_spec_draft_meta_    = reinterpret_cast<nemo_batch::NemoBatchSpecDraftMetaDevice*>(base + off_draft_meta);
            d_batch_spec_commit_meta_   = reinterpret_cast<nemo_batch::NemoBatchSpecCommitMetaDevice*>(base + off_commit_meta);
            if (need_spec_logits) {
                d_batch_spec_logits_       = reinterpret_cast<float*>(base + off_spec_logits);
                d_batch_spec_samp_blk_val_ = reinterpret_cast<float*>(base + off_spec_sbv);
                d_batch_spec_samp_blk_idx_ = reinterpret_cast<int32_t*>(base + off_spec_sbi);
                d_batch_spec_out_tok_      = reinterpret_cast<int32_t*>(base + off_spec_otok);
            }
        }

        // 3) Allocate small pinned/mapped host metadata buffers
        if (h_batch_spec_draft_meta_pinned_ == nullptr) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_batch_spec_draft_meta_pinned_),
                              sizeof(nemo_batch::NemoBatchSpecDraftMetaDevice), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&h_batch_spec_commit_meta_pinned_),
                              sizeof(nemo_batch::NemoBatchSpecCommitMetaDevice), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&h_batch_spec_verify_toks_mapped_),
                              static_cast<size_t>(kT) * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&d_batch_spec_verify_toks_mapped_, h_batch_spec_verify_toks_mapped_, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                release_batch_spec_resources_locked();
                return false;
            }
        }
        return true;
    }

    bool acquire_slot_draft_kv_slab_locked(
        int32_t sid,
        const std::array<bool, nemo_batch::kNemoBatchMaxSlots>& in_current_step
    ) {
        if (sid < 0 || sid >= batch_max_slots_configured_ || !draft_kv_slab_.is_valid()) return false;
        auto& sl = batch_slots_[static_cast<size_t>(sid)];
        if (sl.draft_kv_slab_id >= 0 && sl.draft_kv_slab_id < nemo_batch::kNemoBatchSpecMaxSlots) {
            return true;
        }

        int free_dsid = -1;
        for (int d = 0; d < nemo_batch::kNemoBatchSpecMaxSlots; ++d) {
            if (draft_slab_owner_[static_cast<size_t>(d)] < 0) {
                free_dsid = d;
                break;
            }
        }
        if (free_dsid < 0) {
            // Reclaim a draft slab owned by an inactive or non-participating slot (never steals from current step!)
            for (int d = 0; d < nemo_batch::kNemoBatchSpecMaxSlots; ++d) {
                const int32_t owner = draft_slab_owner_[static_cast<size_t>(d)];
                if (owner >= 0 && owner < batch_max_slots_configured_ &&
                    (!batch_slots_[static_cast<size_t>(owner)].active || !in_current_step[static_cast<size_t>(owner)])) {
                    release_slot_draft_kv_slab_locked(owner);
                    free_dsid = d;
                    break;
                }
            }
        }
        if (free_dsid < 0) return false;

        // Check unified VRAM headroom if acquiring this slab commits a new VMM chunk
        const auto dst = draft_kv_slab_.stats();
        if (dst.using_vmm && dst.active_slots >= dst.committed_slabs) {
            const size_t est_extra = paged_kv_align_up_any(
                dst.slot_stride_bytes, VmmLazyKvArena::kDefaultChunkBytes);
            if (!check_unified_vram_headroom_locked(est_extra) ||
                (batch_caps_.dynamic_vram_budget_bytes > 0ULL &&
                 (batch_vmm_committed_bytes() + est_extra) > batch_caps_.dynamic_vram_budget_bytes)) {
                return false;
            }
        }

        void* ptr = nullptr;
        if (!draft_kv_slab_.acquire_slot(free_dsid, ptr, /*zero_on_acquire=*/false)) {
            return false;
        }
        draft_slab_owner_[static_cast<size_t>(free_dsid)] = sid;
        sl.draft_kv_slab_id  = static_cast<int8_t>(free_dsid);
        sl.draft_kv_valid    = false;
        sl.draft_kv_pos_base = 0;
        sl.draft_kv_len      = 0;
        draft_kv_slab_ptrs_dirty_ = true;
        return true;
    }

    // Batched DFlash-2 Draft Block Forward (`n_draft_seqs <= 8`, `T_draft <= 32`) -> `d_batch_draft_verify_toks_`
    void run_dflash2_draft_batched_locked(
        int n_draft_seqs,
        int T_draft,
        int max_b_per_seq,
        cudaStream_t stream
    ) {
        using namespace nemo_batch;
        if (n_draft_seqs <= 0 || T_draft <= 0) return;

        const int H_d      = dflash_cfg_.H;
        const int I_d      = dflash_cfg_.I;
        const int Hq_d     = dflash_cfg_.Hq;
        const int Hkv_d    = dflash_cfg_.Hkv;
        const int G_d      = H_d / dflash_cfg_.conv_group_size;
        const int K_conv   = dflash_cfg_.conv_kernel_size;
        const int T_scored = T_draft - n_draft_seqs;
        const auto* d_meta = d_batch_spec_draft_meta_;

        // 1) Pack `[anchor_i, MASK...]` + `abs_pos`
        launch_nemo_batch_dflash2_pack_draft_inputs(
            d_meta->draft_anchor_tok, d_meta->draft_start_pos, d_meta->draft_row_start,
            d_batch_draft_tok_ids_, d_batch_draft_abs_pos_,
            n_draft_seqs, T_draft, dflash_cfg_.mask_token_id, stream);

        // 2) Embed lookup + Layer-0 RMSNorm
        const float* norm0_w   = (dflash_cfg_.n_layers > 0) ? dflash_layers_[0].input_norm_w : nullptr;
        __nv_bfloat16* x_norm0 = (dflash_cfg_.n_layers > 0) ? d_batch_draft_norm_ : nullptr;
        if (vb1_embed_ && H_d == H_) {
            nemo_launch::launch_vb1_batch_dflash2_embed_norm0(
                vb1_embed_.get(), norm0_w, d_batch_draft_tok_ids_,
                d_batch_draft_h_, x_norm0, T_draft, dflash_cfg_.rms_norm_eps, stream);
        } else {
            launch_nemo_batch_dflash2_embed_norm0(
                d_embed_w_, norm0_w, d_batch_draft_tok_ids_,
                d_batch_draft_h_, x_norm0,
                T_draft, H_d, V_, dflash_cfg_.rms_norm_eps, stream);
        }

        // 3) Varlen DFlash-2 Layers (K_conv in {2, 4}, RoPE / NoPE per layer, SWA reading `draft_kv_slab_`)
        for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
            const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];

            nemo_launch::launch_dflash2_bf16_linear_b16(
                d_batch_draft_norm_, DL.attn_conv_proj, d_batch_draft_delta_,
                T_draft, 2 * K_conv * G_d, H_d, stream);
            launch_nemo_batch_dflash2_dyn_conv_varlen(
                d_batch_draft_norm_, DL.attn_conv_base, d_batch_draft_delta_, d_batch_draft_conv_out_,
                d_meta->draft_row_start, n_draft_seqs, T_draft, H_d,
                dflash_cfg_.conv_group_size, /*side=*/0, K_conv, stream);

            run_dflash2_linear(d_batch_draft_conv_out_, DL.qkv, d_batch_draft_qkv_, T_draft, stream);
            launch_nemo_batch_dflash2_qkv_prep_block(
                d_batch_draft_qkv_, DL.q_norm_w, DL.k_norm_w, d_batch_draft_abs_pos_,
                d_batch_draft_q_, d_batch_draft_k_, d_batch_draft_v_,
                T_draft, Hq_d, Hkv_d, dflash_cfg_.rope_theta, dflash_cfg_.rms_norm_eps,
                DL.apply_rope, stream);

            launch_nemo_batch_dflash2_swa_attn_varlen(
                d_batch_draft_q_, draft_kv_slab_.d_slot_ptrs(),
                d_batch_draft_k_, d_batch_draft_v_, d_batch_draft_attn_out_,
                d_meta->draft_slot_id, d_meta->draft_row_start, d_meta->draft_start_pos,
                n_draft_seqs, T_draft, max_b_per_seq,
                Hq_d, Hkv_d,
                batch_dflash_window_[static_cast<size_t>(l)],
                batch_dflash_rcap_[static_cast<size_t>(l)],
                batch_dflash_layer_elem_off_[static_cast<size_t>(l)],
                DL.apply_rope, stream, d_meta->draft_kv_pos_base,
                d_batch_swa_part_m_, d_batch_swa_part_l_, d_batch_swa_part_o_,
                kNemoBatchDFlash2SwaSplits);

            run_dflash2_linear(d_batch_draft_attn_out_, DL.o_proj, d_batch_draft_sub_out_, T_draft, stream);
            launch_nemo_batch_dflash2_conv_res_norm_bf16(
                d_batch_draft_sub_out_, DL.attn_conv_base, d_batch_draft_delta_, d_batch_draft_h_,
                DL.post_attn_norm_w, d_batch_draft_norm_,
                d_meta->draft_row_start, n_draft_seqs, T_draft, H_d,
                dflash_cfg_.conv_group_size, /*side=*/1, dflash_cfg_.rms_norm_eps, K_conv,
                /*compact_skip_anchors=*/false, stream);

            nemo_launch::launch_dflash2_bf16_linear_b16(
                d_batch_draft_norm_, DL.mlp_conv_proj, d_batch_draft_delta_,
                T_draft, 2 * K_conv * G_d, H_d, stream);
            launch_nemo_batch_dflash2_dyn_conv_varlen(
                d_batch_draft_norm_, DL.mlp_conv_base, d_batch_draft_delta_, d_batch_draft_conv_out_,
                d_meta->draft_row_start, n_draft_seqs, T_draft, H_d,
                dflash_cfg_.conv_group_size, /*side=*/0, K_conv, stream);

            if (DL.gate_up.is_nvfp4 && H_d >= 256 && ((H_d & 255) == 0)) {
                nemo_launch::launch_dflash2_nvfp4_gate_up_swiglu(
                    d_batch_draft_conv_out_,
                    reinterpret_cast<const uint64_t*>(DL.gate_up.q4), DL.gate_up.s1, DL.gate_up.s2,
                    d_batch_draft_act_, T_draft, I_d, H_d, stream);
            } else {
                run_dflash2_linear(d_batch_draft_conv_out_, DL.gate_up, d_batch_draft_gu_, T_draft, stream);
                nemo_launch::launch_swiglu_packed_bf16(d_batch_draft_gu_, d_batch_draft_act_, T_draft, I_d, stream);
            }
            run_dflash2_linear(d_batch_draft_act_, DL.down_proj, d_batch_draft_sub_out_, T_draft, stream);

            const bool is_last = (l + 1 == dflash_cfg_.n_layers);
            const float* next_norm_w = is_last
                ? dflash_final_norm_
                : dflash_layers_[static_cast<size_t>(l + 1)].input_norm_w;
            launch_nemo_batch_dflash2_conv_res_norm_bf16(
                d_batch_draft_sub_out_, DL.mlp_conv_base, d_batch_draft_delta_, d_batch_draft_h_,
                next_norm_w, d_batch_draft_norm_,
                d_meta->draft_row_start, n_draft_seqs, T_draft, H_d,
                dflash_cfg_.conv_group_size, /*side=*/1, dflash_cfg_.rms_norm_eps, K_conv,
                /*compact_skip_anchors=*/is_last, stream);
        }

        // 4) Draft Head (`NVFP4 Top-48K` or full EXL3) + Parallel Multi-Seq Bilinear Candidate Selector
        if (T_scored <= 0) return;
        const bool use_dh48k = dflash_cfg_.has_draft_head && (dflash_draft_head_q4_ != nullptr);
        const int  V_draft_eff = use_dh48k ? dflash_cfg_.draft_head_vocab_size : V_;
        const int32_t* draft_vocab_ids = use_dh48k ? dflash_draft_head_vocab_ids_ : nullptr;
        float* draft_logits_ptr = (d_batch_spec_logits_ != nullptr && T_scored > logits_rows_)
            ? d_batch_spec_logits_
            : d_logits_;

        if (use_dh48k) {
            nemo_launch::launch_dflash2_nvfp4_draft_head_logits(
                d_batch_draft_norm_, dflash_draft_head_q4_, dflash_draft_head_s1_, dflash_draft_head_s2_,
                draft_logits_ptr, T_scored, V_draft_eff, H_d, /*output_multiplier=*/1.0f, stream);
        } else {
            run_lm_head_bf16_f32(d_batch_draft_norm_, draft_logits_ptr, T_scored, H_d, stream);
        }

        nemo_launch::launch_dflash2_bf16_linear_b16(
            d_batch_draft_norm_, dflash_sel_hidden_proj_, d_batch_sel_z_,
            T_scored, dflash_cfg_.selector_rank, H_d, stream);

        launch_nemo_batch_dflash2_selector_topk(
            draft_logits_ptr, d_batch_sel_blk_val_, d_batch_sel_blk_idx_,
            d_batch_sel_cand_unary_, d_batch_sel_cand_ids_,
            T_scored, dflash_cfg_.selector_top_k, V_draft_eff, stream,
            draft_vocab_ids, dflash_sel_succ_cb_, dflash_cfg_.selector_rank);

        launch_nemo_batch_dflash2_selector_walk(
            d_meta->draft_anchor_tok, d_meta->draft_row_start,
            d_batch_sel_cand_ids_, d_batch_sel_cand_unary_,
            d_batch_sel_z_, dflash_sel_pred_cb_, dflash_sel_succ_cb_,
            d_batch_draft_verify_toks_,
            n_draft_seqs, dflash_cfg_.selector_top_k, dflash_cfg_.selector_rank, V_,
            /*scored_is_compacted=*/true, stream);
    }

    // Track D D3b A1 (`OPTC_NANO_BATCH_DRAFT_GRAPH`): Capture batched DFlash-2 draft CUDA Graph
    // keyed by `(T_draft<<16)|(n_draft_seqs<<8)|max_b_per_seq` (cap 64) with safe dummy `slot=-1`
    // metadata BEFORE uploading real step inputs.
    cudaGraphExec_t ensure_batch_draft_graph_locked(
        int n_draft_seqs,
        int T_draft,
        int max_b_per_seq
    ) {
        using namespace nemo_batch;
        if (n_draft_seqs <= 0 || n_draft_seqs > kNemoBatchSpecMaxSlots ||
            T_draft <= 0 || T_draft > kNemoBatchSpecMaxTokens ||
            max_b_per_seq <= 0 || max_b_per_seq > kNemoBatchSpecMaxTokens ||
            d_batch_spec_arena_ == nullptr || !draft_kv_slab_.is_valid()) {
            return nullptr;
        }
        if (batch_graph_spec_arena_      != d_batch_spec_arena_ ||
            batch_graph_draft_slab_ptrs_ != draft_kv_slab_.d_slot_ptrs() ||
            batch_graph_spec_logits_     != d_batch_spec_logits_) {
            destroy_batch_spec_graphs();
            batch_graph_spec_arena_      = d_batch_spec_arena_;
            batch_graph_draft_slab_ptrs_ = draft_kv_slab_.d_slot_ptrs();
            batch_graph_spec_logits_     = d_batch_spec_logits_;
        }

        const uint32_t gkey = (static_cast<uint32_t>(T_draft) << 16)
                            | (static_cast<uint32_t>(n_draft_seqs) << 8)
                            | static_cast<uint32_t>(max_b_per_seq);
        auto it = batch_draft_graphs_.find(gkey);
        if (it != batch_draft_graphs_.end()) return it->second;
        if (batch_draft_graphs_.size() >= 64) return nullptr;

        // Safe dummy `slot = -1` metadata in heap temp so pinned real step metadata is never clobbered!
        auto dummy_dmeta = std::make_unique<NemoBatchSpecDraftMetaDevice>();
        std::memset(dummy_dmeta.get(), 0, sizeof(NemoBatchSpecDraftMetaDevice));
        for (int s = 0; s < kNemoBatchSpecMaxSlots; ++s) {
            dummy_dmeta->draft_slot_id[s]          = -1;
            dummy_dmeta->verify_draft_row_start[s] = -1;
        }
        const int base_len = T_draft / n_draft_seqs;
        const int rem_len  = T_draft % n_draft_seqs;
        dummy_dmeta->draft_row_start[0] = 0;
        for (int s = 0; s < n_draft_seqs; ++s) {
            dummy_dmeta->draft_row_start[s + 1] =
                dummy_dmeta->draft_row_start[s] + base_len + (s < rem_len ? 1 : 0);
        }
        OPTC_CK(cudaMemcpyAsync(d_batch_spec_draft_meta_, dummy_dmeta.get(),
                                sizeof(NemoBatchSpecDraftMetaDevice), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaStreamSynchronize(st_main_));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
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
        run_dflash2_draft_batched_locked(n_draft_seqs, T_draft, max_b_per_seq, st_main_);
        OPTC_CK(cudaStreamEndCapture(st_main_, &graph));
        cap_guard.active = false;
        OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));
        batch_draft_graphs_[gkey] = exec;
        OPTC_CK(cudaStreamSynchronize(st_main_));
        return exec;
    }

    // Track D D3b A1 (`OPTC_NANO_BATCH_SPEC_GRAPH`): Capture read-only batched spec verify CUDA Graph
    // wrapping `launch_nemo_batch_spec_scatter_verify_toks` + `forward_target_batch(..., spec_read_only=true, capture_taps=true)`!
    // Keyed by `(T_verify<<12)|(n_decode_ops<<4)|(sparse_mode<<2)|(has_draft<<1)|cold_kv_active` (cap 64).
    // Zero PLE dependency -> Draft Graph + Verify Graph launch back-to-back on `st_main_` with 1 total host wait!
    cudaGraphExec_t ensure_batch_spec_verify_graph_locked(
        int T_verify,
        int n_decode_ops,
        bool sparse_mode,
        bool has_draft,
        bool cold_kv_active,
        const nemo_batch::NemoBatchKvPoolDesc& kv_desc
    ) {
        using namespace nemo_batch;
        if (T_verify <= 0 || T_verify > kNemoBatchSpecMaxTokens ||
            n_decode_ops <= 0 || n_decode_ops > kNemoBatchSpecMaxSlots ||
            d_batch_spec_arena_ == nullptr) {
            return nullptr;
        }
        if (batch_graph_kv_pool_base_ != kv_desc.pool_base ||
            batch_graph_block_tables_ != kv_desc.d_block_tables ||
            batch_graph_max_slots_    != kv_desc.max_slots ||
            batch_graph_bt_stride_    != kv_desc.bt_stride ||
            batch_graph_slab_ptrs_    != slab_desc_.d_slot_ptrs ||
            batch_graph_kv_mode_      != batch_kv_mode_ ||
            batch_graph_cold_kv_      != batch_cold_kv_.get()) {
            destroy_batch_graphs();
            batch_graph_kv_pool_base_ = kv_desc.pool_base;
            batch_graph_block_tables_ = kv_desc.d_block_tables;
            batch_graph_max_slots_    = kv_desc.max_slots;
            batch_graph_bt_stride_    = kv_desc.bt_stride;
            batch_graph_slab_ptrs_    = slab_desc_.d_slot_ptrs;
            batch_graph_kv_mode_      = batch_kv_mode_;
            batch_graph_cold_kv_      = batch_cold_kv_.get();
        }
        if (batch_graph_spec_arena_      != d_batch_spec_arena_ ||
            batch_graph_draft_slab_ptrs_ != draft_kv_slab_.d_slot_ptrs() ||
            batch_graph_spec_logits_     != d_batch_spec_logits_) {
            destroy_batch_spec_graphs();
            batch_graph_spec_arena_      = d_batch_spec_arena_;
            batch_graph_draft_slab_ptrs_ = draft_kv_slab_.d_slot_ptrs();
            batch_graph_spec_logits_     = d_batch_spec_logits_;
        }

        const uint32_t gkey = (static_cast<uint32_t>(T_verify) << 12)
                            | (static_cast<uint32_t>(n_decode_ops) << 4)
                            | (sparse_mode ? 4u : 0u)
                            | (has_draft ? 2u : 0u)
                            | (cold_kv_active ? 1u : 0u);
        auto it = batch_spec_verify_graphs_.find(gkey);
        if (it != batch_spec_verify_graphs_.end()) return it->second;
        if (batch_spec_verify_graphs_.size() >= 64) return nullptr;

        // Safe dummy `slot = -1` descriptors in heap temps so pinned real step inputs are untouched!
        auto dummy_dmeta = std::make_unique<NemoBatchSpecDraftMetaDevice>();
        std::memset(dummy_dmeta.get(), 0, sizeof(NemoBatchSpecDraftMetaDevice));
        for (int s = 0; s < kNemoBatchSpecMaxSlots; ++s) {
            dummy_dmeta->draft_slot_id[s]          = -1;
            dummy_dmeta->verify_draft_row_start[s] = -1;
        }
        dummy_dmeta->verify_row_start[n_decode_ops] = T_verify;

        auto dummy_desc = std::make_unique<NemoBatchStepDescDevice>();
        std::memset(dummy_desc.get(), 0, sizeof(NemoBatchStepDescDevice));
        for (int r = 0; r < kNemoBatchMaxTokBudget; ++r) {
            dummy_desc->row_slot_ids[r] = -1;
            dummy_desc->row_pos_ids[r]  = -1;
        }
        for (int s = 0; s < kNemoBatchMaxSlots; ++s) {
            dummy_desc->seq_slot_ids[s]  = -1;
            dummy_desc->emit_slot_ids[s] = -1;
        }
        dummy_desc->n_rows = T_verify;
        dummy_desc->n_seqs = n_decode_ops;
        dummy_desc->n_emit = T_verify;

        OPTC_CK(cudaMemcpyAsync(d_batch_spec_draft_meta_, dummy_dmeta.get(),
                                sizeof(NemoBatchSpecDraftMetaDevice), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_step_desc_, dummy_desc.get(),
                                sizeof(NemoBatchStepDescDevice), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemsetAsync(d_tok_in_, 0, static_cast<size_t>(T_verify) * sizeof(int32_t), st_main_));
        OPTC_CK(cudaMemsetAsync(d_batch_sp_, 0,
                                static_cast<size_t>(T_verify) * sizeof(NemoBatchSampleParamsDevice), st_main_));
        OPTC_CK(cudaMemsetAsync(d_batch_pen_row_offsets_, 0,
                                static_cast<size_t>(kNemoBatchMaxSlots + 1) * sizeof(int32_t), st_main_));
        OPTC_CK(cudaMemsetAsync(d_batch_pen_use_pen_, 0,
                                static_cast<size_t>(kNemoBatchMaxSlots) * sizeof(int32_t), st_main_));
        OPTC_CK(cudaMemsetAsync(d_batch_pen_overflow_flags_, 0,
                                static_cast<size_t>(kNemoBatchMaxSlots) * sizeof(int32_t), st_main_));
        batch_pen_device_zeroed_ = true;
        OPTC_CK(cudaStreamSynchronize(st_main_));

        NemoBatchPenaltyCsrDesc graph_csr{};
        graph_csr.entries     = d_batch_pen_entries_;
        graph_csr.row_offsets = d_batch_pen_row_offsets_;
        graph_csr.use_pen     = d_batch_pen_use_pen_;
        graph_csr.overflow    = d_batch_pen_overflow_flags_;

        const int graph_max_pos = sparse_mode ? max_ctx_ : 0;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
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
        launch_nemo_batch_spec_scatter_verify_toks(
            d_batch_spec_draft_meta_->verify_row_start,
            d_batch_spec_draft_meta_->verify_anchor_tok,
            d_batch_spec_draft_meta_->verify_draft_row_start,
            has_draft ? d_batch_draft_verify_toks_ : nullptr,
            d_tok_in_, d_batch_spec_verify_toks_mapped_,
            n_decode_ops, T_verify, V_, st_main_);
        forward_target_batch(
            T_verify, n_decode_ops, T_verify, /*is_decode=*/false, graph_max_pos,
            kv_desc, graph_csr, d_batch_out_tok_mapped_, st_main_,
            /*spec_read_only=*/true, /*capture_taps=*/true);
        OPTC_CK(cudaStreamEndCapture(st_main_, &graph));
        cap_guard.active = false;
        OPTC_CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OPTC_CK(cudaGraphDestroy(graph));
        batch_spec_verify_graphs_[gkey] = exec;
        OPTC_CK(cudaStreamSynchronize(st_main_));
        return exec;
    }

    // Compact accepted BF16 target taps -> fc + hidden_norm -> multi-layer KV slice -> varlen `draft_kv_slab_` ingest
    void dflash2_ingest_ctx_kv_batched_locked(
        int n_ingest_seqs,
        int T_acc,
        cudaStream_t stream
    ) {
        using namespace nemo_batch;
        if (n_ingest_seqs <= 0 || T_acc <= 0 || !draft_kv_slab_.is_valid()) return;

        const int n_taps = static_cast<int>(dflash_cfg_.target_layer_ids.size());
        const int H_d    = dflash_cfg_.H;
        const int Hkv_d  = dflash_cfg_.Hkv;
        const int c_q    = dflash_cfg_.Hq * dflash_cfg_.D;
        const int c_kv   = 2 * Hkv_d * dflash_cfg_.D;
        const auto* d_cm = d_batch_spec_commit_meta_;

        launch_nemo_batch_gather_taps_bf16(
            d_batch_tap_buf_, d_cm->gather_src_rows, d_batch_tap_compact_,
            T_acc, n_taps * H_, stream);

        run_dflash2_linear(d_batch_tap_compact_, dflash_fc_, d_batch_ctx_proj_, T_acc, stream);
        nemo_launch::launch_dflash2_rmsnorm_bf16_f32w(
            d_batch_ctx_proj_, dflash_hidden_norm_, d_batch_ctx_proj_,
            T_acc, H_d, dflash_cfg_.rms_norm_eps, stream);

        bool all_nvfp4 = (dflash_cfg_.n_layers > 0 && dflash_cfg_.n_layers <= nemo_launch::kDFlash2MaxLayers);
        if (all_nvfp4) {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                if (!dflash_layers_[static_cast<size_t>(l)].qkv.is_nvfp4) {
                    all_nvfp4 = false;
                    break;
                }
            }
        }
        if (all_nvfp4) {
            nemo_launch::DFlash2Nvfp4KvSliceBatchDesc kv_slice_desc{};
            kv_slice_desc.n_layers = dflash_cfg_.n_layers;
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LinearW& qkv = dflash_layers_[static_cast<size_t>(l)].qkv;
                kv_slice_desc.W_q4[l] = reinterpret_cast<const uint64_t*>(
                    qkv.q4 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv.K >> 1));
                kv_slice_desc.W_s1[l] = qkv.s1 + static_cast<size_t>(c_q) * static_cast<size_t>(qkv.K >> 4);
                kv_slice_desc.W_s2[l] = qkv.s2;
            }
            nemo_launch::launch_dflash2_nvfp4_batched_kv_slice(
                d_batch_ctx_proj_, kv_slice_desc, d_batch_ctx_kv_, T_acc, c_kv, H_d, stream);
        } else {
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                __nv_bfloat16* y_l = d_batch_ctx_kv_ + static_cast<size_t>(l) * static_cast<size_t>(T_acc) * c_kv;
                run_dflash2_linear_kv_slice(d_batch_ctx_proj_, DL.qkv, y_l, T_acc, stream);
            }
        }

        launch_nemo_batch_dflash2_ingest_ctx_kv_varlen(
            d_batch_ctx_kv_, batch_dflash_ingest_desc_, draft_kv_slab_.d_slot_ptrs(),
            d_cm->ingest_slot_id, d_cm->ingest_row_start, d_cm->ingest_start_pos,
            n_ingest_seqs, T_acc, stream);
    }

    // Complete PR #39 Batched Speculation Step (`c = 2..8`, mixed-slot CSR, P0-6 lookahead KV guard,
    // 1-step warm-in, read-only GDP verify + 1-launch commit, `<think>` mid-burst handling, Protocol A TVD=0).
    // Returns `false` ONLY if lazy spec arena/slab cannot fit in VRAM (caller falls back cleanly to K=0 decode!).
    bool run_batched_spec_step_locked(
        const BatchStepPlan& plan,
        const std::array<bool, nemo_batch::kNemoBatchMaxSlots>& op_failed,
        const std::array<std::string, nemo_batch::kNemoBatchMaxSlots>& op_err,
        const std::array<int32_t, nemo_batch::kNemoBatchMaxSlots>& decode_op_indices,
        int n_decode_ops,
        const nemo_batch::NemoBatchKvPoolDesc& kv_desc,
        BatchStepResult& res
    ) {
        using namespace nemo_batch;
        const int max_k_cfg = std::min(15, std::max(0, dflash_cfg_.block_size - 1));

        // (a) Count spec-eligible slots (can draft K_i > 0 OR need 1-step warm-in) BEFORE
        // allocating any spec arena/slabs; if 0 eligible, return false immediately so the
        // normal bucketed CUDA-graph decode path runs with 0 B spec VRAM.
        int n_spec_eligible = 0;
        for (int r = 0; r < n_decode_ops; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            // Continuity guard: invalidate DFlash-2 draft KV if position has a gap.
            if (sl.draft_kv_valid &&
                (sl.draft_kv_slab_id < 0 || op.start_pos != (sl.draft_kv_pos_base + sl.draft_kv_len))) {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
            }
            const bool wrap_active = (sl.pending_wrap_pos < sl.pending_wrap_ids.size());
            if (!op.allow_spec || sl.use_pen || wrap_active || op.max_emit_tokens < 2) {
                continue;
            }
            const int rem_ctx  = std::max(0, max_ctx_ - op.start_pos - 1);
            const int rem_gen  = std::max(0, sl.max_gen - sl.gen_n - 1);
            const int rem_emit = std::max(0, op.max_emit_tokens - 1);
            if (std::min({plan.spec_draft_k, max_k_cfg, rem_ctx, rem_gen, rem_emit}) > 0) {
                ++n_spec_eligible;
            }
        }
        if (n_spec_eligible == 0) {
            return false;
        }

        // (b) Reserve ALL mandatory 1-token decode pages (`start_pos + 1`) FIRST with
        // `allow_evict_draft = true`, BEFORE allocating spec resources, so draft eviction
        // can never happen mid-step after spec buffers are bound.
        std::array<bool, kNemoBatchMaxSlots> spec_bt_dirty{};
        auto sync_spec_bt_dirty = [&]() {
            if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                    if (spec_bt_dirty[static_cast<size_t>(sid)]) {
                        OPTC_CK(qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_) ? cudaSuccess : cudaErrorUnknown);
                        spec_bt_dirty[static_cast<size_t>(sid)] = false;
                    }
                }
            }
        };

        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t pages_needed = (op.start_pos + 1 + kKvPageTokens - 1) / kKvPageTokens;
                if (pages_needed > sl.num_qsa_pages) {
                    const int32_t delta = pages_needed - sl.num_qsa_pages;
                    if (!ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/true)) {
                        sync_spec_bt_dirty();
                        return false;
                    }
                    std::vector<int32_t> new_pages;
                    if (!qsa_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                        sync_spec_bt_dirty();
                        return false;
                    }
                    const int32_t lease_unmat = (sl.lease_id != 0ULL)
                        ? std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized)
                        : 0;
                    const int32_t covered = std::min<int32_t>(delta, lease_unmat);
                    sl.num_qsa_pages += delta;
                    if (sl.lease_id != 0ULL) sl.lease_materialized += covered;
                    spec_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                }
                const int32_t lp = op.start_pos / kKvPageTokens;
                if (lp <= sl.registered_blocks - 1) {
                    const auto bt_before = qsa_kv_pool_.slot_block_table_copy(op.slot_id);
                    const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                        ? bt_before[static_cast<size_t>(lp)] : -1;
                    if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                        !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/true)) {
                        sync_spec_bt_dirty();
                        return false;
                    }
                    const int32_t wp = qsa_kv_pool_.ensure_writable_page(op.slot_id, lp, st_main_, sl.lease_id);
                    if (wp < 0) {
                        sync_spec_bt_dirty();
                        return false;
                    }
                    if (wp != old_pid) {
                        spec_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                    }
                }
            }
            sync_spec_bt_dirty();
        }

        // (c) Allocate lazy spec arena + draft KV slab after eligibility & mandatory 1-token pages succeed.
        if (!ensure_batch_spec_resources_locked()) {
            return false;
        }

        const int n_ops = static_cast<int>(plan.seq_ops.size());
        std::array<bool, kNemoBatchMaxSlots> in_current_step{};
        for (int r = 0; r < n_decode_ops; ++r) {
            const auto& op = plan.seq_ops[static_cast<size_t>(decode_op_indices[static_cast<size_t>(r)])];
            if (op.slot_id >= 0 && op.slot_id < batch_max_slots_configured_) {
                in_current_step[static_cast<size_t>(op.slot_id)] = true;
            }
        }

        // (d) Acquire `draft_kv_slab_` (eligible non-penalty slots), compute per-slot `K_i`,
        // and P0-6 lookahead QSA KV alloc (STRICTLY `allow_evict_draft = false`!).
        std::array<int32_t, kNemoBatchSpecMaxSlots> slot_k{};
        int total_k_budget        = kNemoBatchSpecMaxTokens - n_decode_ops;
        int n_active_spec_or_warm = 0;

        for (int r = 0; r < n_decode_ops; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            const bool wrap_active = (sl.pending_wrap_pos < sl.pending_wrap_ids.size());

            // Permanent penalty / non-spec slots never speculate -> skip draft_kv_slab_ to save 20.3 MiB/slot!
            if (op.allow_spec && !sl.use_pen && !wrap_active && op.max_emit_tokens >= 2) {
                (void)acquire_slot_draft_kv_slab_locked(op.slot_id, in_current_step);
            }

            int ki = (op.allow_spec && !sl.use_pen && !wrap_active && op.max_emit_tokens >= 2 &&
                      sl.draft_kv_slab_id >= 0 && sl.draft_kv_valid)
                ? std::min(plan.spec_draft_k, max_k_cfg)
                : 0;
            if (ki > 0) {
                const int rem_ctx  = std::max(0, max_ctx_ - op.start_pos - 1);
                const int rem_gen  = std::max(0, sl.max_gen - sl.gen_n - 1);
                const int rem_emit = std::max(0, op.max_emit_tokens - 1);
                ki = std::min({ki, rem_ctx, rem_gen, rem_emit, total_k_budget});
            }

            // P0-6 Safe Speculative Lookahead QSA Page Allocation (NEVER evict draft; clamp `ki` on decline!)
            if (ki > 0 && n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                auto clamp_k_to_current_pages = [&]() noexcept {
                    const int avail_tok = sl.num_qsa_pages * kKvPageTokens - op.start_pos - 1;
                    ki = std::max(0, std::min(ki, avail_tok));
                };

                const int32_t pages_needed = (op.start_pos + 1 + ki + kKvPageTokens - 1) / kKvPageTokens;
                if (pages_needed > sl.num_qsa_pages) {
                    const int32_t delta = pages_needed - sl.num_qsa_pages;
                    // Allocate atomically via `alloc_pages_for_slot` (without pre-extending `sl.lease_id`)
                    // so a declined lookahead commit leaves ZERO unused lease delta behind.
                    bool alloc_ok = ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/false);
                    if (alloc_ok) {
                        std::vector<int32_t> new_pages;
                        if (qsa_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                            const int32_t lease_unmat = (sl.lease_id != 0ULL)
                                ? std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized)
                                : 0;
                            const int32_t covered = std::min<int32_t>(delta, lease_unmat);
                            sl.num_qsa_pages += delta;
                            if (sl.lease_id != 0ULL) sl.lease_materialized += covered;
                            spec_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                        } else {
                            alloc_ok = false;
                        }
                    }
                    if (!alloc_ok) {
                        clamp_k_to_current_pages();
                    }
                }

                // CoW writable guard on speculative lookahead pages touching shared registered prefix pages
                if (ki > 0) {
                    const int32_t first_lp = op.start_pos / kKvPageTokens;
                    const int32_t last_lp  = (op.start_pos + ki) / kKvPageTokens;
                    const int32_t cow_lim  = std::min(last_lp, sl.registered_blocks - 1);
                    if (first_lp <= cow_lim) {
                        const auto bt_before = qsa_kv_pool_.slot_block_table_copy(op.slot_id);
                        for (int32_t lp = first_lp; lp <= cow_lim; ++lp) {
                            const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                                ? bt_before[static_cast<size_t>(lp)] : -1;
                            if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                                !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/false)) {
                                const int safe_tok = lp * kKvPageTokens - op.start_pos - 1;
                                ki = std::max(0, std::min(ki, safe_tok));
                                break;
                            }
                            const int32_t wp = qsa_kv_pool_.ensure_writable_page(op.slot_id, lp, st_main_, sl.lease_id);
                            if (wp < 0) {
                                const int safe_tok = lp * kKvPageTokens - op.start_pos - 1;
                                ki = std::max(0, std::min(ki, safe_tok));
                                break;
                            }
                            if (wp != old_pid) {
                                spec_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                            }
                        }
                    }
                }
            }

            if (ki > 0 || (op.allow_spec && !sl.use_pen && !wrap_active && op.max_emit_tokens >= 2 &&
                           sl.draft_kv_slab_id >= 0)) {
                ++n_active_spec_or_warm;
            }
            slot_k[static_cast<size_t>(r)] = ki;
            total_k_budget -= ki;
        }

        sync_spec_bt_dirty();
        if (draft_kv_slab_ptrs_dirty_ && draft_kv_slab_.is_valid()) {
            OPTC_CK(draft_kv_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
            draft_kv_slab_ptrs_dirty_ = false;
        }

        // (e) Defensive guard: fall back cleanly to normal decode if no slot can draft/warm or spec buffers are null.
        if (n_active_spec_or_warm == 0 ||
            d_batch_spec_arena_ == nullptr ||
            !draft_kv_slab_.is_valid() ||
            h_batch_spec_draft_meta_pinned_ == nullptr ||
            h_batch_spec_commit_meta_pinned_ == nullptr ||
            h_batch_spec_verify_toks_mapped_ == nullptr) {
            return false;
        }

        // 2) Pack Draft CSR + Verify CSR + Sampling Params + Sparse Penalties (ONLY for K_i==0 penalty rows!)
        auto& dmeta = *h_batch_spec_draft_meta_pinned_;
        std::memset(&dmeta, 0, sizeof(dmeta));
        auto& desc  = *h_batch_step_desc_pinned_;
        std::memset(&desc, 0, sizeof(desc));
        for (int i = 0; i < kNemoBatchMaxTokBudget; ++i) desc.row_slot_ids[i] = -1;
        for (int s = 0; s < kNemoBatchMaxSlots; ++s) {
            desc.seq_slot_ids[s]  = -1;
            desc.emit_slot_ids[s] = -1;
        }

        int n_draft_seqs  = 0;
        int d_row         = 0;
        int max_b_per_seq = 0;
        int v_row         = 0;
        int max_pos_step  = 0;

        for (int r = 0; r < n_decode_ops; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int ki   = slot_k[static_cast<size_t>(r)];
            int32_t anchor = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
            if (anchor < 0 || anchor >= V_) anchor = 0;

            dmeta.verify_row_start[r]  = v_row;
            dmeta.verify_anchor_tok[r] = anchor;
            if (ki > 0) {
                const int ds = n_draft_seqs++;
                dmeta.draft_slot_id[ds]       = static_cast<int32_t>(sl.draft_kv_slab_id);
                dmeta.draft_row_start[ds]     = d_row;
                dmeta.draft_start_pos[ds]     = op.start_pos;
                dmeta.draft_kv_pos_base[ds]   = sl.draft_kv_pos_base;
                dmeta.draft_anchor_tok[ds]    = anchor;
                dmeta.verify_draft_row_start[r] = d_row;
                d_row += (1 + ki);
                if (1 + ki > max_b_per_seq) max_b_per_seq = 1 + ki;
            } else {
                dmeta.verify_draft_row_start[r] = -1;
            }

            desc.seq_slot_ids[r]    = op.slot_id;
            desc.seq_row_offsets[r] = v_row;
            desc.seq_row_lens[r]    = 1 + ki;
            for (int j = 0; j <= ki; ++j) {
                const int row_idx = v_row + j;
                const int32_t pos = op.start_pos + j;
                desc.row_slot_ids[row_idx]     = op.slot_id;
                desc.row_pos_ids[row_idx]      = pos;
                desc.emit_row_indices[row_idx] = row_idx;
                desc.emit_slot_ids[row_idx]    = op.slot_id;
                desc.emit_pos_ids[row_idx]     = pos;
                h_batch_sp_pinned_[row_idx]     = sl.sample_params;
                h_batch_sp_pinned_[row_idx].pos = pos;
                if (pos > max_pos_step) max_pos_step = pos;
            }
            v_row += (1 + ki);
        }
        dmeta.draft_row_start[n_draft_seqs] = d_row;
        dmeta.verify_row_start[n_decode_ops] = v_row;
        desc.seq_row_offsets[n_decode_ops] = v_row;
        desc.n_rows = v_row;
        desc.n_seqs = n_decode_ops;
        desc.n_emit = v_row;
        const int T_draft  = d_row;
        const int T_verify = v_row;

        std::vector<NemoBatchPenaltyEntry> pen_entries;
        std::array<int32_t, kNemoBatchMaxSlots + 1> pen_row_offsets{};
        std::array<int32_t, kNemoBatchMaxSlots>     pen_use_pen{};
        std::array<int32_t, kNemoBatchMaxSlots>     pen_overflow{};
        pack_sparse_penalties_to_host(
            desc.emit_slot_ids, T_verify, pen_entries, pen_row_offsets, pen_use_pen, pen_overflow);
        // Defensive guarantee: `use_pen[e] == 1` ONLY on `K_i == 0` rows
        for (int r = 0; r < n_decode_ops; ++r) {
            if (slot_k[static_cast<size_t>(r)] > 0) {
                const int r0 = dmeta.verify_row_start[r];
                const int r1 = dmeta.verify_row_start[r + 1];
                for (int e = r0; e < r1; ++e) {
                    pen_use_pen[static_cast<size_t>(e)]  = 0;
                    pen_overflow[static_cast<size_t>(e)] = 0;
                }
            }
        }

        // 3) Capture/validate Draft & Verify CUDA Graphs BEFORE uploading real step inputs,
        //    then upload metadata + launch Draft & Verify back-to-back on `st_main_` (1 host wait total!)
        const bool has_draft         = (n_draft_seqs > 0);
        const bool sparse_mode       = (max_pos_step >= idx_budget_);
        const bool cold_kv_active    = cold_kv_enabled_ && (batch_cold_kv_ != nullptr) && (batch_cold_blks_per_slot_ > 0);
        const bool pen_exceeds_graph = (pen_entries.size() > static_cast<size_t>(kNemoBatchGraphPenEntriesCap));

        cudaGraphExec_t draft_exec = nullptr;
        if (has_draft && !optc_nemo_batch_no_graph() && optc_nemo_batch_draft_graph()) {
            draft_exec = ensure_batch_draft_graph_locked(n_draft_seqs, T_draft, max_b_per_seq);
        }
        cudaGraphExec_t verify_exec = nullptr;
        if (!pen_exceeds_graph && !optc_nemo_batch_no_graph() && optc_nemo_batch_spec_graph() &&
            !batch_cold_kv_tier3_active()) {
            verify_exec = ensure_batch_spec_verify_graph_locked(
                T_verify, n_decode_ops, sparse_mode, has_draft, cold_kv_active, kv_desc);
        }

        OPTC_CK(cudaMemcpyAsync(d_batch_spec_draft_meta_, h_batch_spec_draft_meta_pinned_,
                                sizeof(NemoBatchSpecDraftMetaDevice), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_step_desc_, h_batch_step_desc_pinned_,
                                sizeof(NemoBatchStepDescDevice), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_sp_, h_batch_sp_pinned_,
                                static_cast<size_t>(T_verify) * sizeof(NemoBatchSampleParamsDevice),
                                cudaMemcpyHostToDevice, st_main_));
        upload_batch_tl_row_scales_locked(h_batch_step_desc_pinned_->row_slot_ids, T_verify, st_main_);

        NemoBatchPenaltyCsrDesc pen_csr{};
        const bool uploaded_overflow = upload_batch_sparse_penalties_locked(
            T_verify, pen_entries.data(), pen_entries.size(),
            pen_row_offsets.data(), pen_use_pen.data(), pen_overflow.data(), pen_csr);
        if (uploaded_overflow) {
            verify_exec = nullptr;
        }

        for (int e = 0; e < T_verify; ++e) {
            h_batch_out_tok_mapped_[e]          = -1;
            h_batch_spec_verify_toks_mapped_[e] = -1;
        }

        if (has_draft) {
            if (draft_exec != nullptr) {
                OPTC_CK(cudaGraphLaunch(draft_exec, st_main_));
            } else {
                run_dflash2_draft_batched_locked(n_draft_seqs, T_draft, max_b_per_seq, st_main_);
            }
        }

        if (verify_exec != nullptr) {
            OPTC_CK(cudaGraphLaunch(verify_exec, st_main_));
        } else {
            launch_nemo_batch_spec_scatter_verify_toks(
                d_batch_spec_draft_meta_->verify_row_start,
                d_batch_spec_draft_meta_->verify_anchor_tok,
                d_batch_spec_draft_meta_->verify_draft_row_start,
                has_draft ? d_batch_draft_verify_toks_ : nullptr,
                d_tok_in_, d_batch_spec_verify_toks_mapped_,
                n_decode_ops, T_verify, V_, st_main_);

            forward_target_batch(
                T_verify, n_decode_ops, T_verify, /*is_decode=*/false, max_pos_step,
                kv_desc, pen_csr, d_batch_out_tok_mapped_, st_main_,
                /*spec_read_only=*/true, /*capture_taps=*/true);
        }

        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        wddm_safe_wait_event(ev_done_);
        std::atomic_thread_fence(std::memory_order_acquire);

        // 4) Host Protocol A Coupled Verification + `<think>` Mid-Burst Handling + Commit Metadata Pack
        res.ok = true;
        res.slot_outputs.reserve(static_cast<size_t>(n_ops));

        auto record_slot_pen_token = [this](NemoBatchSlotState& sl, int32_t tk) {
            if (!sl.use_pen || sl.pen_overflow || tk < 0 || tk >= V_) return;
            auto it = sl.pen_counts.find(tk);
            if (it != sl.pen_counts.end()) {
                it->second += 1;
            } else if (sl.pen_counts.size() < static_cast<size_t>(kNemoBatchMaxPenaltyEntriesPerSlot)) {
                sl.pen_counts.emplace(tk, 1);
            } else {
                sl.pen_overflow = true;
                sl.pen_counts.clear();
            }
        };

        // Emit any ops that failed in Step 1 first (preserving scheduler contract)
        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0 || !op_failed[static_cast<size_t>(i)]) continue;
            BatchStepSlotOutput out{};
            out.slot_id   = op.slot_id;
            out.failed    = true;
            out.error_msg = op_err[static_cast<size_t>(i)];
            res.slot_outputs.push_back(std::move(out));
        }

        auto& cmeta = *h_batch_spec_commit_meta_pinned_;
        std::memset(&cmeta, 0, sizeof(cmeta));
        int n_ingest_seqs = 0;
        int T_acc         = 0;

        const bool is_synthetic_mini_b = (n_layers_ <= 6 && V_ <= 2048);
        const int  wrap_sz             = static_cast<int>(think_wrap_raw_ids_.size());

        for (int r = 0; r < n_decode_ops; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int r0   = dmeta.verify_row_start[r];
            const int ki   = slot_k[static_cast<size_t>(r)];

            auto arm_slot_think_wrap = [&]() {
                sl.pending_wrap_ids.resize(think_wrap_raw_ids_.size());
                for (size_t wi = 0; wi < think_wrap_raw_ids_.size(); ++wi) {
                    int32_t wtid = think_wrap_raw_ids_[wi];
                    if (wtid < 0 || wtid >= V_) {
                        wtid = is_synthetic_mini_b ? (((wtid % V_) + V_) % V_) : 0;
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
                if (think_end_tok_ >= 0) {
                    if (tid_chk == think_end_tok_) {
                        sl.in_think = false;
                        sl.think_tail_text.clear();
                        sl.think_gen_ids.clear();
                    }
                    return;
                }
                const std::string piece = tok_ ? tok_->decode_token(tid_chk) : std::string{};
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

            BatchStepSlotOutput out{};
            out.slot_id = op.slot_id;
            int n_state_commit = 1;

            if (sl.pending_wrap_pos < sl.pending_wrap_ids.size()) {
                // Drain forced `<think>` wrap token at `K_i == 0`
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
                record_slot_pen_token(sl, wtok);
                n_state_commit = 1;
            } else {
                n_state_commit = 0;
                for (int j = 0; j <= ki; ++j) {
                    const int32_t target_tok = h_batch_out_tok_mapped_[r0 + j];
                    const int32_t cur_pos_j  = op.start_pos + j + 1;
                    const bool is_eos        = (target_tok < 0 || target_tok >= V_ || is_eos_token(target_tok));

                    const bool full_wrap_fits = (wrap_sz > 0) &&
                                                (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                (cur_pos_j + wrap_sz + 2 < max_ctx_);
                    const bool short_close_fits = (!full_wrap_fits) && (think_end_tok_ >= 0) &&
                                                  (sl.gen_n + 2 < sl.max_gen) &&
                                                  (cur_pos_j + 3 < max_ctx_);
                    const bool can_wrap = sl.use_think_wrap && sl.in_think && !sl.wrap_triggered &&
                                          (full_wrap_fits || short_close_fits);

                    if (is_eos && can_wrap) {
                        if (full_wrap_fits) {
                            arm_slot_think_wrap();
                        } else {
                            sl.pending_wrap_ids = {normalize_tok_id(think_end_tok_)};
                            sl.pending_wrap_pos = 0;
                            sl.wrap_triggered   = true;
                            sl.in_think         = false;
                            sl.think_tail_text.clear();
                            sl.think_gen_ids.clear();
                        }
                        const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                        if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                            sl.pending_wrap_ids.clear();
                            sl.pending_wrap_pos = 0;
                        }
                        out.emitted_tokens[static_cast<size_t>(out.n_emitted++)] = wtok;
                        out.hit_eos = false;
                        sl.gen_n   += 1;
                        res.decode_tokens_emitted += 1;
                        record_slot_pen_token(sl, wtok);
                        n_state_commit = j + 1;
                        break;
                    } else if (is_eos) {
                        out.hit_eos    = true;
                        n_state_commit = j + 1;
                        break;
                    } else {
                        out.emitted_tokens[static_cast<size_t>(out.n_emitted++)] = target_tok;
                        out.hit_eos = false;
                        sl.gen_n   += 1;
                        res.decode_tokens_emitted += 1;
                        record_slot_pen_token(sl, target_tok);
                        n_state_commit = j + 1;

                        bool armed_wrap_now = false;
                        if (sl.in_think) {
                            update_slot_think_closed(target_tok);
                            if (sl.in_think) {
                                sl.think_gen_ids.push_back(target_tok);
                                if (sl.think_gen_ids.size() > 1024ULL) {
                                    sl.think_gen_ids.erase(
                                        sl.think_gen_ids.begin(),
                                        sl.think_gen_ids.begin() + static_cast<ptrdiff_t>(sl.think_gen_ids.size() - 512ULL));
                                }
                                const bool full_after_fits = (wrap_sz > 0) &&
                                                             (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                             (cur_pos_j + wrap_sz + 2 < max_ctx_);
                                const bool short_after_fits = (!full_after_fits) && (think_end_tok_ >= 0) &&
                                                              (sl.gen_n + 2 < sl.max_gen) &&
                                                              (cur_pos_j + 3 < max_ctx_);
                                const bool can_wrap_after = sl.use_think_wrap && !sl.wrap_triggered &&
                                                            (full_after_fits || short_after_fits);
                                if (can_wrap_after &&
                                    (sl.gen_n >= sl.think_budget ||
                                     detect_thinking_loop(sl.think_gen_ids, cfg_.thinking_loop_tokens))) {
                                    if (full_after_fits) {
                                        arm_slot_think_wrap();
                                    } else {
                                        sl.pending_wrap_ids = {normalize_tok_id(think_end_tok_)};
                                        sl.pending_wrap_pos = 0;
                                        sl.wrap_triggered   = true;
                                        sl.in_think         = false;
                                        sl.think_tail_text.clear();
                                        sl.think_gen_ids.clear();
                                    }
                                    armed_wrap_now = true;
                                }
                            }
                        }
                        if (armed_wrap_now || sl.gen_n >= sl.max_gen || cur_pos_j >= max_ctx_) {
                            break;
                        }
                        if (j < ki) {
                            const int32_t draft_next = h_batch_spec_verify_toks_mapped_[r0 + j + 1];
                            if (target_tok != draft_next) {
                                break;
                            }
                        }
                    }
                }
                if (n_state_commit <= 0) n_state_commit = 1;
            }

            if (ki > 0) {
                res.spec_drafted  += ki;
                res.spec_accepted += std::max(0, std::min(ki, n_state_commit - 1));
            }

            sl.cur_pos          = op.start_pos + n_state_commit;
            out.new_pos         = sl.cur_pos;
            out.pages_allocated = sl.num_qsa_pages;
            res.slot_outputs.push_back(std::move(out));

            cmeta.gdp_seq_slot_ids[r]    = op.slot_id;
            cmeta.gdp_seq_row_offsets[r] = r0;
            cmeta.gdp_seq_n_commit[r]    = n_state_commit;

            const bool slot_done = res.slot_outputs.back().hit_eos ||
                                   (sl.gen_n >= sl.max_gen) ||
                                   (sl.cur_pos >= max_ctx_);
            if (sl.draft_kv_slab_id >= 0 && !slot_done) {
                if (!sl.draft_kv_valid) {
                    sl.draft_kv_pos_base = op.start_pos;
                    sl.draft_kv_len      = 0;
                    sl.draft_kv_valid    = true;
                }
                sl.draft_kv_len += n_state_commit;
                cmeta.ingest_slot_id[n_ingest_seqs]   = static_cast<int32_t>(sl.draft_kv_slab_id);
                cmeta.ingest_row_start[n_ingest_seqs] = T_acc;
                cmeta.ingest_start_pos[n_ingest_seqs] = op.start_pos;
                for (int j = 0; j < n_state_commit; ++j) {
                    cmeta.gather_src_rows[T_acc++] = r0 + j;
                }
                ++n_ingest_seqs;
            }
        }
        res.spec_rounds = (n_draft_seqs > 0) ? 1 : 0;
        cmeta.ingest_row_start[n_ingest_seqs] = T_acc;

        // 5) Post-Verify Selective Commit (1-launch 32L GDP + Compacted BF16 Tap DFlash-2 Ingest, async on st_main_!)
        OPTC_CK(cudaMemcpyAsync(d_batch_spec_commit_meta_, h_batch_spec_commit_meta_pinned_,
                                sizeof(NemoBatchSpecCommitMetaDevice), cudaMemcpyHostToDevice, st_main_));
        if (n_gdp_layers_ > 0) {
            launch_nemo_batch_gdp_spec_commit(
                slab_desc_, batch_gdp_commit_cache_,
                d_batch_spec_commit_meta_->gdp_seq_slot_ids,
                d_batch_spec_commit_meta_->gdp_seq_row_offsets,
                d_batch_spec_commit_meta_->gdp_seq_n_commit,
                n_decode_ops, st_main_);
        }
        if (n_ingest_seqs > 0 && T_acc > 0) {
            dflash2_ingest_ctx_kv_batched_locked(n_ingest_seqs, T_acc, st_main_);
        }
        return true;
    }

    // Batched grammar-collapsed speculation: out-of-line zero-sync parallel verify (`c = 1..8`, `100% TVD = 0`).
    // Works in Auto mode (even when neural `batch_spec_default_on == false`) with 0 B draft KV slabs on
    // pure-bridge batches, and also supports mixed FSM + unconstrained DFlash-2 when `OPTC_BATCH_SPEC=1`!
#ifdef _MSC_VER
    __declspec(noinline)
#else
    __attribute__((noinline))
#endif
    bool run_batched_grammar_spec_step_locked(
        const BatchStepPlan& plan,
        const std::array<bool, nemo_batch::kNemoBatchMaxSlots>& op_failed,
        const std::array<std::string, nemo_batch::kNemoBatchMaxSlots>& op_err,
        const std::array<int32_t, nemo_batch::kNemoBatchMaxSlots>& decode_op_indices,
        int n_decode_ops,
        const nemo_batch::NemoBatchKvPoolDesc& kv_desc,
        BatchStepResult& res
    ) {
        using namespace nemo_batch;
        if (n_decode_ops < 1 || n_decode_ops > kNemoBatchSpecMaxSlots || T_max_ < kNemoBatchSpecMaxTokens) {
            return false;
        }

        const int active_slots       = count_active_batch_slots_locked();
        const int eff_max_spec_slots = optc_batch_spec_effective_max_slots(batch_caps_);
        const bool can_use_dflash =
            optc_batch_spec_is_active_for_caps(batch_caps_) &&
            batch_caps_.supports_batch_speculation &&
            (n_decode_ops <= eff_max_spec_slots) &&
            (active_slots <= eff_max_spec_slots);

        std::array<GrammarSpecPlan, kNemoBatchSpecMaxSlots> slot_gplans{};
        std::array<int32_t, kNemoBatchSpecMaxSlots>         slot_k{};
        std::array<int32_t, kNemoBatchSpecMaxSlots>         slot_max_k{};
        std::array<bool, kNemoBatchSpecMaxSlots>            slot_need_dflash{};
        std::array<bool, kNemoBatchSpecMaxSlots>            slot_dflash_capable{};
        std::array<std::array<int32_t, 16>, kNemoBatchSpecMaxSlots> slot_drafts{};

        int n_pure_bridge = 0;
        int n_need_dflash = 0;
        int n_cold_dflash = 0;
        int max_bridge_k  = 0;
        int sum_bridge_k  = 0;

        for (int r = 0; r < n_decode_ops; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            // Continuity guard: invalidate DFlash-2 draft KV if position has a gap.
            if (sl.draft_kv_valid &&
                (sl.draft_kv_slab_id < 0 || op.start_pos != (sl.draft_kv_pos_base + sl.draft_kv_len))) {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
            }
            const bool wrap_active = (sl.pending_wrap_pos < sl.pending_wrap_ids.size());
            const int rem_ctx  = std::max(0, max_ctx_ - op.start_pos - 1);
            const int rem_gen  = std::max(0, sl.max_gen - sl.gen_n - 1);
            const int rem_emit = std::max(0, std::min<int>(16, op.max_emit_tokens) - 1);
            const int max_k_i      = std::min({plan.spec_draft_k, rem_ctx, rem_gen, rem_emit, 15});
            const int bridge_max_k = std::min({15, rem_ctx, rem_gen, rem_emit});
            slot_max_k[static_cast<size_t>(r)] = max_k_i;

            if (sl.fsm != nullptr) {
                const bool fsm_ok = op.allow_spec && !sl.use_pen && !wrap_active &&
                                    (bridge_max_k >= 1) && !sl.fsm->is_dead() && !sl.fsm->is_finished();
                if (!fsm_ok) continue;
                const bool df_warm = can_use_dflash && (sl.draft_kv_slab_id >= 0) && sl.draft_kv_valid;
                if (can_use_dflash) slot_dflash_capable[static_cast<size_t>(r)] = true;
                if (try_build_pure_bridge_plan(*sl.fsm, bridge_max_k, df_warm, slot_gplans[static_cast<size_t>(r)])) {
                    const int kb = static_cast<int>(slot_gplans[static_cast<size_t>(r)].draft_tokens.size());
                    slot_k[static_cast<size_t>(r)] = kb;
                    ++n_pure_bridge;
                    if (kb > max_bridge_k) max_bridge_k = kb;
                    sum_bridge_k += kb;
                } else if (df_warm && max_k_i >= 1) {
                    slot_need_dflash[static_cast<size_t>(r)] = true;
                    ++n_need_dflash;
                } else if (can_use_dflash && max_k_i >= 1) {
                    ++n_cold_dflash;
                }
            } else {
                const bool unc_ok = can_use_dflash && op.allow_spec && !sl.use_pen && !wrap_active && (max_k_i >= 1);
                if (!unc_ok) continue;
                slot_dflash_capable[static_cast<size_t>(r)] = true;
                if (sl.draft_kv_slab_id >= 0 && sl.draft_kv_valid) {
                    slot_need_dflash[static_cast<size_t>(r)] = true;
                    ++n_need_dflash;
                } else {
                    ++n_cold_dflash;
                }
            }
        }
        // On 512E top-10 EXL3 MoE without neural batch-spec, require a genuine multi-token bridge
        // (`max_bridge_k >= 2` and `>= 1.5x` step token gain) so K=0/1 steps fall straight through
        // to Nano's fast decode path with zero varlen-GDP / MoE overhead.
        const int min_bridge_total_k = std::max(2, (n_decode_ops + 1) / 2);
        if (!can_use_dflash && (max_bridge_k < 2 || sum_bridge_k < min_bridge_total_k)) {
            return false;
        }
        if (n_pure_bridge == 0 && n_need_dflash == 0 && n_cold_dflash == 0) {
            return false;
        }

        // Reserve mandatory 1-token anchor pages FIRST (`allow_evict_draft = true`)
        std::array<bool, kNemoBatchMaxSlots> spec_bt_dirty{};
        auto sync_spec_bt_dirty = [&]() {
            if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
                for (int sid = 0; sid < batch_max_slots_configured_; ++sid) {
                    if (spec_bt_dirty[static_cast<size_t>(sid)]) {
                        OPTC_CK(qsa_kv_pool_.sync_slot_block_table_to_device(sid, st_main_) ? cudaSuccess : cudaErrorUnknown);
                        spec_bt_dirty[static_cast<size_t>(sid)] = false;
                    }
                }
            }
        };
        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
            for (int r = 0; r < n_decode_ops; ++r) {
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t pages_needed = (op.start_pos + 1 + kKvPageTokens - 1) / kKvPageTokens;
                if (pages_needed > sl.num_qsa_pages) {
                    const int32_t delta = pages_needed - sl.num_qsa_pages;
                    if (!ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/true)) {
                        sync_spec_bt_dirty();
                        return false;
                    }
                    std::vector<int32_t> new_pages;
                    if (!qsa_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                        sync_spec_bt_dirty();
                        return false;
                    }
                    const int32_t lease_unmat = (sl.lease_id != 0ULL)
                        ? std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized) : 0;
                    sl.num_qsa_pages += delta;
                    if (sl.lease_id != 0ULL) sl.lease_materialized += std::min<int32_t>(delta, lease_unmat);
                    spec_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                }
                const int32_t lp = op.start_pos / kKvPageTokens;
                if (lp <= sl.registered_blocks - 1) {
                    const auto bt_before = qsa_kv_pool_.slot_block_table_copy(op.slot_id);
                    const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                        ? bt_before[static_cast<size_t>(lp)] : -1;
                    if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                        !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/true)) {
                        sync_spec_bt_dirty();
                        return false;
                    }
                    const int32_t wp = qsa_kv_pool_.ensure_writable_page(op.slot_id, lp, st_main_, sl.lease_id);
                    if (wp < 0) {
                        sync_spec_bt_dirty();
                        return false;
                    }
                    if (wp != old_pid) spec_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                }
            }
            sync_spec_bt_dirty();
        }

        const bool need_full_drafter = can_use_dflash && (n_need_dflash > 0 || n_cold_dflash > 0);
        if (!ensure_batch_spec_resources_locked(need_full_drafter)) {
            if (!need_full_drafter || n_pure_bridge == 0 || !ensure_batch_spec_resources_locked(/*need_full_drafter=*/false)) {
                return false;
            }
        }
        if (d_batch_spec_arena_ == nullptr ||
            h_batch_spec_draft_meta_pinned_ == nullptr ||
            h_batch_spec_commit_meta_pinned_ == nullptr ||
            h_batch_spec_verify_toks_mapped_ == nullptr) {
            return false;
        }

        const bool dflash_ready = need_full_drafter && draft_kv_slab_.is_valid() && (d_batch_tap_buf_ != nullptr);
        if (dflash_ready && (n_need_dflash > 0 || n_cold_dflash > 0)) {
            std::array<bool, kNemoBatchMaxSlots> in_current_step{};
            for (int r = 0; r < n_decode_ops; ++r) {
                const auto& op = plan.seq_ops[static_cast<size_t>(decode_op_indices[static_cast<size_t>(r)])];
                if (op.slot_id >= 0 && op.slot_id < batch_max_slots_configured_) {
                    in_current_step[static_cast<size_t>(op.slot_id)] = true;
                }
            }
            for (int r = 0; r < n_decode_ops; ++r) {
                if (!slot_dflash_capable[static_cast<size_t>(r)]) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                (void)acquire_slot_draft_kv_slab_locked(plan.seq_ops[static_cast<size_t>(op_i)].slot_id, in_current_step);
            }
            if (draft_kv_slab_ptrs_dirty_) {
                OPTC_CK(draft_kv_slab_.sync_slot_ptrs_to_device(st_main_) ? cudaSuccess : cudaErrorUnknown);
                draft_kv_slab_ptrs_dirty_ = false;
            }
        }

        // Optional Batched DFlash-2 Draft Phase ONLY for non-bridge slots when `OPTC_BATCH_SPEC=1`
        if (dflash_ready && n_need_dflash > 0) {
            const int max_k_cfg = std::min(15, std::max(0, dflash_cfg_.block_size - 1));
            auto& dmeta = *h_batch_spec_draft_meta_pinned_;
            std::memset(&dmeta, 0, sizeof(dmeta));
            std::array<int, kNemoBatchSpecMaxSlots>     df_to_r{};
            std::array<int32_t, kNemoBatchSpecMaxSlots> df_k{};
            int n_draft_seqs  = 0;
            int d_row         = 0;
            int max_b_per_seq = 0;
            for (int r = 0; r < n_decode_ops; ++r) {
                if (!slot_need_dflash[static_cast<size_t>(r)]) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int kd   = std::min({slot_max_k[static_cast<size_t>(r)], max_k_cfg, 7});
                if (kd <= 0 || sl.draft_kv_slab_id < 0 || d_row + kd + 1 > kNemoBatchSpecMaxTokens) continue;
                int32_t anchor = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                if (anchor < 0 || anchor >= V_) anchor = 0;
                dmeta.draft_slot_id[n_draft_seqs]     = static_cast<int32_t>(sl.draft_kv_slab_id);
                dmeta.draft_row_start[n_draft_seqs]   = d_row;
                dmeta.draft_start_pos[n_draft_seqs]   = op.start_pos;
                dmeta.draft_kv_pos_base[n_draft_seqs] = sl.draft_kv_pos_base;
                dmeta.draft_anchor_tok[n_draft_seqs]  = anchor;
                df_to_r[static_cast<size_t>(n_draft_seqs)] = r;
                df_k[static_cast<size_t>(n_draft_seqs)]    = kd;
                d_row += 1 + kd;
                if (1 + kd > max_b_per_seq) max_b_per_seq = 1 + kd;
                ++n_draft_seqs;
            }
            if (n_draft_seqs > 0) {
                dmeta.draft_row_start[n_draft_seqs] = d_row;
                const int T_draft = d_row;
                cudaGraphExec_t draft_exec = nullptr;
                if (!optc_nemo_batch_no_graph() && optc_nemo_batch_draft_graph()) {
                    draft_exec = ensure_batch_draft_graph_locked(n_draft_seqs, T_draft, max_b_per_seq);
                }
                OPTC_CK(cudaMemcpyAsync(d_batch_spec_draft_meta_, h_batch_spec_draft_meta_pinned_,
                                        sizeof(NemoBatchSpecDraftMetaDevice), cudaMemcpyHostToDevice, st_main_));
                if (draft_exec != nullptr) {
                    OPTC_CK(cudaGraphLaunch(draft_exec, st_main_));
                } else {
                    run_dflash2_draft_batched_locked(n_draft_seqs, T_draft, max_b_per_seq, st_main_);
                }
                std::array<int32_t, kNemoBatchSpecMaxTokens> h_draft_toks{};
                OPTC_CK(cudaMemcpyAsync(h_draft_toks.data(), d_batch_draft_verify_toks_,
                                        static_cast<size_t>(T_draft) * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, st_main_));
                OPTC_CK(cudaEventRecord(ev_done_, st_main_));
                wddm_safe_wait_event(ev_done_);

                for (int si = 0; si < n_draft_seqs; ++si) {
                    const int r    = df_to_r[static_cast<size_t>(si)];
                    const int kd   = df_k[static_cast<size_t>(si)];
                    const int d_r0 = dmeta.draft_row_start[si];
                    const int op_i = decode_op_indices[static_cast<size_t>(r)];
                    const auto& sl = batch_slots_[static_cast<size_t>(plan.seq_ops[static_cast<size_t>(op_i)].slot_id)];
                    int32_t raw_d[16]{};
                    for (int k = 0; k < kd; ++k) {
                        int32_t dt = h_draft_toks[static_cast<size_t>(d_r0 + 1 + k)];
                        if (dt < 0 || dt >= V_) dt = 0;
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

        // Fairly clamp total verify rows <= kNemoBatchSpecMaxTokens (32)
        (void)clamp_batch_grammar_verify_rows(
            n_decode_ops, slot_k.data(), kNemoBatchSpecMaxTokens, slot_gplans.data());

        // Safe speculative lookahead QSA page allocation (STRICTLY `allow_evict_draft = false`).
        if (n_qsa_layers_ > 0 && qsa_kv_pool_.is_valid()) {
            for (int r = 0; r < n_decode_ops; ++r) {
                int32_t ki = slot_k[static_cast<size_t>(r)];
                if (ki <= 0) continue;
                const int op_i = decode_op_indices[static_cast<size_t>(r)];
                const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
                auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
                const int32_t pages_needed = (op.start_pos + 1 + ki + kKvPageTokens - 1) / kKvPageTokens;
                if (pages_needed > sl.num_qsa_pages) {
                    const int32_t delta = pages_needed - sl.num_qsa_pages;
                    bool alloc_ok = ensure_kv_commit_headroom_locked(delta, /*allow_evict_draft=*/false);
                    if (alloc_ok) {
                        std::vector<int32_t> new_pages;
                        if (qsa_kv_pool_.alloc_pages_for_slot(op.slot_id, delta, new_pages, sl.lease_id)) {
                            const int32_t lease_unmat = (sl.lease_id != 0ULL)
                                ? std::max<int32_t>(0, sl.lease_reserved - sl.lease_materialized) : 0;
                            sl.num_qsa_pages += delta;
                            if (sl.lease_id != 0ULL) sl.lease_materialized += std::min<int32_t>(delta, lease_unmat);
                            spec_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                        } else {
                            alloc_ok = false;
                        }
                    }
                    if (!alloc_ok) {
                        const int avail_tok = sl.num_qsa_pages * kKvPageTokens - op.start_pos - 1;
                        ki = std::max(0, std::min<int>(ki, avail_tok));
                    }
                }
                if (ki > 0) {
                    const int32_t first_lp = op.start_pos / kKvPageTokens;
                    const int32_t last_lp  = (op.start_pos + ki) / kKvPageTokens;
                    const int32_t cow_lim  = std::min(last_lp, sl.registered_blocks - 1);
                    if (first_lp <= cow_lim) {
                        const auto bt_before = qsa_kv_pool_.slot_block_table_copy(op.slot_id);
                        for (int32_t lp = first_lp; lp <= cow_lim; ++lp) {
                            const int32_t old_pid = (static_cast<size_t>(lp) < bt_before.size())
                                ? bt_before[static_cast<size_t>(lp)] : -1;
                            if (old_pid >= 0 && qsa_kv_pool_.page_refcount(old_pid) > 1 &&
                                !ensure_kv_commit_headroom_locked(1, /*allow_evict_draft=*/false)) {
                                const int safe_tok = lp * kKvPageTokens - op.start_pos - 1;
                                ki = std::max(0, std::min<int>(ki, safe_tok));
                                break;
                            }
                            const int32_t wp = qsa_kv_pool_.ensure_writable_page(op.slot_id, lp, st_main_, sl.lease_id);
                            if (wp < 0) {
                                const int safe_tok = lp * kKvPageTokens - op.start_pos - 1;
                                ki = std::max(0, std::min<int>(ki, safe_tok));
                                break;
                            }
                            if (wp != old_pid) spec_bt_dirty[static_cast<size_t>(op.slot_id)] = true;
                        }
                    }
                }
                slot_k[static_cast<size_t>(r)] = ki;
                if (!slot_gplans[static_cast<size_t>(r)].draft_tokens.empty()) {
                    trim_grammar_spec_plan(slot_gplans[static_cast<size_t>(r)], ki);
                }
            }
            sync_spec_bt_dirty();
        }

        int total_k = 0;
        int max_k_actual = 0;
        for (int r = 0; r < n_decode_ops; ++r) {
            total_k += slot_k[static_cast<size_t>(r)];
            if (slot_k[static_cast<size_t>(r)] > max_k_actual) max_k_actual = slot_k[static_cast<size_t>(r)];
        }
        if (!dflash_ready && (max_k_actual < 2 || total_k < min_bridge_total_k)) {
            return false;
        }
        if (total_k == 0 && (!dflash_ready || n_cold_dflash == 0)) {
            return false;
        }

        // Pack Verify CSR + Input Tokens + Per-Row FSM Mask Entries
        auto& desc = *h_batch_step_desc_pinned_;
        std::memset(&desc, 0, sizeof(desc));
        for (int i = 0; i < kNemoBatchMaxTokBudget; ++i) desc.row_slot_ids[i] = -1;
        for (int s = 0; s < kNemoBatchMaxSlots; ++s) {
            desc.seq_slot_ids[s]  = -1;
            desc.emit_slot_ids[s] = -1;
        }

        std::array<int32_t, kNemoBatchSpecMaxSlots + 1> verify_row_start{};
        std::array<int32_t, kNemoBatchSpecMaxTokens>    verify_flat_toks{};
        std::vector<FsmGpuMaskBuffer::BatchSpecRowMaskEntry> mask_entries;
        mask_entries.reserve(kNemoBatchSpecMaxTokens);

        int v_row        = 0;
        int max_pos_step = 0;
        for (int r = 0; r < n_decode_ops; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            const auto& sl = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int ki   = slot_k[static_cast<size_t>(r)];
            const auto& gp = slot_gplans[static_cast<size_t>(r)];

            verify_row_start[static_cast<size_t>(r)] = v_row;
            desc.seq_slot_ids[r]    = op.slot_id;
            desc.seq_row_offsets[r] = v_row;
            desc.seq_row_lens[r]    = 1 + ki;
            for (int j = 0; j <= ki; ++j) {
                int32_t tk = 0;
                if (j == 0) {
                    tk = plan.flat_token_ids[static_cast<size_t>(op.token_offset)];
                } else if (sl.fsm != nullptr && static_cast<size_t>(j - 1) < gp.draft_tokens.size()) {
                    tk = gp.draft_tokens[static_cast<size_t>(j - 1)];
                } else {
                    tk = slot_drafts[static_cast<size_t>(r)][static_cast<size_t>(j - 1)];
                }
                if (tk < 0 || tk >= V_) tk = 0;
                const int32_t pos = op.start_pos + j;
                verify_flat_toks[static_cast<size_t>(v_row)] = tk;
                h_batch_spec_verify_toks_mapped_[v_row]      = tk;
                desc.row_slot_ids[v_row]     = op.slot_id;
                desc.row_pos_ids[v_row]      = pos;
                desc.emit_row_indices[v_row] = v_row;
                desc.emit_slot_ids[v_row]    = op.slot_id;
                desc.emit_pos_ids[v_row]     = pos;
                h_batch_sp_pinned_[v_row]     = sl.sample_params;
                h_batch_sp_pinned_[v_row].pos = pos;
                if (pos > max_pos_step) max_pos_step = pos;

                FsmGpuMaskBuffer::BatchSpecRowMaskEntry me{};
                if (sl.fsm != nullptr) {
                    me.fsm = sl.fsm.get();
                    if (static_cast<size_t>(j) < gp.row_states.size()) {
                        me.snapshot = &gp.row_states[static_cast<size_t>(j)];
                    }
                    me.allow_finished_inactive = (j > 0);
                }
                mask_entries.push_back(me);
                ++v_row;
            }
        }
        verify_row_start[static_cast<size_t>(n_decode_ops)] = v_row;
        desc.seq_row_offsets[n_decode_ops] = v_row;
        desc.n_rows = v_row;
        desc.n_seqs = n_decode_ops;
        desc.n_emit = v_row;
        const int T_verify = v_row;

        std::vector<NemoBatchPenaltyEntry> pen_entries;
        std::array<int32_t, kNemoBatchMaxSlots + 1> pen_row_offsets{};
        std::array<int32_t, kNemoBatchMaxSlots>     pen_use_pen{};
        std::array<int32_t, kNemoBatchMaxSlots>     pen_overflow{};
        pack_sparse_penalties_to_host(
            desc.emit_slot_ids, T_verify, pen_entries, pen_row_offsets, pen_use_pen, pen_overflow);
        for (int r = 0; r < n_decode_ops; ++r) {
            if (slot_k[static_cast<size_t>(r)] > 0) {
                for (int e = verify_row_start[static_cast<size_t>(r)]; e < verify_row_start[static_cast<size_t>(r + 1)]; ++e) {
                    pen_use_pen[static_cast<size_t>(e)]  = 0;
                    pen_overflow[static_cast<size_t>(e)] = 0;
                }
            }
        }

        OPTC_CK(cudaMemcpyAsync(d_tok_in_, verify_flat_toks.data(),
                                static_cast<size_t>(T_verify) * sizeof(int32_t), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_step_desc_, h_batch_step_desc_pinned_,
                                sizeof(NemoBatchStepDescDevice), cudaMemcpyHostToDevice, st_main_));
        OPTC_CK(cudaMemcpyAsync(d_batch_sp_, h_batch_sp_pinned_,
                                static_cast<size_t>(T_verify) * sizeof(NemoBatchSampleParamsDevice),
                                cudaMemcpyHostToDevice, st_main_));
        upload_batch_tl_row_scales_locked(h_batch_step_desc_pinned_->row_slot_ids, T_verify, st_main_);

        NemoBatchPenaltyCsrDesc pen_csr{};
        (void)upload_batch_sparse_penalties_locked(
            T_verify, pen_entries.data(), pen_entries.size(),
            pen_row_offsets.data(), pen_use_pen.data(), pen_overflow.data(), pen_csr);

        for (int e = 0; e < T_verify; ++e) {
            h_batch_out_tok_mapped_[e] = -1;
        }

        // Launch 40L target forward + LM head FIRST and flush WDDM so GPU runs in parallel
        // while CPU computes & uploads the 262K-vocab per-row FSM bitmasks!
        const bool want_taps = dflash_ready && (n_need_dflash > 0 || n_cold_dflash > 0);
        forward_target_batch(
            T_verify, n_decode_ops, T_verify, /*is_decode=*/false, max_pos_step,
            kv_desc, pen_csr, d_batch_out_tok_mapped_, st_main_,
            /*spec_read_only=*/true, /*capture_taps=*/want_taps,
            /*lp_stash=*/nullptr, /*fsm_mask=*/nullptr,
            /*defer_mask_and_sample=*/true);
        (void)cudaStreamQuery(st_main_);

        FsmGpuMaskBuffer::BatchUpload fsm_up{};
        try {
            fsm_up = fsm_mask_buf_.upload_batch_spec_rows(mask_entries, V_, st_main_);
        } catch (...) {
            (void)cudaStreamSynchronize(st_main_);
            throw;
        }

        const bool use_spec_logits = (d_batch_spec_logits_ != nullptr) && (T_verify > logits_rows_);
        float*   logits_ptr   = use_spec_logits ? d_batch_spec_logits_       : d_logits_;
        float*   samp_val_ptr = use_spec_logits ? d_batch_spec_samp_blk_val_ : d_samp_blk_val_;
        int32_t* samp_idx_ptr = use_spec_logits ? d_batch_spec_samp_blk_idx_ : d_samp_blk_idx_;
        int32_t* out_tok_ptr  = use_spec_logits ? d_batch_spec_out_tok_      : d_out_tok_;
        const int max_slots_eff = batch_max_slots_configured_;

        if (fsm_up.n_active_rows > 0) {
            nemo_launch::launch_nemo_apply_token_bitmask_batch(
                logits_ptr, fsm_up.d_masks, T_verify, V_,
                static_cast<size_t>(V_), fsm_up.mask_row_stride, fsm_up.d_active, st_main_);
        }
        launch_nemo_batch_sample_topk(
            logits_ptr, samp_val_ptr, samp_idx_ptr,
            d_batch_sp_, d_batch_step_desc_->emit_pos_ids, d_batch_step_desc_->emit_slot_ids,
            out_tok_ptr, d_batch_out_tok_mapped_,
            T_verify, V_, max_slots_eff, st_main_);

        OPTC_CK(cudaEventRecord(ev_done_, st_main_));
        wddm_safe_wait_event(ev_done_);
        std::atomic_thread_fence(std::memory_order_acquire);

        // Protocol A Coupled Verification (`100% TVD = 0`) + `<think>` Mid-Burst + `sl.fsm->advance_token`
        const int n_ops = static_cast<int>(plan.seq_ops.size());
        res.ok = true;
        res.slot_outputs.reserve(static_cast<size_t>(n_ops));

        auto record_slot_pen_token = [this](NemoBatchSlotState& sl, int32_t tk) {
            if (!sl.use_pen || sl.pen_overflow || tk < 0 || tk >= V_) return;
            auto it = sl.pen_counts.find(tk);
            if (it != sl.pen_counts.end()) {
                it->second += 1;
            } else if (sl.pen_counts.size() < static_cast<size_t>(kNemoBatchMaxPenaltyEntriesPerSlot)) {
                sl.pen_counts.emplace(tk, 1);
            } else {
                sl.pen_overflow = true;
                sl.pen_counts.clear();
            }
        };

        for (int i = 0; i < n_ops; ++i) {
            const auto& op = plan.seq_ops[static_cast<size_t>(i)];
            if (op.slot_id < 0 || !op_failed[static_cast<size_t>(i)]) continue;
            BatchStepSlotOutput out{};
            out.slot_id   = op.slot_id;
            out.failed    = true;
            out.error_msg = op_err[static_cast<size_t>(i)];
            res.slot_outputs.push_back(std::move(out));
        }

        auto& cmeta = *h_batch_spec_commit_meta_pinned_;
        std::memset(&cmeta, 0, sizeof(cmeta));
        int n_ingest_seqs = 0;
        int T_acc         = 0;

        const bool is_synthetic_mini_b = (n_layers_ <= 6 && V_ <= 2048);
        const int  wrap_sz             = static_cast<int>(think_wrap_raw_ids_.size());

        for (int r = 0; r < n_decode_ops; ++r) {
            const int op_i = decode_op_indices[static_cast<size_t>(r)];
            const auto& op = plan.seq_ops[static_cast<size_t>(op_i)];
            auto& sl       = batch_slots_[static_cast<size_t>(op.slot_id)];
            const int r0   = verify_row_start[static_cast<size_t>(r)];
            const int ki   = slot_k[static_cast<size_t>(r)];

            auto arm_slot_think_wrap = [&]() {
                sl.pending_wrap_ids.resize(think_wrap_raw_ids_.size());
                for (size_t wi = 0; wi < think_wrap_raw_ids_.size(); ++wi) {
                    int32_t wtid = think_wrap_raw_ids_[wi];
                    if (wtid < 0 || wtid >= V_) {
                        wtid = is_synthetic_mini_b ? (((wtid % V_) + V_) % V_) : 0;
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
                if (think_end_tok_ >= 0) {
                    if (tid_chk == think_end_tok_) {
                        sl.in_think = false;
                        sl.think_tail_text.clear();
                        sl.think_gen_ids.clear();
                    }
                    return;
                }
                const std::string piece = tok_ ? tok_->decode_token(tid_chk) : std::string{};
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

            BatchStepSlotOutput out{};
            out.slot_id = op.slot_id;
            int n_state_commit = 1;
            const int max_emit_cap = std::max(1, std::min<int>(16, op.max_emit_tokens));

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
                if (sl.fsm) {
                    (void)sl.fsm->advance_token(wtok);
                }
                record_slot_pen_token(sl, wtok);
                n_state_commit = 1;
            } else {
                n_state_commit = 0;
                for (int j = 0; j <= ki && out.n_emitted < max_emit_cap; ++j) {
                    const int32_t target_tok = h_batch_out_tok_mapped_[r0 + j];
                    const int32_t cur_pos_j  = op.start_pos + j + 1;
                    const bool is_eos        = (target_tok < 0 || target_tok >= V_ || is_eos_token(target_tok));

                    const bool full_wrap_fits = (wrap_sz > 0) &&
                                                (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                (cur_pos_j + wrap_sz + 2 < max_ctx_);
                    const bool short_close_fits = (!full_wrap_fits) && (think_end_tok_ >= 0) &&
                                                  (sl.gen_n + 2 < sl.max_gen) &&
                                                  (cur_pos_j + 3 < max_ctx_);
                    const bool can_wrap = sl.use_think_wrap && sl.in_think && !sl.wrap_triggered &&
                                          (full_wrap_fits || short_close_fits);

                    if (is_eos && can_wrap) {
                        if (full_wrap_fits) {
                            arm_slot_think_wrap();
                        } else {
                            sl.pending_wrap_ids = {normalize_tok_id(think_end_tok_)};
                            sl.pending_wrap_pos = 0;
                            sl.wrap_triggered   = true;
                            sl.in_think         = false;
                            sl.think_tail_text.clear();
                            sl.think_gen_ids.clear();
                        }
                        const int32_t wtok = sl.pending_wrap_ids[sl.pending_wrap_pos++];
                        if (sl.pending_wrap_pos >= sl.pending_wrap_ids.size()) {
                            sl.pending_wrap_ids.clear();
                            sl.pending_wrap_pos = 0;
                        }
                        out.emitted_tokens[static_cast<size_t>(out.n_emitted++)] = wtok;
                        out.hit_eos = false;
                        sl.gen_n   += 1;
                        res.decode_tokens_emitted += 1;
                        if (sl.fsm) {
                            (void)sl.fsm->advance_token(wtok);
                        }
                        record_slot_pen_token(sl, wtok);
                        n_state_commit = j + 1;
                        break;
                    } else if (is_eos) {
                        out.hit_eos = true;
                        if (sl.fsm) {
                            (void)sl.fsm->advance_token(target_tok);
                        }
                        n_state_commit = j + 1;
                        break;
                    } else {
                        out.emitted_tokens[static_cast<size_t>(out.n_emitted++)] = target_tok;
                        out.hit_eos = false;
                        sl.gen_n   += 1;
                        res.decode_tokens_emitted += 1;
                        if (sl.fsm) {
                            (void)sl.fsm->advance_token(target_tok);
                        }
                        record_slot_pen_token(sl, target_tok);
                        n_state_commit = j + 1;

                        bool armed_wrap_now = false;
                        if (sl.in_think) {
                            update_slot_think_closed(target_tok);
                            if (sl.in_think) {
                                sl.think_gen_ids.push_back(target_tok);
                                if (sl.think_gen_ids.size() > 1024ULL) {
                                    sl.think_gen_ids.erase(
                                        sl.think_gen_ids.begin(),
                                        sl.think_gen_ids.begin() + static_cast<ptrdiff_t>(sl.think_gen_ids.size() - 512ULL));
                                }
                                const bool full_after_fits = (wrap_sz > 0) &&
                                                             (sl.gen_n + wrap_sz < sl.max_gen) &&
                                                             (cur_pos_j + wrap_sz + 2 < max_ctx_);
                                const bool short_after_fits = (!full_after_fits) && (think_end_tok_ >= 0) &&
                                                              (sl.gen_n + 2 < sl.max_gen) &&
                                                              (cur_pos_j + 3 < max_ctx_);
                                const bool can_wrap_after = sl.use_think_wrap && !sl.wrap_triggered &&
                                                            (full_after_fits || short_after_fits);
                                if (can_wrap_after &&
                                    (sl.gen_n >= sl.think_budget ||
                                     detect_thinking_loop(sl.think_gen_ids, cfg_.thinking_loop_tokens))) {
                                    if (full_after_fits) {
                                        arm_slot_think_wrap();
                                    } else {
                                        sl.pending_wrap_ids = {normalize_tok_id(think_end_tok_)};
                                        sl.pending_wrap_pos = 0;
                                        sl.wrap_triggered   = true;
                                        sl.in_think         = false;
                                        sl.think_tail_text.clear();
                                        sl.think_gen_ids.clear();
                                    }
                                    armed_wrap_now = true;
                                }
                            }
                        }
                        if (armed_wrap_now || sl.gen_n >= sl.max_gen || cur_pos_j >= max_ctx_ ||
                            (sl.fsm && (sl.fsm->is_dead() || sl.fsm->is_finished()))) {
                            break;
                        }
                        if (j < ki) {
                            const int32_t draft_next = verify_flat_toks[static_cast<size_t>(r0 + j + 1)];
                            if (target_tok != draft_next) break;
                        }
                    }
                }
                if (n_state_commit <= 0) n_state_commit = 1;
            }

            if (ki > 0) {
                res.spec_drafted  += ki;
                res.spec_accepted += std::max(0, std::min(ki, n_state_commit - 1));
            }

            sl.cur_pos          = op.start_pos + n_state_commit;
            out.new_pos         = sl.cur_pos;
            out.pages_allocated = sl.num_qsa_pages;
            res.slot_outputs.push_back(std::move(out));

            cmeta.gdp_seq_slot_ids[r]    = op.slot_id;
            cmeta.gdp_seq_row_offsets[r] = r0;
            cmeta.gdp_seq_n_commit[r]    = n_state_commit;

            const bool slot_done = res.slot_outputs.back().hit_eos ||
                                   (sl.gen_n >= sl.max_gen) ||
                                   (sl.cur_pos >= max_ctx_);
            if (want_taps && sl.draft_kv_slab_id >= 0 && !slot_done && slot_dflash_capable[static_cast<size_t>(r)]) {
                if (!sl.draft_kv_valid) {
                    sl.draft_kv_pos_base = op.start_pos;
                    sl.draft_kv_len      = 0;
                    sl.draft_kv_valid    = true;
                }
                sl.draft_kv_len += n_state_commit;
                cmeta.ingest_slot_id[n_ingest_seqs]   = static_cast<int32_t>(sl.draft_kv_slab_id);
                cmeta.ingest_row_start[n_ingest_seqs] = T_acc;
                cmeta.ingest_start_pos[n_ingest_seqs] = op.start_pos;
                for (int j = 0; j < n_state_commit; ++j) cmeta.gather_src_rows[T_acc++] = r0 + j;
                ++n_ingest_seqs;
            } else {
                sl.draft_kv_valid = false;
                sl.draft_kv_len   = 0;
            }
        }
        res.spec_rounds = (total_k > 0) ? 1 : 0;
        cmeta.ingest_row_start[n_ingest_seqs] = T_acc;

        OPTC_CK(cudaMemcpyAsync(d_batch_spec_commit_meta_, h_batch_spec_commit_meta_pinned_,
                                sizeof(NemoBatchSpecCommitMetaDevice), cudaMemcpyHostToDevice, st_main_));
        if (n_gdp_layers_ > 0) {
            launch_nemo_batch_gdp_spec_commit(
                slab_desc_, batch_gdp_commit_cache_,
                d_batch_spec_commit_meta_->gdp_seq_slot_ids,
                d_batch_spec_commit_meta_->gdp_seq_row_offsets,
                d_batch_spec_commit_meta_->gdp_seq_n_commit,
                n_decode_ops, st_main_);
        }
        if (want_taps && n_ingest_seqs > 0 && T_acc > 0) {
            dflash2_ingest_ctx_kv_batched_locked(n_ingest_seqs, T_acc, st_main_);
        }
        return true;
    }

    void init_batch_resources() {
        batch_ready_ = false;
        batch_caps_  = BatchCapabilities{};
        for (auto& sl : batch_slots_) sl.reset();

        batch_kv_mode_ = to_nemo_batch_kv_mode(kv_mode_);

        const size_t static_arena_used =
            (weight_arena_ ? weight_arena_->used_bytes() : 0ULL) +
            (drafter_weight_arena_ ? drafter_weight_arena_->used_bytes() : 0ULL) +
            (runtime_arena_ ? runtime_arena_->used_bytes() : 0ULL);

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
            batch_caps_.vram_weights_and_scratch       = static_arena_used;
            batch_ready_                               = false;
            printf("[OPTC-SERVER] NemoChonk continuous batching disabled (%s) -> c=1 solo mode only\n", reason);
        };

        if (kv_mode_ == KvMode::DEFECT) {
            disable_batching("DEFECT-544 KV mode (solo-only)");
            return;
        }
        if (kv_mode_ == KvMode::NVFP4) {
            disable_batching("NVFP4 KV mode (solo-only)");
            return;
        }
        if (kv_mode_ == KvMode::K6V4) {
            disable_batching("K6V4 KV mode (solo-only)");
            return;
        }
        if (!optc_nemo_batch_enabled()) {
            disable_batching("OPTC_NANO_BATCH=0 / OPTC_NO_BATCH=1");
            return;
        }
        if (cfg_.max_slots_explicit && cfg_.max_slots <= 1) {
            disable_batching("--max-slots <= 1");
            return;
        }
        if (n_gdp_layers_ > 0 && (solo_gdp_slab_base_ == nullptr || solo_gdp_slab_bytes_ == 0ULL)) {
            disable_batching("solo_gdp_slab_unavailable");
            return;
        }
        if (T_max_ < 2 || logits_rows_ < 2) {
            disable_batching("runtime_arena T_max/logits_rows < 2");
            return;
        }

        size_t free_vram = 0, total_vram = 0;
        OPTC_CK(cudaMemGetInfo(&free_vram, &total_vram));
        total_vram_bytes_ = total_vram;
        const double vram_gib = static_cast<double>(total_vram) / (1024.0 * 1024.0 * 1024.0);

        // Tight RTX 5090 VRAM ceiling: `min(95%, total - 1843 MiB)` clamped downward ONLY by `--vram-mb`!
        const size_t pct95      = static_cast<size_t>(static_cast<double>(total_vram) * 0.95);
        const size_t gib1843    = 1843ULL << 20;
        const size_t minus1843  = (total_vram > gib1843)
            ? (total_vram - gib1843)
            : (total_vram * 85ULL / 100ULL);
        size_t safe_total = std::min(pct95, minus1843);
        if (cfg_.vram_mb_override > 0) {
            safe_total = std::min(safe_total, static_cast<size_t>(cfg_.vram_mb_override) << 20);
        }
        batch_vram_budget_bytes_ = safe_total;

        const size_t measured_used = (total_vram > free_vram) ? (total_vram - free_vram) : 0ULL;
        const size_t solo_vmm_now  = vmm_kv_committed_bytes();
        const size_t static_floor  =
            (weight_arena_ ? weight_arena_->capacity_bytes() : 0ULL) +
            (drafter_weight_arena_ ? drafter_weight_arena_->capacity_bytes() : 0ULL) +
            (runtime_arena_ ? runtime_arena_->capacity_bytes() : 0ULL);
        static_vram_base_bytes_ = std::max(
            static_floor,
            (measured_used > solo_vmm_now) ? (measured_used - solo_vmm_now) : 0ULL);

        const size_t static_used   = static_vram_base_bytes_ + solo_vmm_now + (64ULL << 20);
        const size_t avail_dynamic = (safe_total > static_used) ? (safe_total - static_used) : 0ULL;

        const int max_slots_hw   = std::max(1, std::min({nemo_batch::kNemoBatchMaxSlots, T_max_, logits_rows_}));
        const int max_slots_auto = std::max(1, std::min(default_auto_max_slots("nemochonk_latent_moe", vram_gib), max_slots_hw));
        int max_slots_cfg = (cfg_.max_slots > 0)
            ? std::max(1, std::min(cfg_.max_slots, max_slots_hw))
            : max_slots_auto;

        // Exact packed 4-sub-tensor (or 3-sub-tensor for FP16 DSA) QSA KV geometry per layer per 512-tok page
        // Under Cold-KV (`DeepSelect v2`), keep index-only sub[2..3] in VmmPagedBlockPool (5.0x VRAM savings -> 8x256K+!)
        const int num_sub = nemo_batch::nemo_batch_kv_num_sub_tensors(use_fp8_dsa_);
        std::array<size_t, kPagedKvMaxSubTensors> sub_bytes{};
        sub_bytes[0] = cold_kv_enabled_ ? 256ULL : nemo_batch::nemo_batch_kv_sub0_bytes(batch_kv_mode_);
        sub_bytes[1] = cold_kv_enabled_ ? 256ULL : nemo_batch::nemo_batch_kv_sub1_bytes(batch_kv_mode_);
        sub_bytes[2] = nemo_batch::nemo_batch_kv_sub2_bytes(use_fp8_dsa_);
        sub_bytes[3] = nemo_batch::nemo_batch_kv_sub3_bytes(use_fp8_dsa_);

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
        const bool force_malloc_fallback = !use_vmm_kv_;
        const size_t min_qsa_budget = (n_qsa_layers_ > 0)
            ? std::max(chunk, paged_kv_align_up_any(qsa_page_stride, chunk))
            : 0ULL;

        if (n_qsa_layers_ > 0 && avail_dynamic < min_qsa_budget) {
            disable_batching("insufficient dynamic VRAM for QSA KV pool");
            return;
        }

        batch_state_fp16_ = optc_env_bool_flag("OPTC_NEMO_BATCH_STATE_FP16", true);
        batch_gdp_s_stride_bytes_ = batch_state_fp16_
            ? align256(static_cast<size_t>(gdp_h_) * gdp_dv_ * gdp_dk_ * sizeof(__half))
            : solo_gdp_s_stride_bytes_;
        batch_gdp_off_conv_bytes_ = batch_state_fp16_
            ? (static_cast<size_t>(n_gdp_layers_) * batch_gdp_s_stride_bytes_)
            : solo_gdp_off_conv_bytes_;
        batch_slot_slab_bytes_ = batch_state_fp16_
            ? align256(batch_gdp_off_conv_bytes_ + static_cast<size_t>(n_gdp_layers_) * solo_gdp_conv_stride_bytes_)
            : solo_gdp_slab_bytes_;

        const size_t slab_stride = (n_gdp_layers_ > 0)
            ? paged_kv_align_up(batch_slot_slab_bytes_, kPagedKvAlignBytes)
            : 0ULL;
        auto compute_slab_budget = [&](int slots_n) noexcept -> size_t {
            if (slots_n <= 0 || slab_stride == 0ULL) return 0ULL;
            const int vmm_slots = batch_state_fp16_ ? slots_n : std::max(0, slots_n - 1);
            if (vmm_slots <= 0) return 0ULL;
            const size_t raw = static_cast<size_t>(vmm_slots) * slab_stride;
            return force_malloc_fallback ? raw : std::max(chunk, paged_kv_align_up_any(raw, chunk));
        };
        auto compute_min_qsa_for_slots = [&](int slots_n, int pages_per_slot) noexcept -> size_t {
            if (n_qsa_layers_ <= 0 || qsa_page_stride == 0ULL) return 0ULL;
            const size_t raw = static_cast<size_t>(std::max(1, slots_n * pages_per_slot)) * qsa_page_stride;
            return force_malloc_fallback ? raw : std::max(chunk, paged_kv_align_up_any(raw, chunk));
        };

        // Prefer `>= 2` pages/slot (1024 tok) when `max_ctx > 512`, falling back to `>= 1` page/slot on tight VRAM!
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
        // Elastic VMM pooling: when VMM is active, reserve `qsa_kv_pool_` VA up to `avail_dynamic - slab(2)`
        // (0 B physical commit when idle!) so low concurrency (`c=2..8`) can share the full elastic pool
        // while `BatchScheduler::effective_kv_pages_for_slots` + `check_unified_vram_headroom_locked`
        // smoothly tighten KV headroom as more concurrent slabs commit up to `max_slots_cfg`!
        const size_t min_dyn_slab  = compute_slab_budget(2);
        const size_t qsa_kv_budget = (!force_malloc_fallback && avail_dynamic > min_dyn_slab)
            ? (avail_dynamic - min_dyn_slab)
            : ((avail_dynamic > slab_budget) ? (avail_dynamic - slab_budget) : 0ULL);

        batch_max_slots_hw_         = max_slots_hw;
        batch_max_slots_configured_ = max_slots_cfg;

        // 1. Initialize LazySlotStateSlab (Slot[0] zero-copy aliases `solo_gdp_slab_base_` in FP32; uniform FP16 slab under OPTC_NEMO_BATCH_STATE_FP16=1!)
        if (n_gdp_layers_ > 0 && batch_slot_slab_bytes_ > 0ULL) {
            SlotStateSlabConfig scfg{};
            scfg.max_slots                  = batch_max_slots_configured_;
            scfg.slot_bytes                 = batch_slot_slab_bytes_;
            scfg.solo_slot0_alias           = batch_state_fp16_ ? nullptr : static_cast<void*>(solo_gdp_slab_base_);
            scfg.vram_budget_bytes          = (slab_budget > 0ULL) ? slab_budget : std::max(chunk, slab_stride);
            scfg.vmm_chunk_bytes            = chunk;
            scfg.device                     = 0;
            scfg.force_cuda_malloc_fallback = force_malloc_fallback;
            if (!state_slab_.init(scfg)) {
                disable_batching(("state_slab_.init failed: " + state_slab_.last_error()).c_str());
                return;
            }
            slab_desc_.d_slot_ptrs    = state_slab_.d_slot_ptrs();
            slab_desc_.off_gdp_S      = 0ULL;
            slab_desc_.gdp_s_bytes    = batch_gdp_s_stride_bytes_;
            slab_desc_.off_gdp_conv   = batch_gdp_off_conv_bytes_;
            slab_desc_.gdp_conv_bytes = solo_gdp_conv_stride_bytes_;
            slab_desc_.n_gdp_layers   = n_gdp_layers_;
            slab_desc_.max_slots      = batch_max_slots_configured_;
            slab_desc_.s_fp16         = batch_state_fp16_ ? 1 : 0;
            state_slab_ptrs_dirty_    = false;
        }

        // 2. Initialize single-arena packed 4-sub-tensor (or 3-sub-tensor) `VmmPagedBlockPool`
        int total_pool_pages = 0;
        if (n_qsa_layers_ > 0 && qsa_page_stride > 0ULL) {
            const int max_pages_per_slot    = std::max(1, (max_ctx_ + kKvPageTokens - 1) / kKvPageTokens);
            const size_t aligned_budget     = (!force_malloc_fallback && qsa_kv_budget >= chunk)
                ? ((qsa_kv_budget / chunk) * chunk)
                : qsa_kv_budget;
            const size_t budget_pages_u     = std::max<size_t>(1ULL, aligned_budget / qsa_page_stride);
            const size_t max_useful_pages_u = static_cast<size_t>(batch_max_slots_configured_) * static_cast<size_t>(max_pages_per_slot);
            const size_t chosen_pages_u     = std::min(budget_pages_u, max_useful_pages_u);
            const int chosen_pages          = static_cast<int>(
                std::min<size_t>(chosen_pages_u, static_cast<size_t>((std::numeric_limits<int>::max)())));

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
            pcfg.enable_cow_prefix_cache    = !cold_kv_enabled_;

            if (!qsa_kv_pool_.init(pcfg)) {
                state_slab_.reset();
                disable_batching(("qsa_kv_pool_.init failed: " + qsa_kv_pool_.last_error()).c_str());
                return;
            }
            total_pool_pages = qsa_kv_pool_.stats().total_pages;
        } else {
            total_pool_pages = std::max(1, (max_ctx_ + kKvPageTokens - 1) / kKvPageTokens);
        }

        // 2b. Track D3b (`A7-v2`): Record lazy batch Cold-KV per-slot block geometry (0 B VRAM at boot!)
        batch_cold_kv_.reset();
        batch_cold_blks_per_slot_ = 0;
        if (cold_kv_enabled_ && n_qsa_layers_ > 0) {
            const int per_slot_cap_tok = std::min(max_ctx_, 262144);
            batch_cold_blks_per_slot_  = std::max(64, (per_slot_cap_tok + 7) / 8);
            const int max_total_blks   = 262144; // <= 2M total tokens across batch slots
            const int total_blks       = std::max(
                64, std::min(max_total_blks, batch_max_slots_configured_ * batch_cold_blks_per_slot_));
            batch_cold_blks_per_slot_  = std::max(8, total_blks / std::max(1, batch_max_slots_configured_));
        }

        // 3. Populate BatchCapabilities & CPU-only Batched DFlash-2 Ring Geometry (0 B VRAM at boot!)
        const bool can_batch_spec =
            drafter_enabled_ &&
            (dflash_cfg_.n_layers > 0) &&
            (dflash_cfg_.n_layers <= nemo_batch::kNemoBatchDFlash2MaxLayers) &&
            !dflash_cfg_.target_layer_ids.empty() &&
            (dflash_sel_hidden_proj_ != nullptr) &&
            (dflash_sel_pred_cb_ != nullptr) &&
            (dflash_sel_succ_cb_ != nullptr) &&
            (dflash_cfg_.conv_kernel_size == 2 || dflash_cfg_.conv_kernel_size == 4) &&
            (dflash_cfg_.selector_top_k > 0 && dflash_cfg_.selector_top_k <= 32) &&
            (T_max_ >= nemo_batch::kNemoBatchSpecMaxTokens);

        draft_slab_owner_.fill(-1);
        batch_dflash_window_.fill(0);
        batch_dflash_rcap_.fill(0);
        batch_dflash_layer_elem_off_.fill(0ULL);
        draft_kv_slot_bytes_      = 0ULL;
        batch_dflash_ingest_desc_ = nemo_batch::NemoBatchDFlash2IngestDesc{};

        if (can_batch_spec) {
            batch_dflash_ingest_desc_.n_layers         = dflash_cfg_.n_layers;
            batch_dflash_ingest_desc_.Hkv              = dflash_cfg_.Hkv;
            batch_dflash_ingest_desc_.uniform_ring_cap = 0;
            batch_dflash_ingest_desc_.rope_theta       = dflash_cfg_.rope_theta;
            batch_dflash_ingest_desc_.eps              = dflash_cfg_.rms_norm_eps;
            size_t total_elems = 0ULL;
            for (int l = 0; l < dflash_cfg_.n_layers; ++l) {
                const DFlash2LayerW& DL = dflash_layers_[static_cast<size_t>(l)];
                const int w_l = DL.is_full_attn
                    ? std::min(1024, max_ctx_)
                    : std::min(1024, DL.window);
                const int rcap_l = w_l + 16;
                batch_dflash_window_[static_cast<size_t>(l)]         = w_l;
                batch_dflash_rcap_[static_cast<size_t>(l)]           = rcap_l;
                batch_dflash_layer_elem_off_[static_cast<size_t>(l)] = total_elems;
                batch_dflash_ingest_desc_.k_norm_w[l]   = DL.k_norm_w;
                batch_dflash_ingest_desc_.ring_caps[l]  = rcap_l;
                batch_dflash_ingest_desc_.apply_rope[l] = DL.apply_rope ? 1u : 0u;
                total_elems += 2ULL * static_cast<size_t>(dflash_cfg_.Hkv) *
                               static_cast<size_t>(rcap_l) * static_cast<size_t>(dflash_cfg_.D);
            }
            draft_kv_slot_bytes_ = align256(total_elems * sizeof(__nv_bfloat16));
        }

        batch_caps_.supports_continuous_batching   = true;
        batch_caps_.supports_solo_promotion        = !cold_kv_enabled_;
        batch_caps_.supports_batch_speculation     = can_batch_spec;
        batch_caps_.supports_batch_logprobs        = true;
        batch_caps_.supports_response_format       = true;
        // Keep batch-spec opt-in (`OPTC_BATCH_SPEC=1`) on Nano: 512E top-10 2.12 bpw plain graphed
        // decode already reads ~2.15 GB/step (~415 t/s), so unpruned linear batch-spec loses for K>=2/c>=2.
        batch_caps_.batch_spec_default_on          = false;
        batch_caps_.batch_spec_min_decode_ops      = 1;
        batch_caps_.batch_spec_auto_max_slots      = can_batch_spec ? optc_nemo_batch_spec_auto_max_slots() : 0;
        batch_caps_.batch_spec_max_slots           = can_batch_spec ? nemo_batch::kNemoBatchSpecMaxSlots : 0;
        batch_caps_.batch_spec_max_k_c1            = can_batch_spec ? 7 : 0;
        batch_caps_.batch_spec_max_k_low           = can_batch_spec ? 7 : 0;
        batch_caps_.batch_spec_max_k_high          = can_batch_spec ? 3 : 0;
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
        batch_caps_.vram_weights_and_scratch       = static_arena_used;
        batch_caps_.dynamic_vram_budget_bytes      = force_malloc_fallback ? 0ULL : avail_dynamic;
        const int batch_pf_cap                     = std::min(nemo_batch::kNemoBatchMaxTokBudget, T_max_);
        batch_caps_.recommended_b_tok              = std::min(512, batch_pf_cap);
        batch_caps_.max_prefill_b_tok              = batch_pf_cap;
        batch_caps_.max_spec_slots                 = 16;
        batch_caps_.uses_heavy_drafter             = drafter_enabled_;
        batch_caps_.max_context_per_slot           = max_ctx_;
        batch_ready_                               = true;

        printf("[OPTC-SERVER] NemoChonk Continuous Batching: ON (max_slots=%d/%d, kv_pages=%d [%d tok], "
               "gdp_slab=%.2f MiB/slot [gdp_S=%s], qsa_page=%.2f MiB, kv_mode=%d, sub=%d, b_tok=%d/%d, cow_gdp_cap=%zu MiB, 0 MiB idle)\n",
               batch_max_slots_configured_, batch_max_slots_hw_, total_pool_pages,
               batch_caps_.context_pool_tokens,
               static_cast<double>(slab_stride) / (1024.0 * 1024.0),
               batch_state_fp16_ ? "fp16" : "fp32",
               static_cast<double>(batch_caps_.kv_bytes_per_page) / (1024.0 * 1024.0),
               static_cast<int>(batch_kv_mode_), num_sub,
               batch_caps_.recommended_b_tok, batch_caps_.max_prefill_b_tok,
               max_cow_gdp_bytes_ >> 20);
    }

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
    cudaStream_t st_hydra_  = nullptr;
    cudaEvent_t  ev_done_          = nullptr;
    cudaEvent_t  ev_fork_          = nullptr;
    cudaEvent_t  ev_join_          = nullptr;
    cudaEvent_t  ev_dsa_fork_      = nullptr;
    cudaEvent_t  ev_dsa_read_done_ = nullptr;
    cudaEvent_t  ev_dsa_join_      = nullptr;
    cudaEvent_t  ev_rtr_fork_      = nullptr;
    cudaEvent_t  ev_rtr_join_      = nullptr;
    cudaEvent_t  ev_commit_fork_   = nullptr;
    cudaEvent_t  ev_commit_join_   = nullptr;
    cudaEvent_t  ev_snap_start_          = nullptr;
    cudaEvent_t  ev_snap_gdp_done_       = nullptr;
    cudaEvent_t  ev_snap_all_done_       = nullptr;
    cudaEvent_t  ev_restore_target_done_ = nullptr;
    cudaEvent_t  ev_restore_all_done_    = nullptr;
    cudaEvent_t  ev_hydra_h0_done_       = nullptr;
    bool         hydra_h0_event_pending_ = false;
    bool         snap_in_flight_         = false;
    bool         snap_phase2_pending_    = false;
    bool         restore_in_flight_      = false;
    bool         restore_target_fenced_  = false;
    bool         restore_all_fenced_     = false;

    // Zero-Tax Inline FP16 Rank-1 Thinkingless Steering state (0 B when unused)
    bool                   tl_loaded_                    = false;
    ThinkinglessEffortGate tl_gate_                      = ThinkinglessEffortGate::High;
    float                  tl_default_scale_             = 0.0f;
    uint64_t               tl_fingerprint_               = 0ULL;
    float                  solo_tl_scale_                = 0.0f;
    uint64_t               live_steering_salt_           = 0ULL;
    float*                 d_tl_weights_buf_             = nullptr;
    float*                 d_tl_solo_scale_              = nullptr;
    float*                 d_tl_batch_row_scales_        = nullptr;
    float*                 h_tl_batch_row_scales_pinned_ = nullptr;
    int                    tl_batch_row_cap_             = 0;
    PinnedHostBuf snap_pool_buf_;
    PinnedHostBuf snap_small_pool_buf_;
    std::unique_ptr<StaticVramArena> weight_arena_;
    std::unique_ptr<StaticVramArena> drafter_weight_arena_;
    std::unique_ptr<StaticVramArena> runtime_arena_;

    // Target weights
    const __nv_bfloat16*         d_embed_w_ = nullptr;
    bool                         vocab_block_embed_ = false;
    struct VocabBlockV1Deleter {
        void operator()(nemo_launch::VocabBlockV1Handle* p) const noexcept {
            nemo_launch::destroy_vocab_block_v1(p);
        }
    };
    std::unique_ptr<nemo_launch::VocabBlockV1Handle, VocabBlockV1Deleter> vb1_embed_;
    const float*                 d_readout_logit_ = nullptr;
    const float*                 d_final_norm_w_ = nullptr;
    Exl3LinearW                  lm_head_{};
    bool                         has_mxfp4_weights_    = false;
    bool                         has_non_exl3_weights_ = false;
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
    __half2*                     d_defect_kv_cb_ = nullptr; // optional [n_qsa_layers, Hkv, 128, 16] __half2 (DKM1)
    uint64_t                     defect_kv_cb_hash_ = 0;    // FNV-1a 64-bit hash of loaded DKM1 codebook (0 if Zero-Cal)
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
    int     gdp_sub_cap_  = 0;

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
    int32_t* d_dflash_l4_topk_ = nullptr; // [idx_budget] Wave N6-6b Layer-36 QSA top-K for DFlash-2 L4 sparse attn

    // Track D3b (`A7-v2`): DeepSelect v2 8-Token Micro-Page Cold-KV + StrideKV State
    bool     cold_kv_enabled_         = false;
    bool     cold_kv_prefetch_        = false;
    int      kv_retrieve_stride_      = 1;
    int      stride_topk_cap_         = 0;
    size_t   stride_topk_layer_elems_ = 0;
    int32_t* d_dsa_topk_prev_         = nullptr; // [n_qsa_layers, stride_topk_cap, idx_budget]
    int32_t* d_stride_step_           = nullptr; // [1] device step counter for solo StrideKV
    int32_t* d_stride_prev_pos_       = nullptr; // [1] last full-DSA anchor pos for solo StrideKV
    int32_t* d_batch_stride_step_     = nullptr; // [1] device step counter for batch StrideKV
    int32_t* d_batch_stride_prev_pos_ = nullptr; // [max_slots] last full-DSA pos per batch slot
    int      last_batch_stride_B_     = 0;
    std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> last_batch_stride_slots_{};
    std::array<int32_t, nemo_batch::kNemoBatchMaxSlots> last_batch_stride_pos_{};
    int      cold_early_cap_          = 0;
    __half*  d_idx_x_early_           = nullptr; // [cold_early_cap, H] dedicated early tap buffer (never d_x_norm_!)
    __half*  d_idx_q_prev_            = nullptr; // [n_qsa_layers, cold_early_cap, idx_h, idx_d] FP16
    uint8_t* d_idx_q_prev_valid_      = nullptr; // [n_qsa_layers]
    std::vector<int>  early_tap_target_layer_;   // [n_layers] -> target QSA layer L (or -1)
    std::vector<bool> qsa_has_early_tap_;        // [n_qsa_layers]
    std::vector<int>  early_dsa_handle_idx_;     // [n_qsa_layers] -> dense conditional handle index (or -1)
    std::vector<int>  qsa_layer_indices_;        // [n_qsa_layers] -> ascending layer indices of QSA layers
    int               n_early_tap_layers_ = 0;
    int               last_layer_prefill_passes_    = 0;
    int               last_layer_prefill_width_     = 0;
    uint64_t          last_layer_prefill_readbacks_ = 0;
    struct ColdKvV2Deleter {
        void operator()(nemo_launch::ColdKvV2Handle* p) const noexcept {
            nemo_launch::destroy_cold_kv_v2(p);
        }
    };
    std::unique_ptr<nemo_launch::ColdKvV2Handle, ColdKvV2Deleter> cold_kv_;
    std::unique_ptr<nemo_launch::ColdKvV2Handle, ColdKvV2Deleter> batch_cold_kv_;
    int batch_cold_blks_per_slot_ = 0;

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

    void*     d_exl3_ws_ = nullptr;
    size_t    exl3_ws_bytes_ = 0;
    void*     d_exl3_ws_moe_ = nullptr;
    size_t    exl3_ws_moe_bytes_ = 0;
    uint32_t* d_fsk_done_main_ = nullptr; // [256 * 32] 128B-padded FSK counters for st_main_
    uint32_t* d_fsk_done_moe_  = nullptr; // [256 * 32] 128B-padded FSK counters for st_moe_
    int       moe_w2_prefill_mode_ = 2;   // Per-runner W2 prefill mode (never mutates global dispatch_control!)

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
    struct alignas(64) SamStageMapped {
        int32_t toks[nemo_launch::kMaxSamTokens];
        int32_t poss[nemo_launch::kMaxSamTokens];
    };
    nemo_launch::MappedIoBlock*     h_mapped_io_ = nullptr;
    nemo_launch::MappedIoBlock*     d_mapped_io_ = nullptr;
    nemo_launch::WhileIoMapped*     h_while_io_ = nullptr;
    nemo_launch::WhileIoMapped*     d_while_io_ = nullptr;
    nemo_launch::SpecWhileIoMapped* h_spec_while_io_ = nullptr;
    nemo_launch::SpecWhileIoMapped* d_spec_while_io_ = nullptr;
    SamStageMapped*                 h_sam_stage_ = nullptr;
    SamStageMapped*                 d_sam_stage_ = nullptr;

    // CUDA Graphs (SS-1: raw cudaGraph_t templates destroyed immediately after cudaGraphInstantiate!)
    cudaGraphExec_t g_dec_greedy_exec_ = nullptr;
    cudaGraphExec_t g_dec_sample_exec_ = nullptr;
    cudaGraphExec_t g_while_greedy_exec_ = nullptr;
    cudaGraphExec_t g_while_sample_exec_ = nullptr;
    cudaGraphExec_t g_spec_greedy_exec_ = nullptr;
    cudaGraphExec_t g_spec_sample_exec_ = nullptr;
    cudaGraphExec_t g_spec_while_greedy_exec_ = nullptr;
    cudaGraphExec_t g_spec_while_sample_exec_ = nullptr;
    cudaGraphExec_t g_sam_greedy_exec_[kNumSamBuckets]{};
    cudaGraphExec_t g_sam_sample_exec_[kNumSamBuckets]{};
    std::unique_ptr<SessionSam> session_sam_;
    std::thread                 bg_warmup_thread_;
    std::atomic<bool>           bg_warmup_stop_{false};

    // Prefix cache (live VRAM sequence + Track D3a-2 multi-branch RadixPrefixPool<PrefixSnapshot>)
    std::vector<int32_t>                        live_tokens_;
    bool                                        live_valid_ = false;
    bool                                        live_has_logits_ = false;
    int32_t                                     live_next_tok_ = 0;
    bool                                        live_has_next_tok_ = false;
    RadixPrefixPool<PrefixSnapshot>             prefix_pool_{1};
    RadixPrefixPool<PrefixSnapshot>::NodeId     pending_snap_node_id_ = RadixPrefixPool<PrefixSnapshot>::kInvalidNode;
    InplacePrefixCheckpoint                     inplace_prefix_;

    // Wave 2B Lever #3: Online Bayesian Speculation Controller + Short-Hit SAM K=4..15
    BayesianSpecController     bayesian_spec_;
    uint64_t                   bayesian_sam_short_rounds_ = 0;
    uint64_t                   bayesian_sam_burst_rounds_ = 0;

    // Wave 2B Lever #4: CUDA VMM Lazy KV Backing
    bool                           use_vmm_kv_ = true;
    bool                           vmm_kv_active_ = false;
    int                            vmm_committed_slots_ = 0;
    std::vector<QsaVmmLayerArenas> qsa_vmm_;

    // Wave 2B Lever #5 + Track D3a-1: Persistent NVMe Disk KV Prefix Cache + Lazy Async IOCP/DMA Staging Ring
    std::unique_ptr<DiskKvCache> disk_kv_cache_;
    DiskKvDmaStagingRing         disk_kv_dma_ring_;
    std::string                  disk_model_fp_;
    std::string                  disk_kv_mode_;
    uint64_t                     disk_kv_hits_ = 0;
    uint64_t                     disk_kv_writes_ = 0;

    // Phase 4a Continuous Batching (`c=2..64`) Runtime Geometry, VMM Pools, Scratch & Promotion State
    int      T_max_                      = 0;
    int      logits_rows_                = 16;
    uint8_t* solo_gdp_slab_base_         = nullptr;
    size_t   solo_gdp_slab_bytes_        = 0;
    size_t   solo_gdp_s_stride_bytes_    = 0;
    size_t   solo_gdp_conv_stride_bytes_ = 0;
    size_t   solo_gdp_off_conv_bytes_    = 0;
    bool     batch_state_fp16_           = false;
    size_t   batch_slot_slab_bytes_      = 0;
    size_t   batch_gdp_s_stride_bytes_   = 0;
    size_t   batch_gdp_off_conv_bytes_   = 0;

    size_t                                                      total_vram_bytes_           = 0;
    size_t                                                      static_vram_base_bytes_     = 0;
    size_t                                                      batch_vram_budget_bytes_    = 0;
    int                                                         batch_max_slots_hw_         = 1;
    int                                                         batch_max_slots_configured_ = 1;
    bool                                                        batch_ready_                = false;
    bool                                                        state_slab_ptrs_dirty_      = false;
    nemo_batch::NemoBatchKvMode                                 batch_kv_mode_              = nemo_batch::NEMO_KV_K8V8;
    nemo_batch::NemoBatchStateSlabDesc                          slab_desc_{};
    BatchCapabilities                                           batch_caps_{};
    VmmPagedBlockPool                                           qsa_kv_pool_{};
    LazySlotStateSlab                                           state_slab_{};
    std::array<NemoBatchSlotState, nemo_batch::kNemoBatchMaxSlots> batch_slots_{};

    // PR #39 Batched Speculation (`c=2..8`) Lazy 8-Slot Draft KV Slab + Lazy Arena (0 B idle / c=1 / c>8!)
    LazySlotStateSlab                                                          draft_kv_slab_{};
    bool                                                                       draft_kv_slab_ptrs_dirty_ = false;
    std::array<int32_t, nemo_batch::kNemoBatchSpecMaxSlots>                    draft_slab_owner_{};
    std::array<int, nemo_batch::kNemoBatchDFlash2MaxLayers>                    batch_dflash_window_{};
    std::array<int, nemo_batch::kNemoBatchDFlash2MaxLayers>                    batch_dflash_rcap_{};
    std::array<size_t, nemo_batch::kNemoBatchDFlash2MaxLayers>                 batch_dflash_layer_elem_off_{};
    size_t                                                                     draft_kv_slot_bytes_ = 0;
    nemo_batch::NemoBatchDFlash2IngestDesc                                     batch_dflash_ingest_desc_{};

    uint8_t*                                   d_batch_spec_arena_              = nullptr;
    size_t                                     batch_spec_arena_bytes_          = 0;
    nemo_batch::NemoBatchGdpCommitCacheDesc    batch_gdp_commit_cache_{};
    __nv_bfloat16*                             d_batch_tap_buf_                 = nullptr;
    __nv_bfloat16*                             d_batch_tap_compact_             = nullptr;
    __nv_bfloat16*                             d_batch_ctx_proj_                = nullptr;
    __nv_bfloat16*                             d_batch_ctx_kv_                  = nullptr;
    int32_t*                                   d_batch_draft_tok_ids_           = nullptr;
    int32_t*                                   d_batch_draft_abs_pos_           = nullptr;
    int32_t*                                   d_batch_draft_verify_toks_       = nullptr;
    __nv_bfloat16*                             d_batch_draft_h_                 = nullptr;
    __nv_bfloat16*                             d_batch_draft_norm_              = nullptr;
    __nv_bfloat16*                             d_batch_draft_conv_out_          = nullptr;
    __nv_bfloat16*                             d_batch_draft_delta_             = nullptr;
    __nv_bfloat16*                             d_batch_draft_qkv_               = nullptr;
    __nv_bfloat16*                             d_batch_draft_q_                 = nullptr;
    __nv_bfloat16*                             d_batch_draft_k_                 = nullptr;
    __nv_bfloat16*                             d_batch_draft_v_                 = nullptr;
    __nv_bfloat16*                             d_batch_draft_attn_out_          = nullptr;
    __nv_bfloat16*                             d_batch_draft_gu_                = nullptr;
    __nv_bfloat16*                             d_batch_draft_act_               = nullptr;
    __nv_bfloat16*                             d_batch_draft_sub_out_           = nullptr;
    __nv_bfloat16*                             d_batch_sel_z_                   = nullptr;
    float*                                     d_batch_sel_blk_val_             = nullptr;
    int32_t*                                   d_batch_sel_blk_idx_             = nullptr;
    float*                                     d_batch_sel_cand_unary_          = nullptr;
    int32_t*                                   d_batch_sel_cand_ids_            = nullptr;
    float*                                     d_batch_swa_part_m_              = nullptr;
    float*                                     d_batch_swa_part_l_              = nullptr;
    float*                                     d_batch_swa_part_o_              = nullptr;
    nemo_batch::NemoBatchSpecDraftMetaDevice*  d_batch_spec_draft_meta_         = nullptr;
    nemo_batch::NemoBatchSpecCommitMetaDevice* d_batch_spec_commit_meta_        = nullptr;
    nemo_batch::NemoBatchSpecDraftMetaDevice*  h_batch_spec_draft_meta_pinned_  = nullptr;
    nemo_batch::NemoBatchSpecCommitMetaDevice* h_batch_spec_commit_meta_pinned_ = nullptr;
    int32_t*                                   h_batch_spec_verify_toks_mapped_ = nullptr;
    int32_t*                                   d_batch_spec_verify_toks_mapped_ = nullptr;
    // Conditional logits & sampler scratch (allocated ONLY when `logits_rows_ < 32`!)
    float*                                     d_batch_spec_logits_             = nullptr;
    float*                                     d_batch_spec_samp_blk_val_       = nullptr;
    int32_t*                                   d_batch_spec_samp_blk_idx_       = nullptr;
    int32_t*                                   d_batch_spec_out_tok_            = nullptr;

    // Device & pinned host scratch for continuous batching (allocated lazily on first batch/rep-pen use)
    bool                                     batch_scratch_initialized_          = false;
    bool                                     batch_pen_device_zeroed_            = false;
    nemo_batch::NemoBatchStepDescDevice*     d_batch_step_desc_                  = nullptr;
    nemo_batch::NemoBatchStepDescDevice*     h_batch_step_desc_pinned_           = nullptr;
    nemo_batch::NemoBatchSampleParamsDevice* d_batch_sp_                         = nullptr;
    nemo_batch::NemoBatchSampleParamsDevice* h_batch_sp_pinned_                  = nullptr;
    int32_t*                                 h_batch_tok_in_pinned_              = nullptr;
    int32_t*                                 h_batch_out_tok_mapped_             = nullptr;
    int32_t*                                 d_batch_out_tok_mapped_             = nullptr;
    nemo_batch::NemoBatchPenaltyEntry*       d_batch_pen_entries_                = nullptr;
    nemo_batch::NemoBatchPenaltyEntry*       h_batch_pen_entries_pinned_         = nullptr;
    nemo_batch::NemoBatchPenaltyEntry*       d_batch_pen_overflow_               = nullptr;
    size_t                                   d_batch_pen_overflow_cap_           = 0;
    int32_t*                                 d_batch_pen_row_offsets_            = nullptr;
    int32_t*                                 h_batch_pen_row_offsets_pinned_     = nullptr;
    int32_t*                                 d_batch_pen_use_pen_                = nullptr;
    int32_t*                                 h_batch_pen_use_pen_pinned_         = nullptr;
    int32_t*                                 d_batch_pen_overflow_flags_         = nullptr;
    int32_t*                                 h_batch_pen_overflow_flags_pinned_  = nullptr;
    nemo_batch::NemoSoloQsaLayerSrc*         d_solo_qsa_layer_srcs_              = nullptr;
    size_t                                   d_solo_qsa_layer_srcs_cap_          = 0;

    // Track D5: Lazy GPU top-K logprobs scratch (`0 B` idle when `logprobs == false`)
    bool                 lp_scratch_initialized_ = false;
    GpuTokenLogprobPod*  d_lp_out_               = nullptr;
    GpuTokenLogprobPod*  h_lp_out_pinned_        = nullptr;
    int32_t*             d_lp_row_idx_           = nullptr;
    int32_t*             h_lp_row_idx_           = nullptr;
    int32_t*             d_lp_chosen_            = nullptr;
    int32_t*             h_lp_chosen_            = nullptr;
    int32_t*             d_lp_top_ks_            = nullptr;
    int32_t*             h_lp_top_ks_            = nullptr;
    float*               d_lp_raw_logits_        = nullptr;
    FsmVocabCache        fsm_vcache_;
    FsmGpuMaskBuffer     fsm_mask_buf_;
    int                  lp_raw_logits_rows_     = 0;

    // 11-Bucket Decode CUDA Graphs ({1,2,4,8,16,24,32,40,48,56,64}) + D3b A1 Batched-Spec Draft/Verify Graphs
    struct BatchDecodeGraphEntry {
        cudaGraphExec_t exec = nullptr;
    };
    std::array<BatchDecodeGraphEntry, nemo_batch::kNemoBatchNumBuckets> batch_decode_graphs_{};
    std::unordered_map<uint32_t, cudaGraphExec_t> batch_draft_graphs_;
    std::unordered_map<uint32_t, cudaGraphExec_t> batch_spec_verify_graphs_;
    uint8_t*                    batch_graph_kv_pool_base_    = nullptr;
    int32_t*                    batch_graph_block_tables_    = nullptr;
    int32_t                     batch_graph_max_slots_       = 0;
    int32_t                     batch_graph_bt_stride_       = 0;
    void* const*                batch_graph_slab_ptrs_       = nullptr;
    nemo_batch::NemoBatchKvMode batch_graph_kv_mode_         = nemo_batch::NEMO_KV_K8V8;
    const void*                 batch_graph_cold_kv_         = nullptr;
    const uint8_t*              batch_graph_spec_arena_      = nullptr;
    void* const*                batch_graph_draft_slab_ptrs_ = nullptr;
    const float*                batch_graph_spec_logits_     = nullptr;

    // Host-pinned GDP CoW prefix cache (reusable pinned slabs + per-entry `cudaEvent_t` sync before recycle)
    size_t                                           max_cow_gdp_bytes_   = 0;
    size_t                                           batch_cow_gdp_bytes_ = 0;
    uint64_t                                         batch_cow_gdp_tick_  = 0;
    std::unordered_map<uint64_t, BatchCowGdpEntry>   batch_cow_gdp_cache_;
    std::vector<PinnedCowSlab>                       batch_cow_pinned_pool_;

    // Solo -> Batch Mid-Generation Promotion Handoff State
    std::atomic<bool>                       solo_promote_requested_{false};
    bool                                    solo_promoted_pending_     = false;
    SoloPromoteHandoff                      pending_solo_handoff_{};
    nemo_batch::NemoBatchSampleParamsDevice pending_solo_sp_{};
    bool                                    pending_solo_use_pen_      = false;
    bool                                    pending_solo_pen_overflow_ = false;
    std::map<int32_t, int32_t>              pending_solo_pen_counts_;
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
    PendingSoloThinkState pending_solo_think_{};
    void flush_router_telemetry_locked() noexcept {
        if (d_sticky_accum_ == nullptr) return;
        nemo_launch::Exl3StickyRouterAccumPod h_acc{};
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

    int count_active_batch_slots_locked() const noexcept {
        int n = 0;
        for (int s = 0; s < batch_max_slots_configured_; ++s) {
            if (batch_slots_[static_cast<size_t>(s)].active) ++n;
        }
        return n;
    }

    void upload_batch_tl_row_scales_locked(const int32_t* row_slot_ids, int R_total, cudaStream_t stream) {
        if (!tl_loaded_ || R_total <= 0) return;
        const int n = std::min(R_total, tl_batch_row_cap_);
        for (int r = 0; r < n; ++r) {
            const int32_t sid = row_slot_ids[r];
            h_tl_batch_row_scales_pinned_[r] =
                (sid >= 0 && sid < batch_max_slots_configured_)
                    ? batch_slots_[static_cast<size_t>(sid)].tl_scale
                    : 0.0f;
        }
        OPTC_CK(cudaMemcpyAsync(
            d_tl_batch_row_scales_, h_tl_batch_row_scales_pinned_,
            static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    void load_thinkingless_adapter_locked() {
        ThinkinglessEffortGate parsed_gate = ThinkinglessEffortGate::High;
        if (!parse_thinkingless_effort_gate(cfg_.thinkingless_effort_gate, parsed_gate)) {
            throw std::runtime_error(
                "NemoChonkRunner: invalid --thinkingless-effort-gate '" + cfg_.thinkingless_effort_gate + "'");
        }
        ThinkinglessAdapter adapter;
        std::string load_err;
        auto dim_resolver = [&](int layer_id, ThinkinglessTargetKind target, int& in_dim, int& out_dim) -> bool {
            if (layer_id < 0 || layer_id >= n_layers_) return false;
            const auto& L = layers_[static_cast<size_t>(layer_id)];
            switch (target) {
                case ThinkinglessTargetKind::AttnOProj:
                    in_dim  = (L.mixer == MixerKind::GDP) ? (gdp_h_ * gdp_dv_) : (qsa_hq_ * qsa_d_);
                    out_dim = H_;
                    return true;
                case ThinkinglessTargetKind::AttnGateProj:
                    if (L.mixer != MixerKind::GDP) return false;
                    in_dim  = H_;
                    out_dim = gdp_h_ * gdp_dv_;
                    return true;
                case ThinkinglessTargetKind::AttnResidual:
                    in_dim  = H_;
                    out_dim = H_;
                    return true;
            }
            return false;
        };
        if (!load_thinkingless_adapter_safetensors(cfg_.thinkingless_path, n_layers_, dim_resolver, adapter, load_err)) {
            throw std::runtime_error("NemoChonkRunner: failed to load Thinkingless adapter: " + load_err);
        }

        auto align16_f = [](size_t n) noexcept -> size_t { return (n + 15ULL) & ~15ULL; };
        size_t total_floats = 0;
        for (const auto& e : adapter.entries) {
            total_floats += align16_f(e.a_vec.size()) + align16_f(e.b_vec.size());
        }
        std::vector<float> host_pack(total_floats, 0.0f);
        size_t cursor = 0;
        struct BindSpec {
            int layer_id;
            ThinkinglessTargetKind target;
            size_t a_off;
            size_t b_off;
        };
        std::vector<BindSpec> binds;
        binds.reserve(adapter.entries.size());
        int n_o = 0, n_g = 0, n_r = 0;
        for (const auto& e : adapter.entries) {
            const size_t a_off = cursor;
            std::memcpy(host_pack.data() + a_off, e.a_vec.data(), e.a_vec.size() * sizeof(float));
            cursor += align16_f(e.a_vec.size());
            const size_t b_off = cursor;
            std::memcpy(host_pack.data() + b_off, e.b_vec.data(), e.b_vec.size() * sizeof(float));
            cursor += align16_f(e.b_vec.size());
            binds.push_back(BindSpec{e.layer_id, e.target, a_off, b_off});
            if (e.target == ThinkinglessTargetKind::AttnOProj) ++n_o;
            else if (e.target == ThinkinglessTargetKind::AttnGateProj) ++n_g;
            else ++n_r;
        }

        OPTC_CK(cudaMalloc(&d_tl_weights_buf_, total_floats * sizeof(float)));
        OPTC_CK(cudaMemcpy(d_tl_weights_buf_, host_pack.data(), total_floats * sizeof(float), cudaMemcpyHostToDevice));
        OPTC_CK(cudaMalloc(&d_tl_solo_scale_, sizeof(float)));
        const float zero_f = 0.0f;
        OPTC_CK(cudaMemcpy(d_tl_solo_scale_, &zero_f, sizeof(float), cudaMemcpyHostToDevice));
        tl_batch_row_cap_ = std::max(T_max_, nemo_batch::kNemoBatchMaxTokBudget);
        OPTC_CK(cudaMalloc(&d_tl_batch_row_scales_, static_cast<size_t>(tl_batch_row_cap_) * sizeof(float)));
        OPTC_CK(cudaMemset(d_tl_batch_row_scales_, 0, static_cast<size_t>(tl_batch_row_cap_) * sizeof(float)));
        OPTC_CK(cudaMallocHost(&h_tl_batch_row_scales_pinned_, static_cast<size_t>(tl_batch_row_cap_) * sizeof(float)));
        std::memset(h_tl_batch_row_scales_pinned_, 0, static_cast<size_t>(tl_batch_row_cap_) * sizeof(float));

        for (const auto& b : binds) {
            auto& L = layers_[static_cast<size_t>(b.layer_id)];
            const float* pa = d_tl_weights_buf_ + b.a_off;
            const float* pb = d_tl_weights_buf_ + b.b_off;
            if (b.target == ThinkinglessTargetKind::AttnOProj) {
                L.tl_o_a = pa; L.tl_o_b = pb;
            } else if (b.target == ThinkinglessTargetKind::AttnGateProj) {
                L.tl_gate_a = pa; L.tl_gate_b = pb;
            } else {
                L.tl_res_a = pa; L.tl_res_b = pb;
            }
        }

        tl_gate_          = parsed_gate;
        tl_default_scale_ = canonicalize_thinkingless_scale(cfg_.thinkingless_scale);
        tl_fingerprint_   = adapter.fingerprint;
        tl_loaded_        = true;
        std::fprintf(stderr,
            "[nemochonk] Thinkingless Rank-1 steering active: %zu sites (o_proj=%d gate_proj=%d residual=%d) | "
            "scale=%.3f gate=%s | vram=%.1f KiB | fp=%016llx\n",
            adapter.size(), n_o, n_g, n_r,
            static_cast<double>(tl_default_scale_), thinkingless_effort_gate_name(tl_gate_),
            static_cast<double>(total_floats * sizeof(float)) / 1024.0,
            static_cast<unsigned long long>(tl_fingerprint_));
    }

    HydraEagleArchCRuntime hydra_;
    bool hydra_enabled_ = false;
    nemo_launch::MoeRouterPrunePod         moe_prune_cfg_{};
    bool                                   sticky_router_tel_enabled_ = false;
    bool                                   sticky_router_tel_per_req_ = true;
    nemo_launch::Exl3StickyRouterAccumPod* d_sticky_accum_            = nullptr;
    mutable std::mutex                     router_tel_mu_;
    nemo_launch::Exl3StickyRouterAccumPod  last_router_tel_{};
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
