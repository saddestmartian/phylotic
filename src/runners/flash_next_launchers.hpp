#pragma once
// Pure C++20 internal launcher interface for Flash-Next 125B EXL3 Runner (`flash_next_launchers.hpp`)
// ZERO `kernels/*.cuh` includes! Compiled by pure C++20 `cl.exe` (host TU) and `nvcc` (disjoint kernel TUs).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace optc {
struct GpuTokenLogprobPod;
namespace fast_boot {
struct FastBootStats;
} // namespace fast_boot
} // namespace optc

namespace optc::fn_launch {

// ============================================================================
// Constants
// ============================================================================
inline constexpr int   kGdnD                = 128;
inline constexpr float kGdnQScale           = 0.08838834764831845f; // 1 / sqrt(128)
inline constexpr int   kIdxTopKBlk          = 512;                  // 2048 / 4
inline constexpr int   kIdxSlotCap          = 513;                  // 512 complete + 1 partial tail block
inline constexpr int   kMaxSpecCap          = 64;                   // Covers B=8 DFlash-2 & K=63 SessionSam
inline constexpr int   kPleTreeMaxT         = 32;                   // Track A A9: Async Tree-32 PLE prefetcher cap
inline constexpr int   kMaxTopK             = 64;
inline constexpr int   kWhileRingCap        = 256;
inline constexpr int   kSpecWhileMaxRnd     = 64;
inline constexpr int   kSpecMaxB            = 16;
inline constexpr int   kMaxEos              = 8;
inline constexpr int   kMaxIdxIfHandles     = 32;
inline constexpr int   kDFlash2MaxBlockSize = 32;
inline constexpr int   kDFlash2MaxLayers    = 8;

// ============================================================================
// Device / Mapped-Host POD Structs
// ============================================================================
struct SampleParamsDevice {
    int      top_k              = 1;
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    float    min_p              = 0.0f;
    uint64_t seed               = 0x517CC1B727220A95ULL;
    float    presence_penalty   = 0.0f;
    float    frequency_penalty  = 0.0f;
    float    repetition_penalty = 1.0f;
};

struct alignas(64) MappedStepIO {
    volatile int32_t out_tok[64];
    volatile int32_t draft_tok[64];
};

struct alignas(64) WhileControlDevice {
    uint32_t steps_executed;
    uint32_t max_steps;
    int32_t  vocab_size;
    int32_t  use_pen;
    int32_t  num_eos;
    int32_t  eos_ids[kMaxEos];
};

struct alignas(64) WhileMappedIO {
    volatile int32_t host_cancel;
    volatile int32_t out_ring[kWhileRingCap];
};

struct alignas(64) SpecWhileRoundRecord {
    volatile int32_t n_commit_ready;
    int32_t          accepted_draft;
    int32_t          draft_tok[kSpecMaxB];
    int32_t          pred_tok[kSpecMaxB];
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
    int32_t  eos_ids[kMaxEos];
    int32_t  next_anchor_tok;
    int32_t  next_anchor_pos;
    int32_t  last_accepted; // 0..B-1 (for linear rollback/commit)
    int32_t  last_n_commit; // 1..B
};

struct alignas(64) SpecWhileMappedIO {
    volatile int32_t     host_cancel;
    volatile uint32_t    rounds_executed;
    volatile int32_t     next_anchor_tok;
    volatile int32_t     next_anchor_pos;
    SpecWhileRoundRecord rounds[kSpecWhileMaxRnd];
};

struct alignas(64) PleServiceMappedIO {
    volatile uint32_t req_seq;
    volatile uint32_t root_req_seq;
    volatile int32_t  root_tok;
    volatile int32_t  root_hist_prev1;
    volatile int32_t  root_hist_prev2;
    volatile int32_t  req_T;
    volatile int32_t  req_is_tree;
    volatile int32_t  hist_prev1;
    volatile int32_t  hist_prev2;
    volatile int32_t  tok_ids[kMaxSpecCap];
    volatile int32_t  parent_idx[kPleTreeMaxT];
    alignas(64) volatile uint32_t ack_seq; // Isolated cache line: eliminates GPU poll <-> host write snooping!
    alignas(64) uint16_t raw_u16[kMaxSpecCap * 16 * 31];
};

struct PleHistDevice {
    int32_t  prev1;
    int32_t  prev2;
    uint32_t req_seq;
    uint32_t root_req_seq;
};

struct IdxCondHandleArray {
    int count = 0;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    cudaGraphConditionalHandle h[kMaxIdxIfHandles]{};
#endif
};

// ============================================================================
// POD Mirrors of Kernel Header Descriptors (ABI-checked via static_assert in .cu)
// ============================================================================

// Mirror of `optc::kernels::flash_next::HcWeightView`
struct HcWeightViewPod {
    const int8_t*        q8   = nullptr;
    const float*         sc   = nullptr;
    const __half*        f16  = nullptr;
    const __nv_bfloat16* bf16 = nullptr;

    inline bool is_int8() const noexcept { return q8 != nullptr && sc != nullptr; }
    inline bool is_f16()  const noexcept { return f16 != nullptr; }
    inline bool is_bf16() const noexcept { return bf16 != nullptr; }
    inline bool valid()   const noexcept { return is_int8() || is_f16() || is_bf16(); }
};

// Mirror of `optc::kernels::flash_next::QsaTreeLayerDesc`
struct QsaTreeLayerDescPod {
    uint8_t*             KV_pages_k4v4 = nullptr;
    float*               KV_pages_sc   = nullptr;
    __half*              K_tail        = nullptr;
    __half*              V_tail        = nullptr;
    int32_t*             tail_page_ids = nullptr;
    float*               k_raw_cache   = nullptr;
    int32_t*             k_blk_i8x4    = nullptr;
    float*               k_blk_sc      = nullptr;
    const float*         idx_k_norm_w  = nullptr;
    const __nv_bfloat16* K_tree_spec   = nullptr;
    const __nv_bfloat16* V_tree_spec   = nullptr;
    const float*         idx_raw_tree  = nullptr;
    uint8_t*             d_host_kv_uva = nullptr;
    float*               d_host_sc_uva = nullptr;
    const int32_t*       d_blk_to_slot = nullptr;
    const __half2*       defect_cb_k   = nullptr;
};

// Mirrors of `optc::kernels::qsa_k4v4::RollingTailView<__half>` / `RollingTailConstView<__half>`
struct RollingTailViewPod {
    __half*  K_tail        = nullptr;
    __half*  V_tail        = nullptr;
    int32_t* tail_page_ids = nullptr;
    int      tail_pages    = 0;
};

struct RollingTailConstViewPod {
    const __half*  K_tail        = nullptr;
    const __half*  V_tail        = nullptr;
    const int32_t* tail_page_ids = nullptr;
    int            tail_pages    = 0;
};

// Mirrors of `optc::kernels::exl3` descriptors
struct Exl3BatchedProjItemPod {
    const uint16_t* trellis = nullptr;
    const __half*   suh     = nullptr;
    const __half*   svh     = nullptr;
    const __half*   bias    = nullptr;
    __half*         Y       = nullptr;
    int             N       = 0;
    int             bits_x2 = 0;
};

struct Exl3MoeCsrDescPod {
    const int32_t* d_u_active  = nullptr;
    const int32_t* active_exp  = nullptr;
    const int32_t* tok_offsets = nullptr;
    const int32_t* tok_ids     = nullptr;
    const int32_t* out_row_ids = nullptr;
    int            max_active  = 0;
};

struct Exl3ExpertWeightsPod {
    const uint16_t*        trellis_base              = nullptr;
    size_t                 trellis_expert_stride_u16 = 0;
    const __half*          suh_base                  = nullptr;
    const __half*          svh_base                  = nullptr;
    const uint16_t* const* trellis_ptrs              = nullptr;
    const __half* const*   suh_ptrs                  = nullptr;
    const __half* const*   svh_ptrs                  = nullptr;
};

// Mirror of `optc::kernels::DFlash2TreePlanDevice` (exact layout & field names for TreePlanT templates!)
struct alignas(16) DFlash2TreePlanPod {
    int32_t  size;
    int32_t  num_forks;
    int32_t  token_ids[32];
    int32_t  parent_idx[32];
    int32_t  depth[32];
    int32_t  abs_pos[32];
    int32_t  kv_slot[32];
    uint32_t ancestor_mask[32];
    int32_t  conv_tap[32][3];
    int32_t  child_offsets[33];
    int32_t  children[32];
    int32_t  dfs_order[32];
    int8_t   dfs_load_slot[32];
    int8_t   dfs_save_slot[32];
};

struct DFlash2TreeDedcParamsPod {
    int32_t min_nodes    = 0;
    float   c0_ms        = 0.0f;
    float   slope_ms     = 0.0f;
    float   margin_scale = 1.02f;

    inline bool active_for(int B_verify) const noexcept {
        return (min_nodes > 0) && (min_nodes < B_verify) &&
               std::isfinite(c0_ms) && (c0_ms > 0.0f) &&
               std::isfinite(slope_ms) && (slope_ms > 0.0f) &&
               std::isfinite(margin_scale) && (margin_scale >= 0.0f);
    }
};

struct MoeRouterPrunePod {
    float   topp      = 1.0f;
    float   min_rel_w = 0.0f;
    int32_t min_k     = 0;
    int32_t min_t     = 2;
};

struct SparsePrefillMoePod {
    int32_t      mode         = 0;
    int32_t      k_low        = 4;
    float        tau          = 0.75f;
    float        beta_tau     = -1.20f;
    int32_t      bulk_beg     = 0;
    int32_t      bulk_end     = 0;
    float        inv_bulk_len = 0.0f;
    const float* beta_score   = nullptr;
    const float* beta_sum     = nullptr;
};

struct SparsePrefillStatsAccumPod {
    uint64_t invocations       = 0;
    uint64_t sum_active_slots  = 0;
    uint64_t sum_nominal_slots = 0;
    uint64_t sum_bulk_tokens   = 0;
    uint64_t sum_total_tokens  = 0;
};

struct Exl3StickyRouterAccumPod {
    uint64_t sample_count       = 0;
    uint64_t sum_tokens         = 0;
    uint64_t sum_unique_experts = 0;
    uint64_t sum_active_slots   = 0;
    uint64_t sum_nominal_slots  = 0;
    double   sum_jaccard        = 0.0;
    double   sum_hbm_ratio      = 0.0;
};

// Mirror of `optc::kernels::DFlash2Nvfp4KvSliceBatchDesc`
struct DFlash2Nvfp4KvSliceBatchPod {
    int             n_layers;
    const uint64_t* W_q4[kDFlash2MaxLayers];
    const uint8_t*  W_s1[kDFlash2MaxLayers];
    const float*    W_s2[kDFlash2MaxLayers];
};

// Mirror of `optc::kernels::DFlash2CtxKvRingBatchDesc`
struct DFlash2CtxKvRingBatchPod {
    int            n_layers;
    const float*   k_norm_w[kDFlash2MaxLayers];
    __nv_bfloat16* K_ring[kDFlash2MaxLayers];
    __nv_bfloat16* V_ring[kDFlash2MaxLayers];
    int32_t        rcap[kDFlash2MaxLayers];
    uint8_t        apply_rope[kDFlash2MaxLayers];
};

// Mirror of `optc::kernels::DFlash2IngestTreeDesc`
struct DFlash2IngestTreePod {
    int                          n_layers;
    int                          H;
    int                          Hkv;
    int                          n_taps;
    float                        rope_theta;
    float                        rms_norm_eps;
    bool                         fc_is_nvfp4;
    const uint64_t*              fc_q4;
    const uint8_t*               fc_s1;
    const float*                 fc_s2;
    const __nv_bfloat16*         fc_bf16;
    const float*                 hidden_norm_w;
    bool                         kv_is_nvfp4;
    DFlash2Nvfp4KvSliceBatchPod  kv_nvfp4;
    const __nv_bfloat16*         kv_bf16[kDFlash2MaxLayers];
    DFlash2CtxKvRingBatchPod     rings;
};

// ============================================================================
// Group A: EXL3 GEMM + DFlash-2 Drafter Launchers (`flash_next_gemm_kernels.cu`)
// ============================================================================
extern cudaError_t exl3_gemm_f16_f16(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream);

extern cudaError_t exl3_gemm_bf16_f16(
    const __nv_bfloat16* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream);

extern cudaError_t exl3_gemm_batched_f16_f16(
    const __half* X, const Exl3BatchedProjItemPod* items, int n_items,
    int M, int K, void* ws, size_t ws_bytes, cudaStream_t stream);

extern cudaError_t exl3_gemm_decode_f16_f32(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream);

extern cudaError_t exl3_gemm_decode_bf16_f32(
    const __nv_bfloat16* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream);

extern cudaError_t exl3_moe_csr_gate_up_swiglu_f16(
    const __half* X, const Exl3ExpertWeightsPod& ew_gate, const Exl3ExpertWeightsPod& ew_up,
    const Exl3MoeCsrDescPod& csr, __half* Y_act, int max_slots, int K, int I, int bits_x2,
    void* ws, size_t ws_bytes, cudaStream_t stream,
    const Exl3ExpertWeightsPod* ew_down_next, float* out_row_amax);

extern cudaError_t exl3_moe_csr_gemm_f16(
    const __half* X, const Exl3ExpertWeightsPod& ew, const Exl3MoeCsrDescPod& csr,
    __half* Y, int max_slots, int K, int N, int bits_x2,
    void* ws, size_t ws_bytes, cudaStream_t stream,
    bool x_is_pre_rotated, const float* in_row_amax);

extern int dflash2_tree_effective_steps(int S, int B_verify, int max_depth) noexcept;

extern void dflash2_fill_block_toks(
    const int32_t* d_anchor_tok, int32_t* out_toks, int B, int32_t mask_tok, cudaStream_t stream);

extern void dflash2_nvfp4_linear(
    const __nv_bfloat16* X, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y, int T, int N, int K, cudaStream_t stream);

extern void dflash2_nvfp4_dense_linear_bf16(
    const __nv_bfloat16* X, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y, int T, int N, int K, cudaStream_t stream);

extern void dflash2_bf16_linear_b16(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream);

extern void dflash2_bf16_dense_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream);

extern void dflash2_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream);

extern void dflash2_nvfp4_batched_kv_slice(
    const __nv_bfloat16* X, const DFlash2Nvfp4KvSliceBatchPod& desc,
    __nv_bfloat16* Y_all, int T, int N_kv, int K, cudaStream_t stream);

extern void dflash2_ctx_kv_prep_ring_batched(
    const __nv_bfloat16* KV_all, const DFlash2CtxKvRingBatchPod& desc, const int32_t* pos_ids,
    int T, int Hkv, float rope_theta, float eps, cudaStream_t stream);

extern void dflash2_ctx_kv_prep_ring(
    const __nv_bfloat16* KV_ctx, const float* k_norm_w, const int32_t* pos_ids,
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    int T, int Hkv, int window, float rope_theta, float eps,
    cudaStream_t stream, int ring_cap, bool apply_rope);

extern void dflash2_ingest_ctx_kv_tree(
    const DFlash2IngestTreePod& desc, const __nv_bfloat16* d_tap_buf,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_pos_ref,
    __nv_bfloat16* d_tap_compact, __nv_bfloat16* d_ctx_proj, __nv_bfloat16* d_ctx_kv_all,
    int T_cap, bool pos_is_post_commit, cudaStream_t stream);

extern void dflash2_grouped_conv_apply(
    const __nv_bfloat16* X, const __nv_bfloat16* base_k, const __nv_bfloat16* delta_k,
    __nv_bfloat16* Y, int B, int H, int group_size, int side, cudaStream_t stream, int K_conv);

extern void dflash2_qkv_prep_block(
    const __nv_bfloat16* QKV, const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_anchor_pos, __nv_bfloat16* Q_out, __nv_bfloat16* K_out, __nv_bfloat16* V_out,
    int B, int Hq, int Hkv, float rope_theta, float eps, cudaStream_t stream, bool apply_rope);

extern void dflash2_noncausal_swa_attn(
    const __nv_bfloat16* Q, const __nv_bfloat16* K_ring, const __nv_bfloat16* V_ring,
    const __nv_bfloat16* K_blk, const __nv_bfloat16* V_blk, __nv_bfloat16* Y_out,
    const int32_t* d_anchor_pos, int B, int Hq, int Hkv, int window,
    cudaStream_t stream, int ring_cap);

extern void dflash2_conv_res_norm_bf16(
    const __nv_bfloat16* X_sub, const __nv_bfloat16* base_k, const __nv_bfloat16* delta_k,
    __nv_bfloat16* H_res, const float* next_norm_w, __nv_bfloat16* norm_out,
    int B, int H, int group_size, int side, float eps,
    cudaStream_t stream, int norm_row_offset, int K_conv);

extern void dflash2_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* X, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_act, int B, int I, int H, cudaStream_t stream);

extern void dflash2_swiglu_packed_bf16(
    const __nv_bfloat16* GU, __nv_bfloat16* Y_act, int B, int I, cudaStream_t stream);

extern void dflash2_nvfp4_draft_head_selector_tree(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* blk_val_scratch, int32_t* blk_idx_scratch, float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanPod* out_plan,
    int S, int K_sel, int R, int V_draft, int H, int B_verify,
    int max_depth, int max_fanout, float tau_tree, float output_multiplier,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree, float* logits_fallback,
    DFlash2TreeDedcParamsPod dedc = {});

extern void dflash2_candidate_selector_tree(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanPod* out_plan,
    int S, int K_sel, int R, int V_draft, int B_verify,
    int max_depth, int max_fanout, float tau_tree,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree,
    DFlash2TreeDedcParamsPod dedc = {});

extern void dflash2_nvfp4_draft_head_logits(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* logits, int S, int V_draft, int H, float output_multiplier, cudaStream_t stream);

extern void dflash2_candidate_selector_dev(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    const float* d_temp, const uint64_t* d_seed, int32_t* out_toks,
    int S, int K_sel, int R, int V_draft,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global);

extern void dflash2_candidate_selector(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, int32_t* out_toks,
    int S, int K_sel, int R, int V_draft, float temperature, uint64_t seed,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global);

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
extern void tree_spec_while_epilogue(
    const int32_t* d_out_tok, const DFlash2TreePlanPod* plan,
    int32_t* d_win_path, int32_t* d_n_commit, int32_t* d_pre_anchor,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io_split_root,
    SpecWhileControlDevice* d_ctrl, SpecWhileMappedIO* d_io,
    cudaGraphConditionalHandle while_handle, bool is_while,
    cudaGraphConditionalHandle if_draft_handle, bool use_if_draft,
    cudaStream_t stream);
#endif

// ============================================================================
// Group B: Flash-Next Ops / QSA / GDN / Router / Sampler Launchers (`flash_next_ops_kernels.cu`)
// ============================================================================

// Workspace size helpers
extern size_t hc_workspace_bytes(int max_T, int H, int R) noexcept;
extern size_t ple_workspace_bytes(int max_T, int H) noexcept;
extern size_t gdn_tree_fork_stack_bytes(int B_max, int Hv, int D) noexcept;
extern size_t gdn_t1_workspace_bytes(int Hk, int Hv, int D) noexcept;
extern size_t qsa_tree_decode_workspace_bytes(int max_T, int Hq, int S_splits, int D) noexcept;
extern size_t gdn_tc_prefill_workspace_bytes(int T, int Hv) noexcept;
extern size_t gdn_ck64_v2_workspace_bytes(int max_T, int Hv) noexcept;
extern size_t nemochonk_router_workspace_bytes(int T, int E) noexcept;

// Embedding & HC
extern cudaError_t embed_exl3_k4_bf16(
    const int32_t* tok_ids, const uint16_t* trellis, const __half* signs,
    __nv_bfloat16* out, int T, int V, int H, bool expand_hc4, cudaStream_t stream);

extern cudaError_t hc_read_fast(
    const __nv_bfloat16* X_hc4, const float* gamma,
    HcWeightViewPod w_down, HcWeightViewPod w_up, HcWeightViewPod w_inj,
    __half* h_out, float* post_out, void* ws, int T, float eps, cudaStream_t stream);

extern cudaError_t hc_read_fast_active(
    const __nv_bfloat16* X_hc4, const float* gamma,
    HcWeightViewPod w_down, HcWeightViewPod w_up, HcWeightViewPod w_inj,
    __half* h_out, float* post_out, void* ws, int T, float eps, cudaStream_t stream,
    const int32_t* d_active_T);

extern void hc_read_generic(
    const __nv_bfloat16* X_hc4, const float* gamma,
    HcWeightViewPod w_down, HcWeightViewPod w_up, HcWeightViewPod w_inj,
    __half* h_out, float* post_out, void* ws, int T, int H, int R, float eps, cudaStream_t stream);

extern cudaError_t hc_write_fast(
    __nv_bfloat16* X_hc4, const __half* y_out, const float* post_w, int T,
    const __half* y_add, __nv_bfloat16* tap_out, int tap_slot, int tap_n_taps, cudaStream_t stream,
    const __half* y_add_gate_x = nullptr, const __half* y_add_gate_w = nullptr);

extern cudaError_t hc_write_fast_active(
    __nv_bfloat16* X_hc4, const __half* y_out, const float* post_w, int T,
    const __half* y_add, __nv_bfloat16* tap_out, int tap_slot, int tap_n_taps, cudaStream_t stream,
    const __half* y_add_gate_x, const __half* y_add_gate_w, const int32_t* d_active_T);

extern void hc_write_generic(
    __nv_bfloat16* X_hc4, const __half* y_out, const __half* y_add, const float* post_w,
    __nv_bfloat16* tap_out, int tap_slot, int tap_n_taps, int T, int H, cudaStream_t stream);

extern cudaError_t hc_write_and_read_fast(
    __nv_bfloat16* X_hc4, const __half* y_out, const float* post_w,
    const float* next_gamma, HcWeightViewPod next_w_down, HcWeightViewPod next_w_up, HcWeightViewPod next_w_inj,
    __half* next_h_out, float* next_post_out, void* ws, int T,
    const __half* y_add, __nv_bfloat16* tap_out, int tap_slot, int tap_n_taps,
    float eps, cudaStream_t stream,
    const __half* y_add_gate_x = nullptr, const __half* y_add_gate_w = nullptr);

extern cudaError_t hc_write_and_read_fast_active(
    __nv_bfloat16* X_hc4, const __half* y_out, const float* post_w,
    const float* next_gamma, HcWeightViewPod next_w_down, HcWeightViewPod next_w_up, HcWeightViewPod next_w_inj,
    __half* next_h_out, float* next_post_out, void* ws, int T,
    const __half* y_add, __nv_bfloat16* tap_out, int tap_slot, int tap_n_taps,
    float eps, cudaStream_t stream,
    const __half* y_add_gate_x, const __half* y_add_gate_w, const int32_t* d_active_T);

extern cudaError_t hc_final_collapse_fast(
    const __nv_bfloat16* x_src, const float* gamma, HcWeightViewPod w_down, HcWeightViewPod w_up,
    __half* lm_in_out, void* ws, int T_lm, float eps, cudaStream_t stream);

extern cudaError_t hc_final_collapse_fast_active(
    const __nv_bfloat16* x_src, const float* gamma, HcWeightViewPod w_down, HcWeightViewPod w_up,
    __half* lm_in_out, void* ws, int T_lm, float eps, cudaStream_t stream,
    const int32_t* d_active_T);

extern void hc_final_collapse_generic(
    const __nv_bfloat16* x_src, const float* gamma, HcWeightViewPod w_down, HcWeightViewPod w_up,
    __half* lm_in_out, void* ws, int T_lm, int H, int R, float eps, cudaStream_t stream);

// PLE
extern cudaError_t ple_ng3_decode_conv_fast(
    const uint16_t* raw_u16, const __half* head_bias, const __half* key_proj, const __half* value_proj,
    const float* norm_key, const float* norm_query, const float* norm_conv, const __half* conv_w,
    __half* conv_state, __nv_bfloat16* X_hc4, void* ws, int T, float eps,
    bool write_state, __half* conv_snap, const int32_t* parent_idx, cudaStream_t stream,
    __half* normed_out_override = nullptr);

extern cudaError_t ple_ng3_generic(
    const uint16_t* raw_u16, const __half* head_bias, const __half* key_proj, const __half* value_proj,
    const float* norm_key, const float* norm_query, const float* norm_conv, const __half* conv_w,
    __half* conv_state, __nv_bfloat16* X_hc4, void* ws, int T, int H, float eps,
    bool write_state, __half* conv_snap, const int32_t* parent_idx, cudaStream_t stream,
    __half* normed_out_override = nullptr);

extern cudaError_t ple_ng3_pre_conv(
    const uint16_t* raw_u16, const __half* head_bias, const __half* key_proj, const __half* value_proj,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const __nv_bfloat16* X_hc4, void* ws, float** out_gated_ptr, __half** out_normed_ptr,
    int T, int H, float eps, cudaStream_t stream);

extern void ple_conv_commit(
    __half* conv_state, const __half* conv_state_snap, const __half* normed_spec,
    const int32_t* win_path, const int32_t* d_n_commit, int host_n_commit, int C, cudaStream_t stream);

extern void ple_req_publish(
    const int32_t* d_toks, const int32_t* d_parent_idx,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io, int T, cudaStream_t stream);

extern void ple_req_publish_active(
    const int32_t* d_toks, const int32_t* d_parent_idx,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io, int T,
    const int32_t* d_active_T, cudaStream_t stream);

extern void ple_wait_copy(
    const PleHistDevice* d_ple_hist, const PleServiceMappedIO* d_ple_io,
    uint16_t* d_ple_raw_u16, int T, const uint32_t* d_direct_seq, cudaStream_t stream,
    bool fast_mode = false);

extern void ple_wait_copy_active(
    const PleHistDevice* d_ple_hist, const PleServiceMappedIO* d_ple_io,
    uint16_t* d_ple_raw_u16, int T, const uint32_t* d_direct_seq,
    const int32_t* d_active_T, cudaStream_t stream, bool fast_mode = false);

// Router Top-K CSR
extern cudaError_t router_topk_csr(
    const __half* X, const __half* W_gate, void* d_router_ws,
    int32_t* d_raw_exp, float* d_raw_w, int32_t* d_U_active, int32_t* d_active_exp,
    int32_t* d_tok_offsets, int32_t* d_tok_ids, float* d_tok_weights, int32_t* d_slot_map,
    int T, int H, int E, int top_k, cudaStream_t stream,
    const int32_t* d_active_T = nullptr, MoeRouterPrunePod prune = {},
    SparsePrefillMoePod sparse_pp = {});

extern void sparse_pp_reduce_gdn_beta(
    const float* beta, float* beta_score, float* beta_sum,
    int tc, int Hv, int t_off, int bulk_beg, int bulk_end,
    bool reset_sum, cudaStream_t stream);

extern void sparse_pp_stats_accum(
    const int32_t* d_U_active, const int32_t* tok_offsets,
    int32_t T, int32_t K, int32_t bulk_tokens,
    SparsePrefillStatsAccumPod* accum, cudaStream_t stream);

extern cudaError_t router_topk_csr_t1_fast_from_logits(
    const float* logits, int32_t* d_raw_exp, float* d_raw_w, int32_t* d_U_active,
    int32_t* d_active_exp, int32_t* d_tok_offsets, int32_t* d_tok_ids,
    float* d_tok_weights, int32_t* d_slot_map,
    int E, int top_k, float routed_scale, cudaStream_t stream,
    MoeRouterPrunePod prune = {});

extern cudaError_t router_topk_csr_decode_fast_from_logits(
    const float* logits, int32_t* d_raw_exp, float* d_raw_w, int32_t* d_U_active,
    int32_t* d_active_exp, int32_t* d_tok_offsets, int32_t* d_tok_ids,
    float* d_tok_weights, int32_t* d_slot_map,
    int T, int E, int top_k, float routed_scale, cudaStream_t stream,
    const int32_t* d_active_T = nullptr, MoeRouterPrunePod prune = {});

extern void exl3_sticky_router_accum(
    const int32_t* topk_ids, int32_t T, int32_t top_k, int32_t n_experts,
    const int32_t* d_active_T, Exl3StickyRouterAccumPod* accum, cudaStream_t stream);

// GDN
extern cudaError_t gdn_ab_proj(
    const __half* h_in, const __half* w_a, __half* a_raw, int hv_a,
    const __half* w_b, __half* b_raw, int hv_b, int T, int H, cudaStream_t stream);

extern cudaError_t gdn_ab_proj_active(
    const __half* h_in, const __half* w_a, __half* a_raw, int hv_a,
    const __half* w_b, __half* b_raw, int hv_b, int T, int H, cudaStream_t stream,
    const int32_t* d_active_T);

extern cudaError_t gdn_conv1d_silu_tree_plan(
    const __half* qkv_raw, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_live,
    __nv_bfloat16* raw_save, const DFlash2TreePlanPod* plan,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
    int T, int Hk, int Hv, float q_scale, cudaStream_t stream);

extern cudaError_t gdn_step_tree_dfs_plan(
    float* S_live, float* S_fork_stack,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const DFlash2TreePlanPod* plan, const __half* z_in, const float* norm_w,
    __half* Y_out, int T, int Hk, int Hv, float eps,
    const __half* a_raw, const __half* b_raw, const float* A_log, const float* dt_bias,
    float* dec_dst, float* beta_dst, cudaStream_t stream);

extern cudaError_t gdn_decode_fused_t1(
    const __half* qkv_raw, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_live,
    const __half* a_raw, const __half* b_raw, const float* A_log, const float* dt_bias,
    const __half* z_in, const float* norm_w, float* S_live, __half* Y_out,
    void* t1_ws, bool write_state, int Hk, int Hv, float q_scale, float eps, cudaStream_t stream);

extern cudaError_t gdn_conv1d_silu_qkv_l2norm(
    const __half* qkv_raw, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_live,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
    int T, bool write_state, int Hk, int Hv, float q_scale,
    __nv_bfloat16* raw_save, cudaStream_t stream);

extern void gdn_conv1d_silu_split_l2norm_generic(
    const __half* qkv_raw, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_live,
    __nv_bfloat16* qkv_silu, __nv_bfloat16* raw_save,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
    bool write_state, int T, int C_qkv, int Hk, int Hv, float q_scale, cudaStream_t stream);

extern void gdn_ab_gate(
    const __half* a_raw, const __half* b_raw, const float* A_log, const float* dt_bias,
    float* decay, float* beta, int T, int Hv, cudaStream_t stream);

extern void gdn_step_splitdv(
    float* S, const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta, float* Y_raw,
    int T, int Hk, int Hv, bool write_state, cudaStream_t stream);

extern void gdn_tc_prefill_ck16(
    float* S, void* ws, const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta, float* Y_raw,
    int T, int Hk, int Hv, cudaStream_t stream);

extern void gdn_tc_prefill_ck16_ro(
    const float* S_live, void* ws, const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta, float* Y_raw,
    int T, int Hk, int Hv, cudaStream_t stream);

extern void gdn_prefill_ck64_v2_sigmoid(
    float* S, void* ws_raw,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta,
    const __half* Z_in, const float* norm_w,
    __nv_bfloat16* Y_raw_bf16, __half* Y_out,
    int T, int Hk, int Hv, float eps, cudaStream_t stream);

extern void gdn_norm_sigmoid_gate(
    const float* Y_raw, const __half* Z_in, const float* norm_w, __half* Y_out,
    int T, int Hv, float eps, cudaStream_t stream);

extern cudaError_t gdn_commit_tree_all_layers(
    float* S_all, __nv_bfloat16* conv_all,
    const __nv_bfloat16* K_spec, const __nv_bfloat16* V_spec,
    const float* dec_spec, const float* beta_spec, const __nv_bfloat16* raw_spec,
    const int32_t* win_path, const int32_t* d_n_commit, int host_n_commit,
    int max_spec_cap, int n_gdn_layers, int Hk, int Hv, cudaStream_t stream, int max_ctas);

// QSA + Indexer
extern void qsa_k4v4_tail_reset(RollingTailViewPod tv, cudaStream_t stream);

extern void qsa_k4v4_tail_rollback(
    RollingTailViewPod tv, int host_valid_len, cudaStream_t stream, const int32_t* d_valid_len);

extern cudaError_t qsa_qk_norm_rope(
    const __half* qg_raw, const __half* k_raw, const float* q_norm, const float* k_norm,
    const int32_t* pos_ids, __nv_bfloat16* Q_out, __nv_bfloat16* gate_out, __nv_bfloat16* K_out,
    int T, int Hq, int Hkv, float rope_theta, float eps, cudaStream_t stream,
    const __half* v_raw = nullptr, __nv_bfloat16* V_out = nullptr);

extern void f16_to_bf16(const __half* src, __nv_bfloat16* dst, int N, cudaStream_t stream);

extern cudaError_t indexer_q_norm_rope_quant(
    const __half* qk_raw, const float* q_norm, const int32_t* pos_ids,
    int32_t* q_i8x4, float* q_sc, float* k_raw_ring,
    int T, float rope_theta, float eps, int raw_ring_mask, bool fold_scale, cudaStream_t stream);

extern void extract_tree_idx_raw_k(
    const __half* qk_raw, float* raw_out, int T, cudaStream_t stream);

extern void idx_pool_dev_pos(
    const float* k_raw_cache, const float* k_norm_w, int32_t* k_blk_i8x4, float* k_blk_sc,
    const int32_t* pos_ids, int T, int max_blocks, float rope_theta, float eps,
    int raw_ring_mask, cudaStream_t stream);

extern void idx_score_dev_pos(
    const int32_t* q_i8x4, const float* q_sc, const int32_t* k_blk_i8x4, const float* k_blk_sc,
    const int32_t* pos_ids, float* scores_out, int T, int score_stride, int idx_gx,
    const int32_t* d_prefix_len, cudaStream_t stream);

extern cudaError_t indexer_score_blocks(
    const int32_t* q_i8x4, const float* q_sc, const int32_t* k_blk_i8x4, const float* k_blk_sc,
    const int32_t* pos_ids, float* scores_out, int T, int nb,
    bool scale_already_folded, cudaStream_t stream);

extern cudaError_t indexer_topk_or_identity(
    const float* scores, const int32_t* pos_ids, int32_t* sparse_blks,
    int T, int score_stride, int topk_blk, const int32_t* d_prefix_len, cudaStream_t stream);

extern cudaError_t qsa_tree_decode_plan(
    const __nv_bfloat16* Q, const __nv_bfloat16* K_tree, const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    const __half* K_tail, const __half* V_tail, const int32_t* tail_page_ids, int tail_pages,
    const int32_t* page_table, const int32_t* d_anchor_pos, const DFlash2TreePlanPod* plan,
    const int32_t* sblk_ptr, int sblk_stride, const __nv_bfloat16* gate,
    void* ws, __nv_bfloat16* Y, int T, int Hq, int Hkv, int splits, cudaStream_t stream,
    const int32_t* blk_phys_slots = nullptr,
    const __half2* defect_cb_k = nullptr, float rope_theta = 10000000.0f);

extern void qsa_k4v4_tail_write_kv(
    const __nv_bfloat16* K, const __nv_bfloat16* V, RollingTailViewPod tail_rw,
    uint8_t* KV_pages_k4v4, float* KV_pages_sc, const int32_t* page_table,
    const int32_t* pos_ids, int T, int Hkv, cudaStream_t stream,
    const __half2* defect_cb_k = nullptr, float rope_theta = 10000000.0f);

extern void qsa_k4v4_tail_write_kv_uva(
    const __nv_bfloat16* K, const __nv_bfloat16* V, RollingTailViewPod tail_rw,
    uint8_t* d_host_kv_uva, float* d_host_sc_uva,
    const int32_t* pos_ids, int T, int Hkv, cudaStream_t stream,
    const int32_t* d_blk_to_slot = nullptr, uint8_t* d_hot_kv = nullptr, float* d_hot_sc = nullptr);

extern void qsa_k4v4_tail_sparse_prefill_tc(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    __nv_bfloat16* Y, int T, int Hq, int Hkv, cudaStream_t stream,
    const int32_t* blk_phys_slots = nullptr,
    const __half2* defect_cb_k = nullptr, float rope_theta = 10000000.0f);

extern void qsa_k4v4_tail_prefill_tc(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const __nv_bfloat16* gate, __nv_bfloat16* Y, int T, int Hq, int Hkv, cudaStream_t stream,
    const int32_t* blk_phys_slots = nullptr,
    const __half2* defect_cb_k = nullptr, float rope_theta = 10000000.0f);

extern void qsa_k4v4_tail_prefill(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const __nv_bfloat16* gate, __nv_bfloat16* Y, int T, int Hq, int Hkv, cudaStream_t stream,
    const __half2* defect_cb_k = nullptr, float rope_theta = 10000000.0f);

extern void qsa_k4v4_tail_decode(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o, __nv_bfloat16* Y,
    int T, int Hq, int Hkv, int splits, cudaStream_t stream,
    const int32_t* blk_phys_slots = nullptr,
    const __half2* defect_cb_k = nullptr, float rope_theta = 10000000.0f);

extern void qsa_k4v4_tail_sparse_prefill_generic(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k4v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, const __nv_bfloat16* gate, __nv_bfloat16* Y,
    int T, int Hq, int Hkv, float scale, cudaStream_t stream,
    const int32_t* blk_phys_slots = nullptr,
    const __half2* defect_cb_k = nullptr, float rope_theta = 10000000.0f);

extern cudaError_t qsa_compact_tree_all_layers(
    const QsaTreeLayerDescPod* d_descs, const int32_t* page_table,
    const int32_t* win_path, const int32_t* d_n_commit, const int32_t* d_pre_anchor,
    int n_qsa_layers, int Hkv, int tail_pages, int max_idx_blocks, int raw_ring_mask,
    float rope_theta, float eps, int host_n_commit, int host_pre_anchor, cudaStream_t stream);

// E8-2 (`nvfp4` Block-16) & E8-3 (`k6v4` Asymmetric 6b K / 4b V) Flash-Next QSA KV Launchers
extern void qsa_nvfp4_tail_write_kv(
    const __nv_bfloat16* K, const __nv_bfloat16* V, RollingTailViewPod tail_rw,
    uint8_t* KV_pages_nvfp4, float* KV_pages_sc, const int32_t* page_table,
    const int32_t* pos_ids, int T, int Hkv, cudaStream_t stream);

extern cudaError_t qsa_nvfp4_tail_decode(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_nvfp4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o, __nv_bfloat16* Y,
    int T, int Hq, int Hkv, int splits, cudaStream_t stream);

extern cudaError_t qsa_nvfp4_tail_sparse_prefill(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_nvfp4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    __nv_bfloat16* Y, int T, int Hq, int Hkv, cudaStream_t stream);

extern cudaError_t qsa_nvfp4_tree_decode_plan(
    const __nv_bfloat16* Q, const __nv_bfloat16* K_tree, const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_nvfp4, const float* KV_pages_sc,
    const __half* K_tail, const __half* V_tail, const int32_t* tail_page_ids, int tail_pages,
    const int32_t* page_table, const int32_t* d_anchor_pos, const DFlash2TreePlanPod* plan,
    const int32_t* sblk_ptr, int sblk_stride, const __nv_bfloat16* gate,
    void* ws, __nv_bfloat16* Y, int T, int Hq, int Hkv, int splits, cudaStream_t stream);

extern cudaError_t qsa_nvfp4_compact_tree_all_layers(
    const QsaTreeLayerDescPod* d_descs, const int32_t* page_table,
    const int32_t* win_path, const int32_t* d_n_commit, const int32_t* d_pre_anchor,
    int n_qsa_layers, int Hkv, int tail_pages, int max_idx_blocks, int raw_ring_mask,
    float rope_theta, float eps, int host_n_commit, int host_pre_anchor, cudaStream_t stream);

extern void qsa_k6v4_tail_write_kv(
    const __nv_bfloat16* K, const __nv_bfloat16* V, RollingTailViewPod tail_rw,
    uint8_t* KV_pages_k6v4, float* KV_pages_sc, const int32_t* page_table,
    const int32_t* pos_ids, int T, int Hkv, cudaStream_t stream);

extern cudaError_t qsa_k6v4_tail_decode(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k6v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o, __nv_bfloat16* Y,
    int T, int Hq, int Hkv, int splits, cudaStream_t stream);

extern cudaError_t qsa_k6v4_tail_sparse_prefill(
    const __nv_bfloat16* Q, const uint32_t* KV_pages_k6v4, const float* KV_pages_sc,
    RollingTailConstViewPod tail_ro, const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_blks, int sblk_stride, const __nv_bfloat16* gate,
    __nv_bfloat16* Y, int T, int Hq, int Hkv, cudaStream_t stream);

extern cudaError_t qsa_k6v4_tree_decode_plan(
    const __nv_bfloat16* Q, const __nv_bfloat16* K_tree, const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_k6v4, const float* KV_pages_sc,
    const __half* K_tail, const __half* V_tail, const int32_t* tail_page_ids, int tail_pages,
    const int32_t* page_table, const int32_t* d_anchor_pos, const DFlash2TreePlanPod* plan,
    const int32_t* sblk_ptr, int sblk_stride, const __nv_bfloat16* gate,
    void* ws, __nv_bfloat16* Y, int T, int Hq, int Hkv, int splits, cudaStream_t stream);

extern cudaError_t qsa_k6v4_compact_tree_all_layers(
    const QsaTreeLayerDescPod* d_descs, const int32_t* page_table,
    const int32_t* win_path, const int32_t* d_n_commit, const int32_t* d_pre_anchor,
    int n_qsa_layers, int Hkv, int tail_pages, int max_idx_blocks, int raw_ring_mask,
    float rope_theta, float eps, int host_n_commit, int host_pre_anchor, cudaStream_t stream);

extern void qsa_k_raw_tail_xfer(
    float* k_raw_ring, float* packed_rem, int start_pos, int rem_cnt,
    int raw_ring_mask, bool to_ring, cudaStream_t stream);

// MoE & Shared Expert helpers
extern void swiglu_half(
    const __half* gate, const __half* up, __half* out, int N_elems, cudaStream_t stream);

extern void shared_expert_gate_scale(
    const __half* X_in, const __half* W_gate, __half* Y_sh, int T, int H, cudaStream_t stream);

extern void moe_csr_reduce(
    const __half* Y_down, const int32_t* tok_slot_map, const float* raw_w,
    __half* Y_moe, int T, int H, int K, cudaStream_t stream);

extern void moe_csr_reduce_active(
    const __half* Y_down, const int32_t* tok_slot_map, const float* raw_w,
    __half* Y_moe, int T, int H, int K, const int32_t* d_active_T, cudaStream_t stream);

// Sampler & WHILE / SPEC_WHILE
extern void sample_logits(
    const float* logits, const int32_t* token_counts, const SampleParamsDevice* d_sp,
    const int32_t* d_use_pen, const int32_t* d_pos_ids,
    float* d_blk_val, int32_t* d_blk_idx, int32_t* d_out_tok,
    volatile int32_t* d_mapped_out_tok, int T, int V, bool greedy, cudaStream_t stream);

extern void gpu_top_logprobs(
    const float* d_logits,
    const int32_t* d_row_indices,
    const int32_t* d_chosen_ids,
    const int32_t* d_top_ks,
    optc::GpuTokenLogprobPod* d_out,
    int n_rows,
    int vocab_size,
    size_t row_stride,
    int uniform_top_k,
    cudaStream_t stream);

extern void apply_token_bitmask(
    float* d_logits,
    const uint32_t* d_bitmask,
    int vocab_size,
    cudaStream_t stream);

extern void apply_token_bitmask_batch(
    float* d_logits,
    const uint32_t* d_bitmasks,
    int n_rows,
    int vocab_size,
    size_t logit_row_stride,
    size_t mask_row_stride_words,
    const uint8_t* d_row_active,
    cudaStream_t stream);

extern void record_tokens(
    const int32_t* toks, int32_t* counts, int T, int V, cudaStream_t stream);

extern void set_verify_pos(
    const int32_t* d_anchor_pos, int32_t* d_pos_ids, int B, cudaStream_t stream);

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
extern void set_idx_cond_handles(
    const int32_t* d_pos_ids, int T, int idx_budget, IdxCondHandleArray handles, cudaStream_t stream,
    int stride_s = 1, const int32_t* d_step_idx = nullptr);

extern void while_init(
    WhileControlDevice* d_ctrl, SampleParamsDevice* d_sp,
    int32_t* d_tok_in, int32_t* d_pos_ids, int32_t* d_token_counts, PleHistDevice* d_ple_hist,
    SampleParamsDevice sp_val, WhileControlDevice ctrl_val,
    int32_t init_tok, int32_t init_pos, int32_t hist_prev1, int32_t hist_prev2,
    uint32_t init_req_seq, cudaStream_t stream,
    PleServiceMappedIO* d_ple_io_early = nullptr);

extern void while_epilogue(
    const int32_t* d_out_tok, int32_t* d_tok_in, int32_t* d_pos_ids,
    int32_t* d_token_counts, PleHistDevice* d_ple_hist, WhileControlDevice* d_ctrl,
    volatile int32_t* mapped_ring, const volatile int32_t* host_cancel,
    cudaGraphConditionalHandle while_handle, cudaStream_t stream,
    PleServiceMappedIO* d_ple_io_early = nullptr);

extern void spec_while_init(
    SpecWhileControlDevice* d_ctrl, SampleParamsDevice* d_sp,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, int32_t* d_use_pen,
    float* d_draft_temp, uint64_t* d_draft_seed, float* d_tree_tau,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io_split_root,
    SampleParamsDevice sp_val, SpecWhileControlDevice ctrl_val,
    float draft_temp, uint64_t draft_seed, float tree_tau,
    int32_t hist_prev1, int32_t hist_prev2, uint32_t init_req_seq, uint32_t init_root_req_seq,
    cudaStream_t stream);

extern void linear_spec_while_epilogue(
    const int32_t* d_draft_tok, const int32_t* d_out_tok,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io_split_root,
    SpecWhileControlDevice* d_ctrl, SpecWhileMappedIO* d_io,
    cudaGraphConditionalHandle while_handle, bool is_while, cudaStream_t stream);
#endif

// ============================================================================
// Group C: __CUDACC__-Guarded Loader & PLE Store Bridge (`flash_next_ops_kernels.cu`)
// ============================================================================
struct BulkUploadJobPod {
    uint64_t    data_offset = 0;
    uint64_t    nbytes      = 0;
    void*       dst         = nullptr;
    uint64_t    fnv1a_64    = 0;
    const char* name        = nullptr;
};

struct FastBootSegPod {
    const char* path       = nullptr;
    uint64_t    file_start = 0;
    uint64_t    file_end   = 0;
};

struct PleNgramHistoryPod {
    int32_t prev1 = 0;
    int32_t prev2 = 0;
};

struct PleCacheStatsPod {
    double   hit_rate              = 0.0;
    size_t   cache_allocated_bytes = 0;
    bool     hot_tier_active       = false;
    size_t   hot_tier_rows         = 0;
    size_t   hot_tier_bytes        = 0;
    double   hot_tier_load_ms      = 0.0;
    double   hot_tier_hit_rate     = 0.0;
    uint64_t nvme_read_ops         = 0;
    uint64_t nvme_bytes_read       = 0;
    uint64_t lookups               = 0;
};

extern void bulk_upload_optc_tensors(
    const void* optc_reader_ptr,
    const BulkUploadJobPod* jobs,
    size_t n_jobs,
    bool verify_checksum,
    cudaStream_t stream);

struct FastBootHandle;
extern FastBootHandle* fast_boot_create();
extern void fast_boot_destroy(FastBootHandle* h) noexcept;
extern void fast_boot_start_preread(FastBootHandle* h, const FastBootSegPod* segs, size_t n_segs);
extern void fast_boot_start_streaming_async(FastBootHandle* h, uint8_t* const* d_dsts, size_t n_dsts);
extern void fast_boot_wait_streaming(FastBootHandle* h);
extern fast_boot::FastBootStats fast_boot_wait_streaming_stats(FastBootHandle* h, bool defer_cleanup_async = false);

struct PleStoreHandle;
extern PleStoreHandle* ple_store_create();
extern void ple_store_destroy(PleStoreHandle* h) noexcept;
extern bool ple_store_open_ng3(
    PleStoreHandle* h, const char* ple_path, size_t max_cache_bytes,
    size_t staging_max_rows, bool start_async_prefetcher,
    const char* ple_hot_path = nullptr, bool ple_hot_explicit = false);
extern bool ple_store_has_hot_tier(const PleStoreHandle* h) noexcept;
extern void ple_store_stop(PleStoreHandle* h) noexcept;
extern bool ple_store_is_ram_resident(const PleStoreHandle* h) noexcept;
extern int32_t ple_store_eos(const PleStoreHandle* h) noexcept;
extern PleCacheStatsPod ple_store_stats(const PleStoreHandle* h) noexcept;
extern size_t ple_store_cache_capacity_rows(const PleStoreHandle* h) noexcept;
extern void ple_store_start_bg_warm(
    PleStoreHandle* h, const int32_t* hot_toks, size_t n_toks,
    const int32_t* hot_prev, size_t n_prev, uint64_t max_rows, bool pin_hot = true);
extern uint64_t ple_store_submit_ng3_root(
    PleStoreHandle* h, int32_t root_tok, PleNgramHistoryPod hist, uint16_t* dst_u16);
extern void ple_store_fetch_ng3_inline(
    PleStoreHandle* h, const int32_t* toks, int T, PleNgramHistoryPod hist,
    uint16_t* dst_u16, uint32_t seq, volatile uint32_t* ack_ptr);
extern void ple_store_fetch_ng3_tree_tokens_inline(
    PleStoreHandle* h, const int32_t* toks, const int32_t* parent_idx, int T,
    PleNgramHistoryPod hist, uint16_t* dst_u16, uint32_t seq, int start_idx, volatile uint32_t* ack_ptr);
extern void ple_store_submit_ng3_tree_tokens(
    PleStoreHandle* h, const int32_t* toks, const int32_t* parent_idx, int T,
    PleNgramHistoryPod hist, uint16_t* dst_u16, uint32_t seq, int start_idx, volatile uint32_t* ack_ptr);
extern void ple_store_submit_ng3_tokens(
    PleStoreHandle* h, const int32_t* toks, int T, PleNgramHistoryPod hist,
    uint16_t* dst_u16, uint32_t seq, volatile uint32_t* ack_ptr);
extern void ple_store_fetch_sync_batch(
    PleStoreHandle* h, const int32_t* toks, const int32_t* parent_idx, int T,
    bool is_tree, PleNgramHistoryPod hist, uint16_t* dst_u16);
extern void ple_store_prefetch_host_async_h2d(
    PleStoreHandle* h, const int32_t* toks, int T, PleNgramHistoryPod hist,
    uint16_t* d_dst_u16, cudaStream_t stream);
extern void ple_store_compute_euclid_row_ids(
    const PleStoreHandle* h, const int32_t* tok_ids, int n_toks,
    PleNgramHistoryPod hist, uint64_t* out_row_ids_16x);
extern void ple_store_fetch_row_ids_async_h2d(
    PleStoreHandle* h, const uint64_t* row_ids, int n_rows,
    uint16_t* d_dst_u16, cudaStream_t stream);

// ============================================================================
// Group D: Track D3b (`A7-v2`) & D3a-3 (Tier-3 NVMe Spill) DeepSelect v2 Bridge (`flash_next_ops_kernels.cu`)
// ============================================================================
struct ColdKvTier3ConfigPod {
    bool        enabled           = false;
    const char* spill_dir         = nullptr;
    size_t      ram_budget_bytes  = 0;
    size_t      nvme_budget_bytes = 0;
    size_t      staging_mb        = 16;
};

struct ColdKvV2Handle;
extern ColdKvV2Handle* cold_kv_v2_create();
extern void cold_kv_v2_destroy(ColdKvV2Handle* h) noexcept;
extern void cold_kv_v2_init_k4v4(
    ColdKvV2Handle* h,
    int n_sparse_layers,
    int Hkv,
    int total_logical_blocks,
    int hot_blocks_per_layer,
    int max_bs,
    int max_topk,
    int io_depth,
    int stride_s,
    const ColdKvTier3ConfigPod* tier3 = nullptr);
extern bool cold_kv_v2_tier3_enabled(const ColdKvV2Handle* h) noexcept;
extern bool cold_kv_v2_stage_tier3_blocks(
    ColdKvV2Handle* h, int qi, const int32_t* host_needed_blks, int count, cudaStream_t stream = nullptr);
extern int32_t* cold_kv_v2_d_blk_to_ram_slot(const ColdKvV2Handle* h, int qi) noexcept;
extern void cold_kv_v2_reset(ColdKvV2Handle* h);
extern void cold_kv_v2_reset_layer(ColdKvV2Handle* h, int qi, cudaStream_t stream);
extern void cold_kv_v2_flush_linear_k4v4_to_uva(
    const uint8_t* d_linear_kv,
    const float* d_linear_sc,
    uint8_t* d_host_kv_uva,
    float* d_host_sc_uva,
    int blk_beg,
    int blk_end,
    int Hkv,
    cudaStream_t stream);
extern cudaStream_t cold_kv_v2_io_stream(const ColdKvV2Handle* h) noexcept;
extern int cold_kv_v2_hot_cap(const ColdKvV2Handle* h) noexcept;
extern int cold_kv_v2_max_blocks(const ColdKvV2Handle* h) noexcept;
extern uint8_t* cold_kv_v2_host_kv_ptr(const ColdKvV2Handle* h, int qi) noexcept;
extern float*   cold_kv_v2_host_sc_ptr(const ColdKvV2Handle* h, int qi) noexcept;
extern uint8_t* cold_kv_v2_d_host_kv_uva(const ColdKvV2Handle* h, int qi) noexcept;
extern float*   cold_kv_v2_d_host_sc_uva(const ColdKvV2Handle* h, int qi) noexcept;
extern int32_t* cold_kv_v2_d_blk_to_slot(const ColdKvV2Handle* h, int qi) noexcept;
extern int32_t* cold_kv_v2_d_sparse_hot_slots(const ColdKvV2Handle* h) noexcept;
extern int32_t* cold_kv_v2_d_prev_hot_slots(const ColdKvV2Handle* h, int qi) noexcept;
extern float*   cold_kv_v2_d_price(const ColdKvV2Handle* h) noexcept;
extern int32_t* cold_kv_v2_d_xfer_counts(const ColdKvV2Handle* h) noexcept;

// L-3 early Q (lerp_prev=true, k_raw_ring=nullptr) & Layer-L true Q (save_prev=true, k_raw_ring!=nullptr)
extern void indexer_q_norm_rope_lerp_quant(
    const __half* qk_raw, const float* q_norm, const int32_t* pos_ids,
    int32_t* q_i8x4, float* q_sc, float* k_raw_ring,
    __half* d_q_prev, int32_t* d_q_prev_valid,
    int T, float rope_theta, float eps, int raw_ring_mask,
    bool fold_scale, bool lerp_prev, bool save_prev, cudaStream_t stream);

// L-3 full index scan masking out tail-resident pages to -INFINITY (0 PCIe wasted on FP16 tail!)
extern void idx_score_dev_pos_mask_tail(
    const int32_t* q_i8x4, const float* q_sc, const int32_t* k_blk_i8x4, const float* k_blk_sc,
    const int32_t* pos_ids, const int32_t* tail_page_ids, int tail_pages,
    float* scores_out, int32_t* d_row_lens_out,
    int T, int score_stride, int idx_gx, const int32_t* d_prefix_len, cudaStream_t stream);

extern void deepselect_v2_residency_bonus(
    ColdKvV2Handle* h, int qi,
    float* d_logits, const int32_t* d_row_lens,
    int T, int n_cols, int score_stride, float base_scale, cudaStream_t stream);

extern void deepselect_v2_zero_xfer_counts(ColdKvV2Handle* h, cudaStream_t stream);

extern void deepselect_v2_prefetch_plan_solo(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_selected_ids, const int32_t* d_pos_ids, const int32_t* d_prefix_len,
    int32_t* d_row_valid_k_scratch, int tail_pages,
    int T, int sblk_stride,
    int stride_s, const int32_t* d_step_idx,
    bool record_reqs_ready_ev, cudaStream_t st_prod);

extern void deepselect_v2_record_reqs_ready(ColdKvV2Handle* h, int qi, cudaStream_t st_prod);

extern void deepselect_v2_io_async(
    ColdKvV2Handle* h, int qi, uint8_t* d_hot_kv, float* d_hot_sc);

extern void deepselect_v2_wait_io(
    ColdKvV2Handle* h, int qi, cudaStream_t st_cons);

// Layer-L cold-skipping score_resident_i8 + FP16 tail-block scoring (runs concurrently with st_io_!)
extern void deepselect_v2_score_resident_and_tail(
    ColdKvV2Handle* h, int qi,
    const int32_t* q_i8x4, const float* q_sc,
    const int32_t* k_blk_i8x4, const float* k_blk_sc,
    const int32_t* pos_ids, const int32_t* d_prefix_len,
    const int32_t* tail_page_ids, int tail_pages,
    float* scores_out, int32_t* d_row_lens_scratch,
    int T, int n_cols, int score_stride, cudaStream_t stream);

extern void deepselect_v2_lookup_resident_slots_solo(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_selected_ids, const int32_t* d_pos_ids, const int32_t* d_prefix_len,
    int32_t* d_row_valid_k_scratch, int tail_pages,
    int32_t* d_hot_slots_out, int T, int sblk_stride,
    int stride_s, const int32_t* d_step_idx, cudaStream_t stream);

// Device-conditional dense history resolver for the 1025..2051 transition window (0-work no-op outside!)
extern void deepselect_v2_ensure_dense_history(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_pos_ids, const int32_t* d_prefix_len,
    int32_t* d_dense_ids_scratch, int32_t* d_dense_valid_k_scratch,
    int32_t* d_hot_slots_out, int T, int tail_pages, int idx_budget, cudaStream_t stream);

// Synchronous resolve helper for bulk prefill chunks (T > 64 or dense prefill <= 2051)
extern void deepselect_v2_resolve_sync(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_selected_ids, const int32_t* d_row_valid_k,
    int32_t* d_hot_slots_out, int bs, int topk, cudaStream_t stream);

// Multi-request batch DeepSelect v2 helpers (shared pool via global block IDs, d_req_bases=nullptr)
extern void deepselect_v2_prefetch_plan_batch(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_global_blks, const int32_t* d_row_valid_k,
    int32_t* d_hot_slots_out, int bs, int topk,
    int stride_s, const int32_t* d_step_idx,
    bool record_reqs_ready_ev, cudaStream_t st_prod);

extern void deepselect_v2_lookup_resident_slots_batch(
    ColdKvV2Handle* h, int qi,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_global_blks, const int32_t* d_row_valid_k,
    int32_t* d_hot_slots_out, int bs, int topk,
    int stride_s, const int32_t* d_step_idx, cudaStream_t stream);

extern void deepselect_v2_advance_step(int32_t* d_step_idx, cudaStream_t stream, int32_t delta = 1);

extern void stride_patch_tail_blk(
    const int32_t* d_pos_ids, const int32_t* d_prefix_len,
    int32_t* d_sparse_blks, int32_t* d_hot_slots,
    int T, int sblk_stride, int topk_blk,
    int stride_s, const int32_t* d_step_idx, cudaStream_t stream);

// Opt-in Zero-Tax Inline Rank-1 Thinkingless Steering (0% disabled, scale==0 bit-exact no-op)
extern void rank1_add_f16_inplace(
    const __half* x_in, __half* out_io,
    const float* a_vec, const float* b_vec,
    const float* d_row_scales, const float* d_scalar_scale, float host_scale,
    int num_tokens, int K, int N,
    int64_t x_row_stride, int64_t out_row_stride, int64_t out_col_offset,
    cudaStream_t stream);

extern void rank1_add_bf16_to_f16_inplace(
    const __nv_bfloat16* x_in, __half* out_io,
    const float* a_vec, const float* b_vec,
    const float* d_row_scales, const float* d_scalar_scale, float host_scale,
    int num_tokens, int K, int N,
    int64_t x_row_stride, int64_t out_row_stride, int64_t out_col_offset,
    cudaStream_t stream);

extern void rank1_add_f16_to_bf16_inplace(
    const __half* x_in, __nv_bfloat16* out_io,
    const float* a_vec, const float* b_vec,
    const float* d_row_scales, const float* d_scalar_scale, float host_scale,
    int num_tokens, int K, int N,
    int64_t x_row_stride, int64_t out_row_stride, int64_t out_col_offset,
    cudaStream_t stream);

extern void rank1_add_f16_interleaved_gate_inplace(
    const __half* x_in, __half* qg_out_io,
    const float* a_vec, const float* b_vec,
    const float* d_row_scales, const float* d_scalar_scale, float host_scale,
    int num_tokens, int K, int num_heads, int head_dim,
    int64_t x_row_stride, int64_t out_row_stride,
    cudaStream_t stream);

// L1 parity launcher for Wave E4c-F1 `fn_exl3_moe_input_had_i8_tile_win_fast_kernel` vs legacy
extern cudaError_t exl3_moe_input_had_tile_win_bm64_f16(
    const __half* X, const Exl3ExpertWeightsPod& ew, const Exl3MoeCsrDescPod& csr,
    int8_t* X_q_win, float* row_scales,
    void* ws, size_t ws_bytes,
    int max_slots, int K, bool use_fast, cudaStream_t stream);

// YaRN RoPE constant-memory initializer (`factor <= 1.0f` disables YaRN -> exact legacy bit-for-bit!)
extern cudaError_t set_yarn_rope_params(float rope_theta, float factor, int orig_max_pos);

} // namespace optc::fn_launch
