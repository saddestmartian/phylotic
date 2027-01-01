#pragma once
// Pure C++20 internal launcher interface for NemoChonk-Nano-95B-A7B runner TU split.
// ZERO `kernels/*.cuh` includes — safe for pure host C++20 compilation with `cl.exe`.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace optc {
class OptcReader;
struct GpuTokenLogprobPod;
namespace fast_boot {
struct FastLoadSegment;
struct FastBootStats;
} // namespace fast_boot
} // namespace optc

namespace optc::nemo_launch {

// ============================================================================
// Compile-time constants (static_assert-verified against kernels/*.cuh in .cu TUs)
// ============================================================================
static constexpr int kDFlash2MaxBlockSize = 32;
static constexpr int kDFlash2MaxLayers    = 8;
static constexpr int kDFlash2MaxTopK32    = 32;
static constexpr int kDFlash2TopKBlocks   = 256;

static constexpr int kKvPageSize          = 512;
static constexpr int kNopeMqaDecodeSplits = 128;
static constexpr int kTreeDFlashMaxNodes  = 32;

static constexpr int kMaxTopK             = 64;
static constexpr int kStage1Blocks        = 256;
static constexpr int kTopkStage1Blocks    = 64;
static constexpr int kWhileRingCap        = 128;
static constexpr int kMaxWhileEos         = 8;
static constexpr int kSpecWhileMaxRounds  = 128;
static constexpr int kMaxDsaCondHandles   = 16;
static constexpr int kSamBuckets          = 4;
static constexpr int kMaxSamTokens        = 64;
static constexpr int kRunnerMaxSpecBlock  =
    (kDFlash2MaxBlockSize > 32) ? kDFlash2MaxBlockSize : 32;

// ============================================================================
// Enums (mirrors of kernels::exl3 / kernels::nemochonk enums)
// ============================================================================
enum class Exl3Epilogue : int {
    NONE          = 0,
    CLAMPED_RELU2 = 1,
};

enum class PrefillMode : int {
    AUTO    = 0,
    INT8_TC = 1,
    FP16_TC = 2,
};

enum class RouterMode : int {
    DS3_SIGMOID_SCORE_BIAS = 0,
    SOFTMAX_TOPK           = 1,
};

// ============================================================================
// Sampler & CUDA-Graph Control POD Device Structs
// ============================================================================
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

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
struct DsaCondHandleArray {
    cudaGraphConditionalHandle h[kMaxDsaCondHandles];
    int count = 0;
};
#endif

// ============================================================================
// POD Mirrors of EXL3, DFlash-2, and Nemochonk-Ops Descriptor Structs
// (Verified via static_assert sizeof/alignof/offsetof in the .cu TUs!)
// ============================================================================
struct Exl3ExpertWeights {
    const uint16_t*        trellis_base              = nullptr;
    size_t                 trellis_expert_stride_u16 = 0;
    const __half*          suh_base                  = nullptr;
    const __half*          svh_base                  = nullptr;
    const uint16_t* const* trellis_ptrs              = nullptr;
    const __half* const*   suh_ptrs                  = nullptr;
    const __half* const*   svh_ptrs                  = nullptr;
};

struct Exl3MoeCsrDesc {
    const int32_t* d_u_active  = nullptr;
    const int32_t* active_exp  = nullptr;
    const int32_t* tok_offsets = nullptr;
    const int32_t* tok_ids     = nullptr;
    const int32_t* out_row_ids = nullptr;
    int            max_active  = 0;
};

struct Exl3BatchedProjItemHalf {
    const uint16_t* trellis        = nullptr;
    const __half*   suh            = nullptr;
    const __half*   svh            = nullptr;
    const __half*   bias           = nullptr;
    __half*         Y              = nullptr;
    int             N              = 0;
    int             bits_x2        = 0;
    Exl3Epilogue    epilogue       = Exl3Epilogue::NONE;
    float           epilogue_param = 16.0f;
};

struct alignas(16) DFlash2TreePlanDevice {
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

struct Exl3StickyRouterAccumPod {
    uint64_t sample_count       = 0;
    uint64_t sum_tokens         = 0;
    uint64_t sum_unique_experts = 0;
    uint64_t sum_active_slots   = 0;
    uint64_t sum_nominal_slots  = 0;
    double   sum_jaccard        = 0.0;
    double   sum_hbm_ratio      = 0.0;
};

struct DFlash2Nvfp4KvSliceBatchDesc {
    int n_layers;
    const uint64_t* W_q4[kDFlash2MaxLayers];
    const uint8_t*  W_s1[kDFlash2MaxLayers];
    const float*    W_s2[kDFlash2MaxLayers];
};

struct DFlash2CtxKvRingBatchDesc {
    int n_layers;
    const float*   k_norm_w[kDFlash2MaxLayers];
    __nv_bfloat16* K_ring[kDFlash2MaxLayers];
    __nv_bfloat16* V_ring[kDFlash2MaxLayers];
    int32_t        rcap[kDFlash2MaxLayers];
    uint8_t        apply_rope[kDFlash2MaxLayers];
};

struct DFlash2IngestTreeDesc {
    int n_layers;
    int H;
    int Hkv;
    int n_taps;
    float rope_theta;
    float rms_norm_eps;
    bool fc_is_nvfp4;
    const uint64_t*              fc_q4;
    const uint8_t*               fc_s1;
    const float*                 fc_s2;
    const __nv_bfloat16*         fc_bf16;
    const float*                 hidden_norm_w;
    bool kv_is_nvfp4;
    DFlash2Nvfp4KvSliceBatchDesc kv_nvfp4;
    const __nv_bfloat16*         kv_bf16[kDFlash2MaxLayers];
    DFlash2CtxKvRingBatchDesc    rings;
};

struct GdpTreeCommitCache {
    float*         k_norm_all        = nullptr;
    float*         v_tilde_all       = nullptr;
    float*         beta_decay_all    = nullptr;
    __nv_bfloat16* conv_in_all       = nullptr;
    size_t         k_layer_stride    = 0;
    size_t         v_layer_stride    = 0;
    size_t         bd_layer_stride   = 0;
    size_t         conv_layer_stride = 0;
    int            n_layers          = 0;
    int            T_cap             = 0;
    int            H                 = 24;
    int            d_tot             = 16896;

    float* k_layer(int g) const noexcept {
        return (k_norm_all != nullptr) ? (k_norm_all + static_cast<size_t>(g) * k_layer_stride) : nullptr;
    }
    float* v_layer(int g) const noexcept {
        return (v_tilde_all != nullptr) ? (v_tilde_all + static_cast<size_t>(g) * v_layer_stride) : nullptr;
    }
    float* bd_layer(int g) const noexcept {
        return (beta_decay_all != nullptr) ? (beta_decay_all + static_cast<size_t>(g) * bd_layer_stride) : nullptr;
    }
    __nv_bfloat16* conv_layer(int g) const noexcept {
        return (conv_in_all != nullptr) ? (conv_in_all + static_cast<size_t>(g) * conv_layer_stride) : nullptr;
    }
};

// ============================================================================
// Group A: EXL3 GEMM + DFlash-2 Drafter + NVFP4 Dense Launchers
// Implemented in `src/runners/nemochonk_gemm_kernels.cu`
// ============================================================================
extern cudaError_t exl3_mul1_gemm_f16_f16(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, bool force_decode_t64,
    uint32_t* fsk_done = nullptr,
    bool narrow_bm64 = false,
    const int32_t* d_active_T = nullptr);

extern cudaError_t exl3_mul1_gemm_decode_f16_f32(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern cudaError_t exl3_mul1_gemm_decode_bf16_f32(
    const __nv_bfloat16* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

extern cudaError_t exl3_mul1_gemm_batched_proj_f16(
    const __half* X, const Exl3BatchedProjItemHalf* projs, int num_projs,
    int T, int K, void* workspace, size_t workspace_bytes,
    cudaStream_t stream, PrefillMode prefill_mode,
    const int32_t* d_active_T = nullptr);

extern bool exl3_i8reg_active_for_slots(int max_slots) noexcept;

extern cudaError_t exl3_mul1_moe_csr_gemm_f16(
    const __half* X, const Exl3ExpertWeights& weights, const Exl3MoeCsrDesc& csr,
    __half* Y, int max_slots, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, bool x_is_pre_rotated,
    const Exl3ExpertWeights* next_suh_weights, float* out_row_amax, const float* in_row_amax,
    int moe_w2_prefill_mode_ovr = -1, bool* out_amax_emitted = nullptr, bool allow_i8reg = false);

extern cudaError_t exl3_moe_csr_input_had_f16(
    const __half* X, const Exl3ExpertWeights& weights, const Exl3MoeCsrDesc& csr,
    __half* X_had, int K, cudaStream_t stream);

// Wave N7-1: Fused Block-128 INT8 MoE W1 -> W2 Prefill (0 B extra VRAM, 2x less W1->W2 HBM traffic,
// eliminates 18.3M atomicMaxes + 364 quant_tile_win launches + 13-window W2 tail waves!)
extern cudaError_t exl3_mul1_moe_csr_w1_w2_blk128_i8_f16(
    const __half* X,
    const Exl3ExpertWeights& w1_weights, const Exl3ExpertWeights& w2_weights,
    const Exl3MoeCsrDesc& csr,
    void* blk128_buf, size_t blk128_buf_bytes,
    __half* Y_w2,
    int max_slots, int L_dim, int I_dim,
    int w1_bits_x2, int w2_bits_x2,
    void* workspace, size_t workspace_bytes,
    cudaStream_t stream,
    Exl3Epilogue w1_epilogue, float w1_epilogue_param,
    bool w1_bm128 = false);

// Wave N7-BM128: Pure INT8-TC (`mma.s8.m16n8k32`) BM=128 Fused MoE W1 -> W2 Prefill
// (36-38 KiB SMEM -> 2 CTAs/SM, 0 B spills, 0-bit exact INT8 parity with i8tc_bm64,
// cuts active expert tiles 1.67x at T=4096 + eliminates all W2 quant_tile_win windows!)
extern cudaError_t exl3_mul1_moe_csr_i8tc_bm128_w1_w2_f16(
    const __half* X,
    const Exl3ExpertWeights& w1_weights, const Exl3ExpertWeights& w2_weights,
    const Exl3MoeCsrDesc& csr,
    __half* w1_out_buf, float* w1_row_amax,
    __half* Y_w2,
    int max_slots, int L_dim, int I_dim,
    int w1_bits_x2, int w2_bits_x2,
    void* workspace, size_t workspace_bytes,
    cudaStream_t stream,
    Exl3Epilogue w1_epilogue, float w1_epilogue_param);

// Track E5: Native Blackwell MXFP4 (`E2M1` g32 `UE8M0`, 823 TF prefill / 1,093 GB/s decode) &
// H2-Protected BF16 Linear + Grouped MoE Launchers for Mistral 5 Nano
extern cudaError_t mxfp4_dense_gemm_f16_f16(
    const __half* X, const uint32_t* W_q4, const uint8_t* W_sc,
    __half* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue = Exl3Epilogue::NONE, float epilogue_param = 16.0f,
    int prefill_mode = 0);

extern cudaError_t mxfp4_dense_gemm_f16_f32(
    const __half* X, const uint32_t* W_q4, const uint8_t* W_sc,
    float* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

extern cudaError_t mxfp4_dense_gemm_bf16_f32(
    const __nv_bfloat16* X, const uint32_t* W_q4, const uint8_t* W_sc,
    float* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

extern cudaError_t bf16_dense_gemm_f16_f16(
    const __half* X, const __nv_bfloat16* W_bf16,
    __half* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue = Exl3Epilogue::NONE, float epilogue_param = 16.0f);

extern cudaError_t bf16_dense_gemm_f16_f32(
    const __half* X, const __nv_bfloat16* W_bf16,
    float* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

extern cudaError_t bf16_dense_gemm_bf16_f32(
    const __nv_bfloat16* X, const __nv_bfloat16* W_bf16,
    float* Y, int T, int K, int N,
    void* workspace, size_t workspace_bytes, cudaStream_t stream);

extern cudaError_t mxfp4_moe_csr_w1_w2_f16(
    const __half* X_lat,
    const uint32_t* W1_q4, const uint8_t* W1_sc,
    const uint32_t* W2_q4, const uint8_t* W2_sc,
    const Exl3MoeCsrDesc& csr,
    const int32_t* raw_exp_t1,
    void* w1_inter_buf, size_t w1_inter_bytes,
    __half* Y_w2,
    int T, int top_k, int L_dim, int I_dim,
    void* workspace, size_t workspace_bytes,
    cudaStream_t stream,
    float clamp_scale = 16.0f);

extern void launch_dflash2_nvfp4_linear(
    const __nv_bfloat16* X_bf16, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int N, int K, cudaStream_t stream);

extern void launch_nvfp4_dense_linear(
    const __nv_bfloat16* X_bf16, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int N, int K, cudaStream_t stream, bool bf16_act_prefill);

extern void launch_dflash2_bf16_linear_b16(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream);

extern void launch_bf16_dense_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream);

extern void launch_dflash2_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W_f32, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream);

extern void launch_dflash2_nvfp4_batched_kv_slice(
    const __nv_bfloat16* X_bf16, const DFlash2Nvfp4KvSliceBatchDesc& desc,
    __nv_bfloat16* Y_all, int T, int N_kv, int K, cudaStream_t stream);

extern void launch_dflash2_ctx_kv_prep_ring_batched(
    const __nv_bfloat16* KV_ctx_all, const DFlash2CtxKvRingBatchDesc& desc,
    const int32_t* pos_ids, int T_ctx, int Hkv, float rope_theta, float eps,
    cudaStream_t stream);

extern void launch_dflash2_ctx_kv_prep_ring(
    const __nv_bfloat16* KV_ctx, const float* k_norm_w, const int32_t* pos_ids,
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    int T_ctx, int Hkv, int swa_window, float rope_theta, float eps,
    cudaStream_t stream, int ring_cap, bool apply_rope);

extern void launch_dflash2_prepare_embed_norm0(
    const __nv_bfloat16* W_embed, const float* norm0_w,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    __nv_bfloat16* H_out, __nv_bfloat16* X_norm_out,
    int B, int H, int V, int32_t mask_token_id, float eps,
    cudaStream_t stream, int32_t* out_block_tok, int32_t* out_block_pos);

extern void launch_dflash2_grouped_conv_apply(
    const __nv_bfloat16* X, const __nv_bfloat16* base_kernel, const __nv_bfloat16* delta,
    __nv_bfloat16* Y, int B, int H, int conv_group_size, int side,
    cudaStream_t stream, int conv_kernel_size);

extern void launch_dflash2_qkv_prep_block(
    const __nv_bfloat16* QKV_block, const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_anchor_pos,
    __nv_bfloat16* Q_out, __nv_bfloat16* K_out, __nv_bfloat16* V_out,
    int B, int Hq, int Hkv, float rope_theta, float eps,
    cudaStream_t stream, bool apply_rope);

extern void launch_dflash2_noncausal_swa_attn(
    const __nv_bfloat16* Q_block, const __nv_bfloat16* K_ctx_ring, const __nv_bfloat16* V_ctx_ring,
    const __nv_bfloat16* K_block, const __nv_bfloat16* V_block, __nv_bfloat16* Out,
    const int32_t* d_anchor_pos, int B, int Hq, int Hkv, int swa_window,
    cudaStream_t stream, int ring_cap);

extern void launch_dflash2_conv_res_norm_bf16(
    const __nv_bfloat16* X_in, const __nv_bfloat16* base_kernel, const __nv_bfloat16* delta,
    __nv_bfloat16* H_res, const float* norm_w, __nv_bfloat16* X_norm_out,
    int B, int H, int conv_group_size, int side, float eps,
    cudaStream_t stream, int norm_row_offset, int conv_kernel_size);

extern void launch_dflash2_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* X_bf16, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int I, int K, cudaStream_t stream);

extern void launch_swiglu_packed_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int I, cudaStream_t stream);

extern int dflash2_tree_effective_steps(int S, int B_verify, int max_depth) noexcept;

extern void launch_dflash2_nvfp4_draft_head_selector_tree(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* blk_val_scratch, int32_t* blk_idx_scratch, float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int H, int B_verify,
    int max_depth, int max_fanout, float tau_tree, float output_multiplier,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree, float* logits_fallback,
    DFlash2TreeDedcParamsPod dedc = {});

extern void launch_dflash2_candidate_selector_tree(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int B_verify,
    int max_depth, int max_fanout, float tau_tree,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree,
    DFlash2TreeDedcParamsPod dedc = {});

extern void launch_dflash2_nvfp4_draft_head_logits(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* Logits, int T, int V_draft, int H, float output_multiplier, cudaStream_t stream);

extern void launch_dflash2_candidate_selector_dev(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    const float* d_temperature, const uint64_t* d_seed, int32_t* out_block_toks,
    int S, int K_sel, int R, int V, cudaStream_t stream,
    const int32_t* vocab_ids, int V_global);

extern void launch_dflash2_candidate_selector(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, int32_t* out_block_toks,
    int S, int K_sel, int R, int V, float temperature, uint64_t seed,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global);

extern void launch_dflash2_ingest_ctx_kv_tree(
    const DFlash2IngestTreeDesc& desc,
    const __nv_bfloat16* d_tap_buf, const int32_t* d_win_path,
    const int32_t* d_n_commit, const int32_t* d_pos_ref,
    __nv_bfloat16* d_tap_compact, __nv_bfloat16* d_ctx_proj, __nv_bfloat16* d_ctx_kv_all,
    int T_cap, bool pos_is_post_commit, cudaStream_t stream);

// ============================================================================
// Group B: Nemochonk-Ops + Local Sampler/While/DSA/GDP/Pad/Unpad Launchers
// Implemented in `src/runners/nemochonk_ops_kernels.cu`
// ============================================================================
extern size_t gdp_tree_fork_stack_bytes(int B_max, int H, int Dv, int Dk) noexcept;
extern size_t gdp_tree_commit_cache_bytes(
    int n_layers, int T_cap, int H, int d_tot, int P_hh, int Dk, int Dv) noexcept;
extern GdpTreeCommitCache gdp_tree_bind_commit_cache(
    void* ptr, int n_layers, int T_cap, int H, int d_tot, int P_hh, int Dk, int Dv) noexcept;
extern size_t gdp_prefill_workspace_bytes(int T, int H, int Dk, int Dv, int P) noexcept;
extern size_t nope_mqa_decode_scratch_bytes(int T, int Hq, int D, int n_splits) noexcept;
extern size_t nemochonk_router_workspace_bytes(int T, int E) noexcept;

extern void nemochonk_router_topk_csr(
    const __half* X, const __half* W_gate, const float* router_biases, void* workspace,
    int32_t* raw_exp, float* raw_w, int32_t* d_U_active, int32_t* active_exp,
    int32_t* tok_offsets, int32_t* tok_ids, float* tok_weights, int32_t* tok_slot_map,
    int T, int H, int E, int K, RouterMode mode, float routed_scale, cudaStream_t stream,
    const int32_t* d_active_T = nullptr, MoeRouterPrunePod prune = {});

extern void exl3_sticky_router_accum(
    const int32_t* topk_ids, int32_t T, int32_t top_k, int32_t n_experts,
    const int32_t* d_active_T, Exl3StickyRouterAccumPod* accum, cudaStream_t stream);

extern void latent_moe_reduce_rmsnorm(
    const __half* expert_out, const float* raw_w, const int32_t* tok_slot_map,
    const float* norm_weight, __half* y_out,
    int T, int K, int D, float eps, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern void wide_residual_read_rmsnorm(
    const float* streams, const float* read_logit, const float* rmsnorm_weight,
    __half* out, int T, int H, float eps, cudaStream_t stream);

extern void wide_residual_dual_read_rmsnorm(
    const float* streams,
    const float* read_logit_a, const float* rmsnorm_w_a, __half* out_a,
    const float* read_logit_b, const float* rmsnorm_w_b, __half* out_b,
    int T, int H, float eps, cudaStream_t stream);

extern void wide_residual_write_then_read_rmsnorm(
    const float* streams_in, float* streams_out, const __half* update,
    const float* write_logit, const float* retention_logit,
    const float* read_logit, const float* rmsnorm_weight, __half* out,
    int T, int H, float max_forget, float eps, const __half* update_add,
    cudaStream_t stream,
    __nv_bfloat16* tap_out = nullptr, const float* tap_read_logit = nullptr,
    int tap_slot = 0, int tap_n_taps = 0,
    const int32_t* d_active_T = nullptr);

extern void wide_residual_write_then_dual_read_rmsnorm(
    const float* streams_in, float* streams_out, const __half* update,
    const float* write_logit, const float* retention_logit,
    const float* read_logit_a, const float* rmsnorm_w_a, __half* out_a,
    const float* read_logit_b, const float* rmsnorm_w_b, __half* out_b,
    int T, int H, float max_forget, float eps, const __half* update_add,
    cudaStream_t stream,
    __nv_bfloat16* tap_out = nullptr, const float* tap_read_logit = nullptr,
    int tap_slot = 0, int tap_n_taps = 0,
    const int32_t* d_active_T = nullptr);

extern void wide_residual_write(
    const float* streams_in, float* streams_out, const __half* update,
    const float* write_logit, const float* retention_logit,
    int T, int H, float max_forget, const __half* update_add,
    cudaStream_t stream,
    __nv_bfloat16* tap_out = nullptr, const float* tap_read_logit = nullptr,
    int tap_slot = 0, int tap_n_taps = 0);

extern void small_fp16_proj_dual(
    const __half* X,
    const __half* W0, __half* Y0, int N0,
    const __half* W1, __half* Y1, int N1,
    int T, int H, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern void small_fp16_proj_triple(
    const __half* X,
    const __half* W0, __half* Y0, int N0,
    const __half* W1, __half* Y1, int N1,
    const __half* W2, __half* Y2, int N2,
    int T, int H, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern void gdp_causal_conv1d_silu_tree_plan(
    const __half* q_raw, const __half* k_raw, const __half* v_raw,
    const __nv_bfloat16* conv_w, const float* conv_bias,
    const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_in_cache,
    const DFlash2TreePlanDevice* d_plan,
    float* q_out, float* k_out, float* v_out,
    int T_cap, int d_q, int d_k, int d_v, cudaStream_t stream);

extern void gdp_decode_fused_tree_plan(
    const float* q_tilde, const float* k_tilde, const float* v_tilde,
    const __half* z_gate, const __half* b_raw, const __half* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in, float* S_fork_stack,
    float* k_norm_cache, float* v_tilde_cache, float* beta_decay_cache,
    const DFlash2TreePlanDevice* d_plan,
    __half* out, int T_cap, int H, float rms_norm_eps,
    bool has_decay_lower_bound, float decay_lower_bound,
    cudaStream_t stream, bool use_cluster);

extern void gdp_causal_conv1d_silu_sam_ro(
    const __half* q_raw, const __half* k_raw, const __half* v_raw,
    const __nv_bfloat16* conv_w, const float* conv_bias,
    const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_in_cache,
    float* q_out, float* k_out, float* v_out,
    int T, int d_q, int d_k, int d_v, cudaStream_t stream);

extern void gdp_decode_fused_sam_ro(
    const float* q_tilde, const float* k_tilde, const float* v_tilde,
    const __half* z_gate, const __half* b_raw, const __half* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in,
    float* k_norm_cache, float* v_tilde_cache, float* beta_decay_cache,
    __half* out, int T, int H, float rms_norm_eps,
    bool has_decay_lower_bound, float decay_lower_bound, cudaStream_t stream);

extern void gdp_causal_conv1d_silu(
    const __half* q_raw, const __half* k_raw, const __half* v_raw,
    const __nv_bfloat16* conv_w, const float* conv_bias,
    const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_state_out, __nv_bfloat16* conv_state_snap,
    float* q_out, float* k_out, float* v_out,
    int T, int d_q, int d_k, int d_v, cudaStream_t stream);

extern void gdp_decode_fused(
    const float* q_tilde, const float* k_tilde, const float* v_tilde,
    const __half* z_gate, const __half* b_raw, const __half* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in, float* S_out, float* S_snap,
    __half* out, int T, int H, float rms_norm_eps,
    bool has_decay_lower_bound, float decay_lower_bound, cudaStream_t stream);

extern void gdp_prefill_chunked(
    const float* q_tilde, const float* k_tilde, const float* v_tilde,
    const __half* z_gate, const __half* b_raw, const __half* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in, float* S_out, __half* out, void* workspace,
    int T, int H, float rms_norm_eps,
    bool has_decay_lower_bound, float decay_lower_bound, cudaStream_t stream);

extern void gdp_commit_tree_path_all_layers(
    float* const* S_live_ptrs, __nv_bfloat16* const* conv_live_ptrs,
    const GdpTreeCommitCache& cache,
    const int32_t* d_win_path, const int32_t* d_n_commit,
    int host_n_commit, cudaStream_t stream);

extern void gdp_commit_linear_all_layers(
    float* const* S_live_ptrs, __nv_bfloat16* const* conv_live_ptrs,
    const GdpTreeCommitCache& cache,
    const int32_t* d_n_commit, int host_n_commit, cudaStream_t stream);

extern void dsa_layernorm(
    const __half* x_in, const float* weight, const float* bias, __half* y_out,
    int T, int D, float eps, cudaStream_t stream);

extern void dsa_k_ln_quant_scatter_fp8(
    const __half* k_raw, const float* weight, const float* bias,
    uint8_t* K_idx_pages_fp8, uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, float eps, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern void dsa_knorm_scatter(
    const __half* k_raw, const float* weight, const float* bias,
    __half* K_idx_pages, const int32_t* page_table, const int32_t* pos_ids,
    int T, float eps, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern void dsa_indexer_score_and_topk_fp8(
    const __half* q_idx, const __half* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids,
    float* scores, int32_t* topk_indices,
    int T, int kv_len, int score_stride, int topk, float weight_scale, cudaStream_t stream);

extern void dsa_indexer_score_fp8_tree_plan(
    const __half* q_idx, const __half* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    float* scores, int T_cap, int max_ctx, int score_stride,
    int topk_bypass, float weight_scale, cudaStream_t stream);

extern void dsa_topk_select_tree_plan(
    const float* scores, const DFlash2TreePlanDevice* d_plan, int32_t* topk_indices,
    int T_cap, int score_stride, int topk, bool emit_short_identity, cudaStream_t stream);

extern void dsa_indexer_score_fp8_dev_pos(
    const __half* q_idx, const __half* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids, float* scores,
    int T, int max_ctx, int score_stride, int topk, float weight_scale, cudaStream_t stream);

extern void dsa_topk_select_dev_pos(
    const float* scores, const int32_t* pos_ids, int32_t* topk_indices,
    int T, int score_stride, int topk, cudaStream_t stream);

extern void nope_mqa_kv_scatter(
    const __half* K_in, const __half* V_in,
    __half* K_pages_f16, __half* V_pages_f16,
    int8_t* K_pages_i8, int8_t* V_pages_i8,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern void nope_mqa_kv_scatter_k4v4(
    const __half* K_in, const __half* V_in,
    uint8_t* K_pages_u4, uint8_t* V_pages_u4,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern void nope_mqa_decode_k4v4_tree_plan(
    const __half* Q, const uint8_t* K_pages_u4, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int Hq, int n_splits, float scale, cudaStream_t stream);

extern void nope_mqa_decode_k4v4(
    const __half* Q, const uint8_t* K_pages_u4, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int Hq, int n_splits, float scale, cudaStream_t stream);

extern void nope_mqa_prefill_k4v4(
    const __half* Q, const uint8_t* K_pages_u4, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream);

extern void nope_mqa_kv_scatter_nvfp4(
    const __half* K_in, const __half* V_in,
    uint8_t* K_pages_nvfp4, uint8_t* V_pages_nvfp4,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern void nope_mqa_decode_nvfp4_tree_plan(
    const __half* Q, const uint8_t* K_pages_nvfp4, const uint8_t* V_pages_nvfp4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int Hq, int n_splits, float scale, cudaStream_t stream);

extern void nope_mqa_decode_nvfp4(
    const __half* Q, const uint8_t* K_pages_nvfp4, const uint8_t* V_pages_nvfp4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int Hq, int n_splits, float scale, cudaStream_t stream);

extern void nope_mqa_prefill_nvfp4(
    const __half* Q, const uint8_t* K_pages_nvfp4, const uint8_t* V_pages_nvfp4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream);

extern void nope_mqa_kv_scatter_k6v4(
    const __half* K_in, const __half* V_in,
    uint8_t* K_pages_k6, uint8_t* V_pages_u4,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern void nope_mqa_decode_k6v4_tree_plan(
    const __half* Q, const uint8_t* K_pages_k6, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int Hq, int n_splits, float scale, cudaStream_t stream);

extern void nope_mqa_decode_k6v4(
    const __half* Q, const uint8_t* K_pages_k6, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int Hq, int n_splits, float scale, cudaStream_t stream);

extern void nope_mqa_prefill_k6v4(
    const __half* Q, const uint8_t* K_pages_k6, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream);

extern void nope_mqa_kv_scatter_defect(
    const __half* K_in, const __half* V_in,
    uint8_t* K_pages_u2, uint8_t* V_pages_u2,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream,
    const __half2* cb_k = nullptr,
    const int32_t* d_active_T = nullptr);

extern void nope_mqa_decode_defect_tree_plan(
    const __half* Q, const uint8_t* K_pages_u2, const uint8_t* V_pages_u2,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int Hq, int n_splits, float scale, cudaStream_t stream,
    const __half2* cb_k = nullptr);

extern void nope_mqa_decode_defect(
    const __half* Q, const uint8_t* K_pages_u2, const uint8_t* V_pages_u2,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int Hq, int n_splits, float scale, cudaStream_t stream,
    const __half2* cb_k = nullptr);

extern void nope_mqa_prefill_defect(
    const __half* Q, const uint8_t* K_pages_u2, const uint8_t* V_pages_u2,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream,
    const __half2* cb_k = nullptr);

extern void nope_mqa_decode_tree_plan(
    bool use_k8v8,
    const __half* Q,
    const __half* K_pages_f16, const __half* V_pages_f16,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int n_splits, float scale, cudaStream_t stream);

extern void nope_mqa_decode(
    bool use_k8v8,
    const __half* Q,
    const __half* K_pages_f16, const __half* V_pages_f16,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int n_splits, float scale, cudaStream_t stream);

extern void nope_mqa_prefill(
    bool use_k8v8,
    const __half* Q,
    const __half* K_pages_f16, const __half* V_pages_f16,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, float scale, cudaStream_t stream);

extern void nope_mqa_compact_tree_kv_all_layers(
    __half* const* K_pages_f16_ptrs, __half* const* V_pages_f16_ptrs,
    int8_t* const* K_pages_i8_ptrs, int8_t* const* V_pages_i8_ptrs,
    uint8_t* const* K_pages_u4_ptrs, uint8_t* const* V_pages_u4_ptrs,
    float* const* K_scales_ptrs, float* const* V_scales_ptrs,
    uint8_t* const* K_idx_pages_fp8_ptrs, uint8_t* const* K_idx_scales_ue8_ptrs,
    __half* const* K_idx_pages_f16_ptrs,
    const int32_t* page_table,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_anchor_pos,
    int n_qsa_layers, int host_n_commit, int host_anchor_pos, cudaStream_t stream,
    int kv_u4_bytes = 128, int kv_v_u4_bytes = -1);

extern void nemochonk_tree_verify_commit_and_clamp_plan(
    const int32_t* d_out_tok, const DFlash2TreePlanDevice* d_plan,
    int32_t* d_win_path, int32_t* d_emit_tokens, int32_t* d_n_commit,
    int32_t* d_next_anchor_tok, int32_t* d_pos, int32_t* d_pre_anchor_pos,
    int32_t* d_hit_eos, const int32_t* d_emitted_so_far, const int32_t* d_eos_ids,
    int num_eos, int max_emit_tokens, int max_ctx, int vocab_size, cudaStream_t stream);

// Local Sampler / While / Spec-While / DSA / GDP / Pad / Unpad Launchers
extern void launch_sample_logits(
    const float* logits, const int32_t* counts,
    const SampleParamsDevice* d_sp, const int32_t* d_use_pen,
    const int32_t* pos_ids,
    float* blk_val, int32_t* blk_idx,
    int32_t* out_tok, int32_t* out_tok_mapped,
    int T, int V, bool greedy_only, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);

extern void launch_nemo_gpu_top_logprobs(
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

extern void launch_nemo_apply_token_bitmask(
    float* d_logits,
    const uint32_t* d_bitmask,
    int vocab_size,
    cudaStream_t stream);

extern void launch_nemo_apply_token_bitmask_batch(
    float* d_logits,
    const uint32_t* d_bitmasks,
    int n_rows,
    int vocab_size,
    size_t logit_row_stride,
    size_t mask_row_stride_words,
    const uint8_t* d_row_active,
    cudaStream_t stream);

extern void launch_while_init(
    WhileControlDevice* d_ctrl, SampleParamsDevice* d_sp,
    int32_t* d_tok_in, int32_t* d_pos_ids, int32_t* d_token_counts,
    SampleParamsDevice sp_val, WhileControlDevice ctrl_init,
    int32_t first_tok, int32_t first_pos, cudaStream_t stream);

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
extern void launch_while_epilogue(
    const int32_t* d_out_tok, int32_t* d_tok_in, int32_t* d_pos_ids,
    int32_t* d_token_counts, WhileControlDevice* d_ctrl,
    int32_t* d_out_ring_mapped, const int32_t* d_host_cancel_mapped,
    cudaGraphConditionalHandle while_handle, cudaStream_t stream);

extern void launch_spec_while_init(
    SpecWhileControlDevice* d_ctrl, SampleParamsDevice* d_sp,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, int32_t* d_use_pen,
    float* d_draft_temp, uint64_t* d_draft_seed, float* d_tree_tau,
    int32_t* d_token_counts, SampleParamsDevice sp_val, SpecWhileControlDevice ctrl_init,
    float draft_temp, uint64_t draft_seed, float tree_tau, cudaStream_t stream);

extern void launch_set_dsa_cond_handles(
    const int32_t* d_pos_ptr, const int32_t* d_tree_sz,
    int T_cap, int idx_budget, DsaCondHandleArray handles, cudaStream_t stream,
    int stride_s = 1, const int32_t* d_stride_step = nullptr,
    int32_t* d_stride_prev_pos = nullptr, int32_t* d_xfer_counts_to_zero = nullptr);

extern void launch_stride_step_advance(
    int32_t* d_stride_step, const int32_t* d_pos_ptr, const int32_t* d_tree_sz,
    int T_cap, int idx_budget, cudaStream_t stream);

extern void launch_spec_while_epilogue(
    const int32_t* d_draft_tok, const int32_t* d_pred_tok,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos, int32_t* d_token_counts,
    SpecWhileControlDevice* d_ctrl, SpecWhileIoMapped* d_io_mapped,
    cudaGraphConditionalHandle while_handle, cudaStream_t stream);

extern void launch_tree_spec_while_verify_clamp_publish(
    bool use_while_handle, bool use_if_draft_handle,
    const int32_t* d_out_tok, const DFlash2TreePlanDevice* d_plan,
    int32_t* d_win_path, int32_t* d_emit_tokens, int32_t* d_n_commit,
    int32_t* d_pre_anchor_pos, int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    int32_t* d_token_counts, SpecWhileControlDevice* d_ctrl, SpecWhileIoMapped* d_io_mapped,
    cudaGraphConditionalHandle while_handle, cudaGraphConditionalHandle if_draft_handle,
    cudaStream_t stream);
#endif

extern void launch_set_verify_pos(
    const int32_t* d_anchor_pos, int32_t* d_pos_ids, int B, cudaStream_t stream);

extern void launch_record_tokens(
    const int32_t* toks, int32_t* counts, int n, int V, cudaStream_t stream);

extern void launch_gdp_rollback_all_layers(
    float* const* S_live_ptrs, const float* const* S_snap_ptrs,
    __nv_bfloat16* const* conv_live_ptrs, const __nv_bfloat16* const* conv_snap_ptrs,
    const int32_t* d_acc_idx, size_t S_elems_per_layer, size_t conv_elems_per_layer,
    int num_gdp_layers, int blocks_x, cudaStream_t stream);

extern void launch_fill_iota(int32_t* dst, int n, cudaStream_t stream);

extern void launch_embed_expand_3stream(
    const __nv_bfloat16* embed_w, const int32_t* tok_ids, float* streams,
    int T, int H, int V, cudaStream_t stream);

// Track A A7: `vocab-block-v1` opaque owner & 0-bit exact Nano embed launchers (~449 MiB VRAM saved!)
struct VocabBlockV1Handle;
extern VocabBlockV1Handle* create_vocab_block_v1_from_bf16(
    const __nv_bfloat16* d_bf16, int V, int H, cudaStream_t stream, size_t* out_vram_bytes);
extern void destroy_vocab_block_v1(VocabBlockV1Handle* handle) noexcept;
extern void launch_vb1_embed_expand_3stream(
    const VocabBlockV1Handle* vb1, const int32_t* tok_ids, float* streams,
    int T, cudaStream_t stream);
extern void launch_vb1_dflash2_prepare_embed_norm0(
    const VocabBlockV1Handle* vb1, const float* norm0_w, const int32_t* d_anchor_tok,
    __nv_bfloat16* d_draft_h, __nv_bfloat16* d_draft_norm,
    int B, int mask_token_id, float rms_eps, cudaStream_t stream);
extern void launch_vb1_batch_dflash2_embed_norm0(
    const VocabBlockV1Handle* vb1, const float* norm0_w, const int32_t* tok_ids,
    __nv_bfloat16* d_draft_h, __nv_bfloat16* d_draft_norm,
    int T, float rms_eps, cudaStream_t stream);

extern void launch_dsa_score_dev_pos(
    const __half* q_idx, const __half* w_idx, const __half* K_idx_pages,
    const int32_t* page_table, const int32_t* pos_ids, float* scores,
    int T, int score_stride, int topk, float weight_scale, int score_ctas,
    cudaStream_t stream);

extern void launch_dsa_topk_dev_pos(
    const float* scores, const int32_t* pos_ids, int32_t* topk_indices,
    int T, int score_stride, int topk, cudaStream_t stream);

extern void launch_pad_q_to16(
    const __half* Q_in, __half* Q_pad, int T, int Hq, cudaStream_t stream);

extern void launch_unpad_o_from16(
    const __half* O_pad, __half* O_out, int T, int Hq, cudaStream_t stream);

// Track D3b (`A7-v2`): DeepSelect v2 8-Token Micro-Page Cold-KV + StrideKV Opaque Owner & Launchers
extern void launch_nemo_lerp_q_idx_fp16(
    __half* d_idx_q, const __half* d_idx_q_prev, const uint8_t* d_valid,
    int n_elems, cudaStream_t stream);

extern void launch_nemo_save_q_idx_prev(
    const __half* d_idx_q, __half* d_idx_q_prev, uint8_t* d_valid,
    int n_elems, cudaStream_t stream);

extern void launch_nemo_stride_patch_self_tokens(
    int32_t* d_topk, const int32_t* d_pos_ids,
    const int32_t* d_stride_step, const int32_t* d_stride_prev_pos,
    int T_cap, int topk, int stride_s, bool force_patch, cudaStream_t stream);

extern void launch_nemo_stride_patch_self_tokens_tree_plan(
    int32_t* d_topk, const DFlash2TreePlanDevice* d_plan,
    const int32_t* d_stride_step, const int32_t* d_stride_prev_pos,
    int T_cap, int topk, int stride_s, bool force_patch, cudaStream_t stream);

// Track D3a-3: Opt-in Tier-3 Safe File-Backed NVMe Spill config (pure C++20 mirror of ColdKvTier3Config)
struct ColdKvTier3Params {
    bool        enabled           = false;
    const char* spill_dir         = nullptr;
    size_t      ram_budget_bytes  = 0;
    size_t      nvme_budget_bytes = 0;
    size_t      staging_mb        = 16;
};

struct ColdKvV2Handle;
extern ColdKvV2Handle* create_cold_kv_v2(
    int n_qsa_layers, bool is_k4v4, int total_logical_blocks, int hot_blocks_per_layer,
    int max_bs, int max_topk, int io_depth, int stride_s, int max_scatter_T,
    size_t* out_vram_bytes, size_t* out_host_bytes,
    const ColdKvTier3Params* tier3 = nullptr);
extern void destroy_cold_kv_v2(ColdKvV2Handle* handle) noexcept;
extern bool cold_kv_v2_tier3_enabled(const ColdKvV2Handle* handle) noexcept;
extern int  cold_kv_v2_tier3_ram_blocks(const ColdKvV2Handle* handle) noexcept;
extern bool cold_kv_v2_stage_tier3_blocks(
    ColdKvV2Handle* handle, int qi, const int32_t* host_needed_blks, int count,
    cudaStream_t stream = nullptr);
extern bool cold_kv_v2_stage_tier3_device_blocks(
    ColdKvV2Handle* handle, int qi,
    const int32_t* d_pos_or_ids, const int32_t* d_req_ids, const int32_t* d_req_bases,
    int count, bool is_positions, cudaStream_t stream = nullptr);
extern void reset_cold_kv_v2(ColdKvV2Handle* handle, cudaStream_t stream = nullptr, bool reset_step_idx = false);
extern void reset_cold_kv_v2_layer(ColdKvV2Handle* handle, int qi, cudaStream_t stream = nullptr, bool reset_step_idx = false);
extern int  cold_kv_v2_n_qsa(const ColdKvV2Handle* handle) noexcept;
extern int  cold_kv_v2_hot_cap(const ColdKvV2Handle* handle) noexcept;
extern int  cold_kv_v2_max_blocks(const ColdKvV2Handle* handle) noexcept;
extern int  cold_kv_v2_max_bs(const ColdKvV2Handle* handle) noexcept;
extern int  cold_kv_v2_max_scatter_T(const ColdKvV2Handle* handle) noexcept;
extern bool cold_kv_v2_is_k4v4(const ColdKvV2Handle* handle) noexcept;
extern cudaStream_t cold_kv_v2_io_stream(const ColdKvV2Handle* handle) noexcept;
extern void cold_kv_v2_bind_pool_slice(ColdKvV2Handle* handle, int qi, int local_q, int group_blks) noexcept;
extern void cold_kv_v2_restore_default_slices(ColdKvV2Handle* handle) noexcept;
extern int32_t* cold_kv_v2_xfer_counts(ColdKvV2Handle* handle) noexcept;
extern int32_t* cold_kv_v2_req_bases(ColdKvV2Handle* handle) noexcept;
extern uint8_t* cold_kv_v2_layer_hot_kv(ColdKvV2Handle* handle, int qi) noexcept;
extern float*   cold_kv_v2_layer_hot_sc(ColdKvV2Handle* handle, int qi) noexcept;
extern const int32_t* cold_kv_v2_layer_blk_to_slot(const ColdKvV2Handle* handle, int qi) noexcept;
extern void launch_cold_kv_v2_scatter_linear(
    ColdKvV2Handle* handle, int qi,
    const __half* K_in, const __half* V_in,
    const int32_t* d_pos_ids, int T, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);
extern void launch_cold_kv_v2_prefill_linear(
    ColdKvV2Handle* handle, int qi,
    const __half* Q, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, int group_blks, float scale, cudaStream_t stream);
extern void launch_cold_kv_v2_flush_linear_to_uva(
    ColdKvV2Handle* handle, int qi,
    int blk_beg, int blk_end, cudaStream_t stream = nullptr);
extern void launch_cold_kv_v2_zero_xfer_counts(ColdKvV2Handle* handle, cudaStream_t stream);
extern void launch_cold_kv_v2_residency_bonus(
    ColdKvV2Handle* handle, int qi,
    float* d_logits, const int32_t* d_pos_ids, const DFlash2TreePlanDevice* d_tree_plan,
    const int32_t* d_req_bases, int bs, int n_cols, int score_stride, float base_scale,
    cudaStream_t stream);
extern void launch_cold_kv_v2_prefetch_plan(
    ColdKvV2Handle* handle, int qi,
    const int32_t* d_selected_ids, const int32_t* d_row_valid_k, const int32_t* d_req_bases,
    int bs, int topk, cudaStream_t st_prod,
    int stride_s_override, const int32_t* d_step_idx_override, bool run_update_price,
    bool record_event = true,
    const int32_t* d_row_req_ids = nullptr);
extern void launch_cold_kv_v2_record_reqs_ready(ColdKvV2Handle* handle, int qi, cudaStream_t st_prod);
extern void launch_cold_kv_v2_io_async(ColdKvV2Handle* handle, int qi);
extern void launch_cold_kv_v2_io_on_stream(ColdKvV2Handle* handle, int qi, cudaStream_t stream);
extern void launch_cold_kv_v2_wait_io(ColdKvV2Handle* handle, int qi, cudaStream_t st_cons);
extern void launch_cold_kv_v2_prepare_scatter(
    ColdKvV2Handle* handle, int qi,
    const int32_t* d_pos_ids, const int32_t* d_req_ids, const int32_t* d_req_bases,
    int T, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);
extern void launch_cold_kv_v2_scatter_prepared(
    ColdKvV2Handle* handle, int qi,
    const __half* K_in, const __half* V_in,
    const int32_t* d_pos_ids, int T, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);
extern void launch_cold_kv_v2_scatter(
    ColdKvV2Handle* handle, int qi,
    const __half* K_in, const __half* V_in,
    const int32_t* d_pos_ids, const int32_t* d_req_ids, const int32_t* d_req_bases,
    int T, cudaStream_t stream,
    const int32_t* d_active_T = nullptr);
extern void launch_cold_kv_v2_score_resident_fp8(
    ColdKvV2Handle* handle, int qi,
    const __half* q_idx, const __half* w_idx,
    const uint8_t* k_fp8, const uint8_t* k_sc_ue8,
    const int32_t* page_table, int page_table_stride,
    const int32_t* d_pos_ids, const DFlash2TreePlanDevice* d_tree_plan,
    const int32_t* d_req_bases, float* scores_out,
    int bs, int n_cols, int score_stride, float weight_scale, cudaStream_t stream);
extern void launch_cold_kv_v2_decode(
    ColdKvV2Handle* handle, int qi,
    const __half* Q, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T, int Hq, int n_splits, float scale, cudaStream_t stream);
extern void launch_cold_kv_v2_decode_tree_plan(
    ColdKvV2Handle* handle, int qi,
    const __half* Q, const DFlash2TreePlanDevice* d_plan,
    const int32_t* sparse_idx, int topk, void* scratch, __half* out,
    int T_cap, int Hq, int n_splits, float scale, cudaStream_t stream);
extern void launch_cold_kv_v2_prefill(
    ColdKvV2Handle* handle, int qi,
    const __half* Q, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream);
extern void launch_cold_kv_v2_compact_tree_all_layers(
    ColdKvV2Handle* handle,
    uint8_t* const* K_idx_pages_fp8_ptrs, uint8_t* const* K_idx_scales_ue8_ptrs,
    __half* const* K_idx_pages_f16_ptrs,
    const int32_t* page_table,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_anchor_pos,
    int host_n_commit, int host_anchor_pos, cudaStream_t stream);
extern void launch_cold_kv_v2_ensure_dense_resident(
    ColdKvV2Handle* handle, int qi, int n_tokens, cudaStream_t stream);

// Wave N6-6b: O(1) Long-Context DFlash-2 Layer-4 Sparse Attention (`SWA-2048 U Layer-36 QSA Top-2048`)
extern size_t dflash2_l4_sparse_attn_scratch_bytes(int B, int Hq, int splits = 16) noexcept;
extern void launch_nemo_copy_dsa_topk_win_row(
    const int32_t* src_topk,
    const int32_t* d_win_path,
    const int32_t* d_n_commit,
    const int32_t* d_last_acc,
    int32_t* dst_topk,
    int topk, int T_cap, int fixed_row,
    cudaStream_t stream);
extern void launch_dflash2_l4_sparse_attn(
    const __nv_bfloat16* Q_block,
    const __nv_bfloat16* K_ctx_ring,
    const __nv_bfloat16* V_ctx_ring,
    const __nv_bfloat16* K_block,
    const __nv_bfloat16* V_block,
    const int32_t*       d_qsa_topk,
    __nv_bfloat16*       Out,
    const int32_t*       d_anchor_pos,
    void*                scratch,
    int B, int Hq, int Hkv, int full_window, int ring_cap,
    int local_swa, int topk_len,
    cudaStream_t stream);

// Wave N7: Nano Cold Prefill + Cold-KV Row-Major `layer_prefill` Accelerators
extern void launch_n7_warmup_prefill_maxshared();

extern void launch_n7_nope_mqa_prefill_k8v8(
    const __half* Q,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, cudaStream_t stream);

extern void launch_n7_cold_kv_v2_prefill_k8v8(
    ColdKvV2Handle* handle, int qi,
    const __half* Q, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, int linear_group_blks, float scale, cudaStream_t stream);

extern void launch_n7_dsa_score_and_topk_fp8(
    const __half* q_idx, const __half* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids,
    void* scores_buf, int32_t* topk_indices,
    int T, int kv_len, int score_stride, int topk, float weight_scale,
    bool use_fp16_scores, cudaStream_t stream);

extern void launch_n7_small_fp16_proj_dual_pf(
    const __half* X,
    const __half* W0, __half* Y0, int N0,
    const __half* W1, __half* Y1, int N1,
    int T, int H, cudaStream_t stream);

extern void launch_n7_small_fp16_proj_triple_pf(
    const __half* X,
    const __half* W0, __half* Y0, int N0,
    const __half* W1, __half* Y1, int N1,
    const __half* W2, __half* Y2, int N2,
    int T, int H, cudaStream_t stream);

extern void launch_n7_nemochonk_router_topk_csr_pf(
    const __half* X, const __half* W_gate, const float* router_biases, void* workspace,
    int32_t* raw_exp, float* raw_w, int32_t* d_U_active, int32_t* active_exp,
    int32_t* tok_offsets, int32_t* tok_ids, float* tok_weights, int32_t* tok_slot_map,
    int T, int H, int E, int K, RouterMode mode, float routed_scale, cudaStream_t stream,
    const int32_t* d_active_T = nullptr, MoeRouterPrunePod prune = {});

extern void launch_n7_cast_f32_to_bf16(
    const float* src, __nv_bfloat16* dst, size_t n_elems, cudaStream_t stream);

extern void launch_n7_cast_bf16_to_f32(
    const __nv_bfloat16* src, float* dst, size_t n_elems, cudaStream_t stream);

// Bulk tensor upload & Windows overlapped boot wrappers (container.hpp / nemochonk_fast_loader.hpp
// guard CUDA upload helpers behind __CUDACC__, so these live in nemochonk_ops_kernels.cu).
struct TensorUploadJobPod {
    uint64_t    file_offset;
    uint64_t    nbytes;
    void*       device_dst;
    uint64_t    expected_fnv1a;
    const char* name;
};

extern void bulk_upload_tensors(
    const optc::OptcReader& rd,
    const TensorUploadJobPod* jobs,
    size_t num_jobs,
    bool verify_checksum,
    cudaStream_t stream);

#if defined(_WIN32)
struct OverlappedBootLoaderHandle;
extern OverlappedBootLoaderHandle* create_overlapped_boot_loader();
extern void destroy_overlapped_boot_loader(OverlappedBootLoaderHandle* handle) noexcept;
extern void overlapped_boot_start_preread(
    OverlappedBootLoaderHandle* handle,
    const optc::fast_boot::FastLoadSegment* segments,
    size_t num_segments);
extern void overlapped_boot_start_streaming(
    OverlappedBootLoaderHandle* handle,
    uint8_t* const* d_dsts,
    size_t num_dsts);
extern optc::fast_boot::FastBootStats overlapped_boot_wait_streaming(
    OverlappedBootLoaderHandle* handle);
#endif

// ============================================================================
// K8V8 Flash-MQA Prefill L1 Parity Test Helpers (`nemochonk_ops_kernels.cu`)
// ============================================================================
extern void launch_n8_nope_mqa_prefill_k8v8_parity_ab(
    const __half* Q,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk, __half* out,
    int T, int Hq, float scale, bool use_fast, cudaStream_t stream);

extern void launch_n8_cold_kv_v2_prefill_k8v8_parity_ab(
    const __half* Q,
    const uint8_t* d_hot_kv, const float* d_hot_sc,
    const int32_t* d_blk_to_slot, int max_blocks,
    const int32_t* pos_ids, const int32_t* sparse_idx,
    int topk, __half* out,
    int T, int Hq, float scale, bool use_fast, cudaStream_t stream);

// ============================================================================
// Zero-Tax Inline FP16 Rank-1 Steering (`nemochonk_gemm_kernels.cu`)
// ============================================================================
extern void launch_nemo_rank1_add_f16_inplace(
    const __half*  x_in,
    __half*        out_io,
    const float*   a_vec,
    const float*   b_vec,
    const float*   d_row_scales,
    const float*   d_scalar_scale,
    float          host_scale,
    int            num_tokens,
    int            K,
    int            N,
    int64_t        x_row_stride,
    int64_t        out_row_stride,
    int64_t        out_col_offset,
    cudaStream_t   stream = nullptr,
    const int32_t* d_active_T = nullptr);

} // namespace optc::nemo_launch
