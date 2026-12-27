// NemoChonk-Nano-95B-A7B EXL3 GEMM + DFlash-2 Drafter + NVFP4 Dense Kernel TU (`sm_120a`, `-rdc=false`)
// Disjoint from `nemochonk_ops_kernels.cu` — includes ONLY `nemochonk_launchers.hpp` +
// `exl3_mul1_gemm.cuh` + `dflash2_drafter.cuh` + `nvfp4_dense_gemm.cuh` (ZERO `nemochonk_ops.cuh`).

#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif

#include "nemochonk_launchers.hpp"

#include "dflash2_drafter.cuh"
#include "exl3_mul1_gemm.cuh"
#include "nvfp4_dense_gemm.cuh"

#include <cstddef>
#include <cstring>

namespace optc::nemo_launch {

// ============================================================================
// Compile-time ABI verification against kernels/*.cuh definitions
// ============================================================================
static_assert(kDFlash2MaxBlockSize == kernels::kDFlash2MaxBlockSize, "kDFlash2MaxBlockSize mismatch");
static_assert(kDFlash2MaxLayers    == kernels::kDFlash2MaxLayers,    "kDFlash2MaxLayers mismatch");
static_assert(kDFlash2MaxTopK32    == kernels::kDFlash2MaxTopK32,    "kDFlash2MaxTopK32 mismatch");
static_assert(kDFlash2TopKBlocks   == kernels::kDFlash2TopKBlocks,   "kDFlash2TopKBlocks mismatch");

static_assert(static_cast<int>(Exl3Epilogue::NONE)          == static_cast<int>(kernels::exl3::Exl3Epilogue::NONE));
static_assert(static_cast<int>(Exl3Epilogue::CLAMPED_RELU2) == static_cast<int>(kernels::exl3::Exl3Epilogue::CLAMPED_RELU2));
static_assert(static_cast<int>(PrefillMode::AUTO)           == static_cast<int>(kernels::exl3::PrefillMode::AUTO));
static_assert(static_cast<int>(PrefillMode::INT8_TC)        == static_cast<int>(kernels::exl3::PrefillMode::INT8_TC));
static_assert(static_cast<int>(PrefillMode::FP16_TC)        == static_cast<int>(kernels::exl3::PrefillMode::FP16_TC));

static_assert(sizeof(Exl3ExpertWeights) == sizeof(kernels::exl3::Exl3ExpertWeights), "Exl3ExpertWeights size mismatch");
static_assert(alignof(Exl3ExpertWeights) == alignof(kernels::exl3::Exl3ExpertWeights), "Exl3ExpertWeights align mismatch");
static_assert(sizeof(Exl3MoeCsrDesc) == sizeof(kernels::exl3::Exl3MoeCsrDesc), "Exl3MoeCsrDesc size mismatch");
static_assert(alignof(Exl3MoeCsrDesc) == alignof(kernels::exl3::Exl3MoeCsrDesc), "Exl3MoeCsrDesc align mismatch");
static_assert(sizeof(Exl3BatchedProjItemHalf) == sizeof(kernels::exl3::Exl3BatchedProjItem<__half>), "Exl3BatchedProjItem size mismatch");
static_assert(alignof(Exl3BatchedProjItemHalf) == alignof(kernels::exl3::Exl3BatchedProjItem<__half>), "Exl3BatchedProjItem align mismatch");

static_assert(sizeof(DFlash2TreePlanDevice) == sizeof(kernels::DFlash2TreePlanDevice), "DFlash2TreePlanDevice size mismatch");
static_assert(alignof(DFlash2TreePlanDevice) == alignof(kernels::DFlash2TreePlanDevice), "DFlash2TreePlanDevice align mismatch");
static_assert(offsetof(DFlash2TreePlanDevice, size)          == offsetof(kernels::DFlash2TreePlanDevice, size));
static_assert(offsetof(DFlash2TreePlanDevice, num_forks)     == offsetof(kernels::DFlash2TreePlanDevice, num_forks));
static_assert(offsetof(DFlash2TreePlanDevice, token_ids)     == offsetof(kernels::DFlash2TreePlanDevice, token_ids));
static_assert(offsetof(DFlash2TreePlanDevice, parent_idx)    == offsetof(kernels::DFlash2TreePlanDevice, parent_idx));
static_assert(offsetof(DFlash2TreePlanDevice, depth)         == offsetof(kernels::DFlash2TreePlanDevice, depth));
static_assert(offsetof(DFlash2TreePlanDevice, abs_pos)       == offsetof(kernels::DFlash2TreePlanDevice, abs_pos));
static_assert(offsetof(DFlash2TreePlanDevice, kv_slot)       == offsetof(kernels::DFlash2TreePlanDevice, kv_slot));
static_assert(offsetof(DFlash2TreePlanDevice, ancestor_mask) == offsetof(kernels::DFlash2TreePlanDevice, ancestor_mask));
static_assert(offsetof(DFlash2TreePlanDevice, conv_tap)      == offsetof(kernels::DFlash2TreePlanDevice, conv_tap));
static_assert(offsetof(DFlash2TreePlanDevice, child_offsets) == offsetof(kernels::DFlash2TreePlanDevice, child_offsets));
static_assert(offsetof(DFlash2TreePlanDevice, children)      == offsetof(kernels::DFlash2TreePlanDevice, children));
static_assert(offsetof(DFlash2TreePlanDevice, dfs_order)     == offsetof(kernels::DFlash2TreePlanDevice, dfs_order));
static_assert(offsetof(DFlash2TreePlanDevice, dfs_load_slot) == offsetof(kernels::DFlash2TreePlanDevice, dfs_load_slot));
static_assert(offsetof(DFlash2TreePlanDevice, dfs_save_slot) == offsetof(kernels::DFlash2TreePlanDevice, dfs_save_slot));

static_assert(sizeof(DFlash2Nvfp4KvSliceBatchDesc) == sizeof(kernels::DFlash2Nvfp4KvSliceBatchDesc), "DFlash2Nvfp4KvSliceBatchDesc size mismatch");
static_assert(alignof(DFlash2Nvfp4KvSliceBatchDesc) == alignof(kernels::DFlash2Nvfp4KvSliceBatchDesc), "DFlash2Nvfp4KvSliceBatchDesc align mismatch");
static_assert(sizeof(DFlash2CtxKvRingBatchDesc) == sizeof(kernels::DFlash2CtxKvRingBatchDesc), "DFlash2CtxKvRingBatchDesc size mismatch");
static_assert(alignof(DFlash2CtxKvRingBatchDesc) == alignof(kernels::DFlash2CtxKvRingBatchDesc), "DFlash2CtxKvRingBatchDesc align mismatch");
static_assert(sizeof(DFlash2IngestTreeDesc) == sizeof(kernels::DFlash2IngestTreeDesc), "DFlash2IngestTreeDesc size mismatch");
static_assert(alignof(DFlash2IngestTreeDesc) == alignof(kernels::DFlash2IngestTreeDesc), "DFlash2IngestTreeDesc align mismatch");

namespace {

inline kernels::exl3::Exl3Epilogue to_exl3_epilogue(Exl3Epilogue e) noexcept {
    return static_cast<kernels::exl3::Exl3Epilogue>(static_cast<int>(e));
}

inline kernels::exl3::PrefillMode to_exl3_prefill_mode(PrefillMode m) noexcept {
    return static_cast<kernels::exl3::PrefillMode>(static_cast<int>(m));
}

inline kernels::exl3::Exl3ExpertWeights to_exl3_expert_weights(const Exl3ExpertWeights& w) noexcept {
    kernels::exl3::Exl3ExpertWeights out{};
    out.trellis_base              = w.trellis_base;
    out.trellis_expert_stride_u16 = w.trellis_expert_stride_u16;
    out.suh_base                  = w.suh_base;
    out.svh_base                  = w.svh_base;
    out.trellis_ptrs              = w.trellis_ptrs;
    out.suh_ptrs                  = w.suh_ptrs;
    out.svh_ptrs                  = w.svh_ptrs;
    return out;
}

inline kernels::exl3::Exl3MoeCsrDesc to_exl3_moe_csr(const Exl3MoeCsrDesc& c) noexcept {
    kernels::exl3::Exl3MoeCsrDesc out{};
    out.d_u_active  = c.d_u_active;
    out.active_exp  = c.active_exp;
    out.tok_offsets = c.tok_offsets;
    out.tok_ids     = c.tok_ids;
    out.out_row_ids = c.out_row_ids;
    out.max_active  = c.max_active;
    return out;
}

inline kernels::DFlash2Nvfp4KvSliceBatchDesc to_dflash2_kv_slice_desc(
    const DFlash2Nvfp4KvSliceBatchDesc& d
) noexcept {
    kernels::DFlash2Nvfp4KvSliceBatchDesc out{};
    std::memcpy(&out, &d, sizeof(out));
    return out;
}

inline kernels::DFlash2CtxKvRingBatchDesc to_dflash2_ctx_kv_ring_desc(
    const DFlash2CtxKvRingBatchDesc& d
) noexcept {
    kernels::DFlash2CtxKvRingBatchDesc out{};
    std::memcpy(&out, &d, sizeof(out));
    return out;
}

inline kernels::DFlash2IngestTreeDesc to_dflash2_ingest_tree_desc(
    const DFlash2IngestTreeDesc& d
) noexcept {
    kernels::DFlash2IngestTreeDesc out{};
    std::memcpy(&out, &d, sizeof(out));
    return out;
}

} // namespace

// ============================================================================
// EXL3 GEMM Launchers
// ============================================================================
cudaError_t exl3_mul1_gemm_f16_f16(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, bool force_decode_t64
) {
    const auto ep = to_exl3_epilogue(epilogue);
    if (force_decode_t64 && T <= 64) {
        return kernels::exl3::exl3_mul1_gemm_decode<__half, __half>(
            X, trellis, suh, svh, Y, T, K, N, bits_x2,
            workspace, workspace_bytes, stream, nullptr, false, ep, epilogue_param);
    }
    return kernels::exl3::exl3_mul1_gemm<__half, __half>(
        X, trellis, suh, svh, Y, T, K, N, bits_x2,
        workspace, workspace_bytes, stream, nullptr,
        kernels::exl3::PrefillMode::AUTO, ep, epilogue_param);
}

cudaError_t exl3_mul1_gemm_decode_f16_f32(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream
) {
    return kernels::exl3::exl3_mul1_gemm_decode<__half, float>(
        X, trellis, suh, svh, Y, T, K, N, bits_x2, workspace, workspace_bytes, stream);
}

cudaError_t exl3_mul1_gemm_decode_bf16_f32(
    const __nv_bfloat16* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int T, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream
) {
    return kernels::exl3::exl3_mul1_gemm_decode<__nv_bfloat16, float>(
        X, trellis, suh, svh, Y, T, K, N, bits_x2, workspace, workspace_bytes, stream);
}

cudaError_t exl3_mul1_gemm_batched_proj_f16(
    const __half* X, const Exl3BatchedProjItemHalf* projs, int num_projs,
    int T, int K, void* workspace, size_t workspace_bytes,
    cudaStream_t stream, PrefillMode prefill_mode
) {
    kernels::exl3::Exl3BatchedProjItem<__half> items[8];
    const int n_copy = (num_projs > 8) ? 8 : num_projs;
    for (int i = 0; i < n_copy; ++i) {
        items[i].trellis        = projs[i].trellis;
        items[i].suh            = projs[i].suh;
        items[i].svh            = projs[i].svh;
        items[i].bias           = projs[i].bias;
        items[i].Y              = projs[i].Y;
        items[i].N              = projs[i].N;
        items[i].bits_x2        = projs[i].bits_x2;
        items[i].epilogue       = to_exl3_epilogue(projs[i].epilogue);
        items[i].epilogue_param = projs[i].epilogue_param;
    }
    return kernels::exl3::exl3_mul1_gemm_batched_proj<__half, __half>(
        X, items, n_copy, T, K, workspace, workspace_bytes, stream, to_exl3_prefill_mode(prefill_mode));
}

cudaError_t exl3_mul1_moe_csr_gemm_f16(
    const __half* X, const Exl3ExpertWeights& weights, const Exl3MoeCsrDesc& csr,
    __half* Y, int max_slots, int K, int N, int bits_x2,
    void* workspace, size_t workspace_bytes, cudaStream_t stream,
    Exl3Epilogue epilogue, float epilogue_param, bool x_is_pre_rotated,
    const Exl3ExpertWeights* next_suh_weights, float* out_row_amax, const float* in_row_amax
) {
    const auto w_k   = to_exl3_expert_weights(weights);
    const auto csr_k = to_exl3_moe_csr(csr);
    kernels::exl3::Exl3ExpertWeights next_k{};
    const kernels::exl3::Exl3ExpertWeights* next_ptr = nullptr;
    if (next_suh_weights != nullptr) {
        next_k = to_exl3_expert_weights(*next_suh_weights);
        next_ptr = &next_k;
    }
    return kernels::exl3::exl3_mul1_moe_csr_gemm<__half, __half>(
        X, w_k, csr_k, Y, max_slots, K, N, bits_x2,
        workspace, workspace_bytes, stream,
        to_exl3_epilogue(epilogue), epilogue_param, x_is_pre_rotated,
        next_ptr, out_row_amax, in_row_amax);
}

cudaError_t exl3_moe_csr_input_had_f16(
    const __half* X, const Exl3ExpertWeights& weights, const Exl3MoeCsrDesc& csr,
    __half* X_had, int K, cudaStream_t stream
) {
    const auto w_k   = to_exl3_expert_weights(weights);
    const auto csr_k = to_exl3_moe_csr(csr);
    return kernels::exl3::exl3_moe_csr_input_had<__half>(X, w_k, csr_k, X_had, K, stream);
}

void exl3_set_moe_w2_prefill_mode(int mode) noexcept {
    kernels::exl3::dispatch_control().moe_w2_prefill_mode = mode;
}

// ============================================================================
// DFlash-2 Drafter + NVFP4 Dense Launchers
// ============================================================================
void launch_dflash2_nvfp4_linear(
    const __nv_bfloat16* X_bf16, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_linear(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream);
}

void launch_nvfp4_dense_linear(
    const __nv_bfloat16* X_bf16, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int N, int K, cudaStream_t stream, bool bf16_act_prefill
) {
    kernels::launch_nvfp4_dense_linear(
        X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, N, K, stream,
        nullptr, nullptr, nullptr, nullptr, bf16_act_prefill);
}

void launch_dflash2_bf16_linear_b16(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_bf16_linear_b16(X, W, Y, T, N, K, stream);
}

void launch_bf16_dense_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_bf16_dense_linear(X, W, Y, T, N, K, stream);
}

void launch_dflash2_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W_f32, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream
) {
    kernels::launch_dflash2_rmsnorm_bf16_f32w(X, W_f32, Y, T, H, eps, stream);
}

void launch_dflash2_nvfp4_batched_kv_slice(
    const __nv_bfloat16* X_bf16, const DFlash2Nvfp4KvSliceBatchDesc& desc,
    __nv_bfloat16* Y_all, int T, int N_kv, int K, cudaStream_t stream
) {
    const auto d_k = to_dflash2_kv_slice_desc(desc);
    kernels::launch_dflash2_nvfp4_batched_kv_slice(X_bf16, d_k, Y_all, T, N_kv, K, stream);
}

void launch_dflash2_ctx_kv_prep_ring_batched(
    const __nv_bfloat16* KV_ctx_all, const DFlash2CtxKvRingBatchDesc& desc,
    const int32_t* pos_ids, int T_ctx, int Hkv, float rope_theta, float eps,
    cudaStream_t stream
) {
    const auto d_k = to_dflash2_ctx_kv_ring_desc(desc);
    kernels::launch_dflash2_ctx_kv_prep_ring_batched(
        KV_ctx_all, d_k, pos_ids, T_ctx, Hkv, rope_theta, eps, stream);
}

void launch_dflash2_ctx_kv_prep_ring(
    const __nv_bfloat16* KV_ctx, const float* k_norm_w, const int32_t* pos_ids,
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    int T_ctx, int Hkv, int swa_window, float rope_theta, float eps,
    cudaStream_t stream, int ring_cap, bool apply_rope
) {
    kernels::launch_dflash2_ctx_kv_prep_ring(
        KV_ctx, k_norm_w, pos_ids, K_ring, V_ring,
        T_ctx, Hkv, swa_window, rope_theta, eps, stream, ring_cap, apply_rope);
}

void launch_dflash2_prepare_embed_norm0(
    const __nv_bfloat16* W_embed, const float* norm0_w,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    __nv_bfloat16* H_out, __nv_bfloat16* X_norm_out,
    int B, int H, int V, int32_t mask_token_id, float eps,
    cudaStream_t stream, int32_t* out_block_tok, int32_t* out_block_pos
) {
    kernels::launch_dflash2_prepare_embed_norm0(
        W_embed, norm0_w, d_anchor_tok, d_anchor_pos,
        H_out, X_norm_out, B, H, V, mask_token_id, eps,
        stream, out_block_tok, out_block_pos);
}

void launch_dflash2_grouped_conv_apply(
    const __nv_bfloat16* X, const __nv_bfloat16* base_kernel, const __nv_bfloat16* delta,
    __nv_bfloat16* Y, int B, int H, int conv_group_size, int side,
    cudaStream_t stream, int conv_kernel_size
) {
    kernels::launch_dflash2_grouped_conv_apply(
        X, base_kernel, delta, Y, B, H, conv_group_size, side, stream, conv_kernel_size);
}

void launch_dflash2_qkv_prep_block(
    const __nv_bfloat16* QKV_block, const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_anchor_pos,
    __nv_bfloat16* Q_out, __nv_bfloat16* K_out, __nv_bfloat16* V_out,
    int B, int Hq, int Hkv, float rope_theta, float eps,
    cudaStream_t stream, bool apply_rope
) {
    kernels::launch_dflash2_qkv_prep_block(
        QKV_block, q_norm_w, k_norm_w, d_anchor_pos,
        Q_out, K_out, V_out, B, Hq, Hkv, rope_theta, eps, stream, apply_rope);
}

void launch_dflash2_noncausal_swa_attn(
    const __nv_bfloat16* Q_block, const __nv_bfloat16* K_ctx_ring, const __nv_bfloat16* V_ctx_ring,
    const __nv_bfloat16* K_block, const __nv_bfloat16* V_block, __nv_bfloat16* Out,
    const int32_t* d_anchor_pos, int B, int Hq, int Hkv, int swa_window,
    cudaStream_t stream, int ring_cap
) {
    kernels::launch_dflash2_noncausal_swa_attn(
        Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, Out,
        d_anchor_pos, B, Hq, Hkv, swa_window, stream, ring_cap);
}

void launch_dflash2_conv_res_norm_bf16(
    const __nv_bfloat16* X_in, const __nv_bfloat16* base_kernel, const __nv_bfloat16* delta,
    __nv_bfloat16* H_res, const float* norm_w, __nv_bfloat16* X_norm_out,
    int B, int H, int conv_group_size, int side, float eps,
    cudaStream_t stream, int norm_row_offset, int conv_kernel_size
) {
    kernels::launch_dflash2_conv_res_norm_bf16(
        X_in, base_kernel, delta, H_res, norm_w, X_norm_out,
        B, H, conv_group_size, side, eps, stream, norm_row_offset, conv_kernel_size);
}

void launch_dflash2_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* X_bf16, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_bf16, int T, int I, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_gate_up_swiglu(X_bf16, W_q4, W_s1, W_s2, Y_bf16, T, I, K, stream);
}

void launch_swiglu_packed_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int I, cudaStream_t stream
) {
    kernels::launch_swiglu_packed_bf16(gate_up, out, T, I, stream);
}

int dflash2_tree_effective_steps(int S, int B_verify, int max_depth) noexcept {
    return kernels::dflash2_tree_effective_steps(S, B_verify, max_depth);
}

void launch_dflash2_nvfp4_draft_head_selector_tree(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* blk_val_scratch, int32_t* blk_idx_scratch, float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int H, int B_verify,
    int max_depth, int max_fanout, float tau_tree, float output_multiplier,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree, float* logits_fallback
) {
    kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
        H_in, W_q4, W_s1, W_s2,
        blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb,
        d_anchor_tok, d_anchor_pos,
        reinterpret_cast<kernels::DFlash2TreePlanDevice*>(out_plan),
        S, K_sel, R, V_draft, H, B_verify,
        max_depth, max_fanout, tau_tree, output_multiplier,
        stream, vocab_ids, V_global, out_block_toks, d_tau_tree, logits_fallback);
}

void launch_dflash2_candidate_selector_tree(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanDevice* out_plan,
    int S, int K_sel, int R, int V_draft, int B_verify,
    int max_depth, int max_fanout, float tau_tree,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree
) {
    kernels::launch_dflash2_candidate_selector_tree(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb,
        d_anchor_tok, d_anchor_pos,
        reinterpret_cast<kernels::DFlash2TreePlanDevice*>(out_plan),
        S, K_sel, R, V_draft, B_verify,
        max_depth, max_fanout, tau_tree,
        stream, vocab_ids, V_global, out_block_toks, d_tau_tree);
}

void launch_dflash2_nvfp4_draft_head_logits(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* Logits, int T, int V_draft, int H, float output_multiplier, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_draft_head_logits(
        H_in, W_q4, W_s1, W_s2, Logits, T, V_draft, H, output_multiplier, stream);
}

void launch_dflash2_candidate_selector_dev(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    const float* d_temperature, const uint64_t* d_seed, int32_t* out_block_toks,
    int S, int K_sel, int R, int V, cudaStream_t stream,
    const int32_t* vocab_ids, int V_global
) {
    kernels::launch_dflash2_candidate_selector_dev(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos,
        d_temperature, d_seed, out_block_toks,
        S, K_sel, R, V, stream, vocab_ids, V_global);
}

void launch_dflash2_candidate_selector(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, int32_t* out_block_toks,
    int S, int K_sel, int R, int V, float temperature, uint64_t seed,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global
) {
    kernels::launch_dflash2_candidate_selector(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos, out_block_toks,
        S, K_sel, R, V, temperature, seed, stream, vocab_ids, V_global);
}

void launch_dflash2_ingest_ctx_kv_tree(
    const DFlash2IngestTreeDesc& desc,
    const __nv_bfloat16* d_tap_buf, const int32_t* d_win_path,
    const int32_t* d_n_commit, const int32_t* d_pos_ref,
    __nv_bfloat16* d_tap_compact, __nv_bfloat16* d_ctx_proj, __nv_bfloat16* d_ctx_kv_all,
    int T_cap, bool pos_is_post_commit, cudaStream_t stream
) {
    const auto d_k = to_dflash2_ingest_tree_desc(desc);
    kernels::launch_dflash2_ingest_ctx_kv_tree(
        d_k, d_tap_buf, d_win_path, d_n_commit, d_pos_ref,
        d_tap_compact, d_ctx_proj, d_ctx_kv_all, T_cap, pos_is_post_commit, stream);
}

} // namespace optc::nemo_launch
