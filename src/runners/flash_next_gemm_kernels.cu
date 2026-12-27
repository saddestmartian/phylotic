// Flash-Next 125B EXL3 GEMM + DFlash-2 Drafter Kernel TU (`flash_next_gemm_kernels.cu`)
// Disjoint CUDA TU (`sm_120a`, `-rdc=false`, Windows `/MT`): includes ONLY
// `flash_next_launchers.hpp`, `exl3_mul1_gemm.cuh`, and `dflash2_drafter.cuh`.

#include "flash_next_launchers.hpp"

#include "exl3_mul1_gemm.cuh"
#include "dflash2_drafter.cuh"

#include <cstddef>

namespace optc::fn_launch {

// ============================================================================
// Compile-Time ABI Parity Checks for Mirrored DFlash-2 POD Structs
// ============================================================================
static_assert(kDFlash2MaxBlockSize == kernels::kDFlash2MaxBlockSize, "kDFlash2MaxBlockSize mismatch");
static_assert(kDFlash2MaxLayers == kernels::kDFlash2MaxLayers, "kDFlash2MaxLayers mismatch");

static_assert(sizeof(DFlash2TreePlanPod) == sizeof(kernels::DFlash2TreePlanDevice),
              "DFlash2TreePlanPod size mismatch");
static_assert(alignof(DFlash2TreePlanPod) == alignof(kernels::DFlash2TreePlanDevice),
              "DFlash2TreePlanPod align mismatch");
static_assert(offsetof(DFlash2TreePlanPod, size) == offsetof(kernels::DFlash2TreePlanDevice, size));
static_assert(offsetof(DFlash2TreePlanPod, num_forks) == offsetof(kernels::DFlash2TreePlanDevice, num_forks));
static_assert(offsetof(DFlash2TreePlanPod, token_ids) == offsetof(kernels::DFlash2TreePlanDevice, token_ids));
static_assert(offsetof(DFlash2TreePlanPod, parent_idx) == offsetof(kernels::DFlash2TreePlanDevice, parent_idx));
static_assert(offsetof(DFlash2TreePlanPod, depth) == offsetof(kernels::DFlash2TreePlanDevice, depth));
static_assert(offsetof(DFlash2TreePlanPod, abs_pos) == offsetof(kernels::DFlash2TreePlanDevice, abs_pos));
static_assert(offsetof(DFlash2TreePlanPod, kv_slot) == offsetof(kernels::DFlash2TreePlanDevice, kv_slot));
static_assert(offsetof(DFlash2TreePlanPod, ancestor_mask) == offsetof(kernels::DFlash2TreePlanDevice, ancestor_mask));
static_assert(offsetof(DFlash2TreePlanPod, conv_tap) == offsetof(kernels::DFlash2TreePlanDevice, conv_tap));
static_assert(offsetof(DFlash2TreePlanPod, child_offsets) == offsetof(kernels::DFlash2TreePlanDevice, child_offsets));
static_assert(offsetof(DFlash2TreePlanPod, children) == offsetof(kernels::DFlash2TreePlanDevice, children));
static_assert(offsetof(DFlash2TreePlanPod, dfs_order) == offsetof(kernels::DFlash2TreePlanDevice, dfs_order));
static_assert(offsetof(DFlash2TreePlanPod, dfs_load_slot) == offsetof(kernels::DFlash2TreePlanDevice, dfs_load_slot));
static_assert(offsetof(DFlash2TreePlanPod, dfs_save_slot) == offsetof(kernels::DFlash2TreePlanDevice, dfs_save_slot));

static_assert(sizeof(DFlash2Nvfp4KvSliceBatchPod) == sizeof(kernels::DFlash2Nvfp4KvSliceBatchDesc),
              "DFlash2Nvfp4KvSliceBatchPod size mismatch");
static_assert(alignof(DFlash2Nvfp4KvSliceBatchPod) == alignof(kernels::DFlash2Nvfp4KvSliceBatchDesc),
              "DFlash2Nvfp4KvSliceBatchPod align mismatch");
static_assert(offsetof(DFlash2Nvfp4KvSliceBatchPod, W_q4) == offsetof(kernels::DFlash2Nvfp4KvSliceBatchDesc, W_q4));
static_assert(offsetof(DFlash2Nvfp4KvSliceBatchPod, W_s1) == offsetof(kernels::DFlash2Nvfp4KvSliceBatchDesc, W_s1));
static_assert(offsetof(DFlash2Nvfp4KvSliceBatchPod, W_s2) == offsetof(kernels::DFlash2Nvfp4KvSliceBatchDesc, W_s2));

static_assert(sizeof(DFlash2CtxKvRingBatchPod) == sizeof(kernels::DFlash2CtxKvRingBatchDesc),
              "DFlash2CtxKvRingBatchPod size mismatch");
static_assert(alignof(DFlash2CtxKvRingBatchPod) == alignof(kernels::DFlash2CtxKvRingBatchDesc),
              "DFlash2CtxKvRingBatchPod align mismatch");
static_assert(offsetof(DFlash2CtxKvRingBatchPod, k_norm_w) == offsetof(kernels::DFlash2CtxKvRingBatchDesc, k_norm_w));
static_assert(offsetof(DFlash2CtxKvRingBatchPod, K_ring) == offsetof(kernels::DFlash2CtxKvRingBatchDesc, K_ring));
static_assert(offsetof(DFlash2CtxKvRingBatchPod, V_ring) == offsetof(kernels::DFlash2CtxKvRingBatchDesc, V_ring));
static_assert(offsetof(DFlash2CtxKvRingBatchPod, rcap) == offsetof(kernels::DFlash2CtxKvRingBatchDesc, rcap));
static_assert(offsetof(DFlash2CtxKvRingBatchPod, apply_rope) == offsetof(kernels::DFlash2CtxKvRingBatchDesc, apply_rope));

static_assert(sizeof(DFlash2IngestTreePod) == sizeof(kernels::DFlash2IngestTreeDesc),
              "DFlash2IngestTreePod size mismatch");
static_assert(alignof(DFlash2IngestTreePod) == alignof(kernels::DFlash2IngestTreeDesc),
              "DFlash2IngestTreePod align mismatch");
static_assert(offsetof(DFlash2IngestTreePod, fc_q4) == offsetof(kernels::DFlash2IngestTreeDesc, fc_q4));
static_assert(offsetof(DFlash2IngestTreePod, kv_nvfp4) == offsetof(kernels::DFlash2IngestTreeDesc, kv_nvfp4));
static_assert(offsetof(DFlash2IngestTreePod, kv_bf16) == offsetof(kernels::DFlash2IngestTreeDesc, kv_bf16));
static_assert(offsetof(DFlash2IngestTreePod, rings) == offsetof(kernels::DFlash2IngestTreeDesc, rings));

namespace {

// DFlash-2 Helper: Fill `[anchor_tok, mask_tok x (B-1)]` into `d_draft_in_tok_`
static __global__ __launch_bounds__(32)
void fn_dflash2_fill_block_toks_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    int32_t*       __restrict__ out_toks,
    int B, int32_t mask_tok
) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < B) {
        out_toks[i] = (i == 0) ? *d_anchor_tok : mask_tok;
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
// Tree-DFlash2 SPEC_WHILE Verify + Clamp + Publish Epilogue (supports Phase-Rotated `if_draft_handle` + Split Root PLE!)
static __global__ __launch_bounds__(32)
void fn_tree_spec_while_epilogue_kernel(
    const int32_t*                        __restrict__ d_out_tok,      // [B_verify]
    const kernels::DFlash2TreePlanDevice* __restrict__ plan,
    int32_t*                              __restrict__ d_win_path,     // [B_verify]
    int32_t*                              __restrict__ d_n_commit,     // scalar
    int32_t*                              __restrict__ d_pre_anchor,   // scalar
    int32_t*                              __restrict__ d_anchor_tok,
    int32_t*                              __restrict__ d_anchor_pos,
    PleHistDevice*                        __restrict__ d_ple_hist,
    PleServiceMappedIO*                   __restrict__ d_ple_io_split_root,
    SpecWhileControlDevice*               __restrict__ d_ctrl,
    SpecWhileMappedIO*                    __restrict__ d_io,
    cudaGraphConditionalHandle                         while_handle,
    bool                                               is_while,
    cudaGraphConditionalHandle                         if_draft_handle,
    bool                                               use_if_draft
) {
    if (threadIdx.x != 0) return;
    const int B = plan->size;
    const int rem_emit = max(1, d_ctrl->max_emit_tokens - d_ctrl->emitted_tokens);
    const int max_take = min(B, rem_emit);
    const int pre_pos  = *d_anchor_pos;
    *d_pre_anchor      = pre_pos;

    int cur_u = 0;
    int n_commit = 0;
    bool hit_eos = false;
    int32_t last_pred = d_out_tok[0];

    for (int step = 0; step < max_take; ++step) {
        d_win_path[n_commit] = cur_u;
        const int32_t pt = d_out_tok[cur_u];
        last_pred = pt;
        n_commit += 1;

        bool is_e = false;
        for (int e = 0; e < d_ctrl->num_eos; ++e) {
            if (pt == d_ctrl->eos_ids[e]) { is_e = true; break; }
        }
        if (is_e) { hit_eos = true; break; }
        if (n_commit >= max_take) break;

        // Walk CSR children of `cur_u` looking for match `plan->token_ids[child] == pt`
        const int c_beg = plan->child_offsets[cur_u];
        const int c_end = plan->child_offsets[cur_u + 1];
        int next_u = -1;
        for (int ci = c_beg; ci < c_end; ++ci) {
            const int child = plan->children[ci];
            if (plan->token_ids[child] == pt) {
                next_u = child;
                break;
            }
        }
        if (next_u < 0) break;
        cur_u = next_u;
    }

    const int accepted = n_commit - 1;
    const int next_pos = pre_pos + n_commit;

    // Advance device PLE history over winning tree nodes `plan->token_ids[win_path[k]]`
    for (int k = 0; k < n_commit; ++k) {
        const int32_t fed = plan->token_ids[d_win_path[k]];
        d_ple_hist->prev2 = d_ple_hist->prev1;
        d_ple_hist->prev1 = fed;
    }

    *d_n_commit             = n_commit;
    d_ctrl->last_accepted   = accepted;
    d_ctrl->last_n_commit   = n_commit;
    d_ctrl->emitted_tokens += n_commit;
    d_ctrl->next_anchor_tok = last_pred;
    d_ctrl->next_anchor_pos = next_pos;
    *d_anchor_tok           = last_pred;
    *d_anchor_pos           = next_pos;

    const uint32_t rnd = d_ctrl->rounds_executed;
    d_ctrl->rounds_executed = rnd + 1u;

    if (rnd < kSpecWhileMaxRnd) {
        SpecWhileRoundRecord& rec = d_io->rounds[rnd];
        rec.accepted_draft = accepted;
        for (int k = 0; k < n_commit; ++k) {
            const int u = d_win_path[k];
            rec.draft_tok[k] = plan->token_ids[u];
            rec.pred_tok[k]  = d_out_tok[u];
        }
        d_io->rounds_executed = rnd + 1u;
        d_io->next_anchor_tok = last_pred;
        d_io->next_anchor_pos = next_pos;
        __threadfence_system();
        rec.n_commit_ready    = n_commit;
    }

    if (is_while) {
        bool stop = hit_eos ||
                    (rnd + 1u >= d_ctrl->max_rounds) ||
                    (d_ctrl->emitted_tokens >= d_ctrl->max_emit_tokens) ||
                    (next_pos + d_ctrl->B + 2 > d_ctrl->max_ctx);
        if (!stop) {
            int32_t cancel = 0;
            asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
                         : "=r"(cancel)
                         : "l"(const_cast<int32_t*>(reinterpret_cast<volatile int32_t*>(&d_io->host_cancel)))
                         : "memory");
            if (cancel != 0) stop = true;
        }
        if (!stop && d_ple_io_split_root != nullptr) {
            const uint32_t next_rseq = d_ple_hist->root_req_seq + 1u;
            d_ple_hist->root_req_seq = next_rseq;
            d_ple_io_split_root->root_tok        = last_pred;
            d_ple_io_split_root->root_hist_prev1 = d_ple_hist->prev1;
            d_ple_io_split_root->root_hist_prev2 = d_ple_hist->prev2;
            __threadfence_system();
            uint32_t* rseq_raw = const_cast<uint32_t*>(&d_ple_io_split_root->root_req_seq);
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(rseq_raw), "r"(next_rseq) : "memory");
        }
        const unsigned int keep = stop ? 0u : 1u;
        cudaGraphSetConditional(while_handle, keep);
        if (use_if_draft) {
            cudaGraphSetConditional(if_draft_handle, keep);
        }
    }
}
#endif

static inline kernels::exl3::Exl3ExpertWeights to_exl3_ew(const Exl3ExpertWeightsPod& p) noexcept {
    kernels::exl3::Exl3ExpertWeights ew{};
    ew.trellis_base              = p.trellis_base;
    ew.trellis_expert_stride_u16 = p.trellis_expert_stride_u16;
    ew.suh_base                  = p.suh_base;
    ew.svh_base                  = p.svh_base;
    ew.trellis_ptrs              = p.trellis_ptrs;
    ew.suh_ptrs                  = p.suh_ptrs;
    ew.svh_ptrs                  = p.svh_ptrs;
    return ew;
}

static inline kernels::exl3::Exl3MoeCsrDesc to_exl3_csr(const Exl3MoeCsrDescPod& p) noexcept {
    kernels::exl3::Exl3MoeCsrDesc csr{};
    csr.d_u_active  = p.d_u_active;
    csr.active_exp  = p.active_exp;
    csr.tok_offsets = p.tok_offsets;
    csr.tok_ids     = p.tok_ids;
    csr.out_row_ids = p.out_row_ids;
    csr.max_active  = p.max_active;
    return csr;
}

} // namespace

// ============================================================================
// EXL3 GEMM Launchers
// ============================================================================
cudaError_t exl3_gemm_f16_f16(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream
) {
    return kernels::exl3::exl3_mul1_gemm<__half, __half>(
        X, trellis, suh, svh, Y, M, K, N, bits_x2, ws, ws_bytes, stream);
}

cudaError_t exl3_gemm_bf16_f16(
    const __nv_bfloat16* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    __half* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream
) {
    return kernels::exl3::exl3_mul1_gemm<__nv_bfloat16, __half>(
        X, trellis, suh, svh, Y, M, K, N, bits_x2, ws, ws_bytes, stream);
}

cudaError_t exl3_gemm_batched_f16_f16(
    const __half* X, const Exl3BatchedProjItemPod* items, int n_items,
    int M, int K, void* ws, size_t ws_bytes, cudaStream_t stream
) {
    if (n_items <= 0 || n_items > 8) return cudaErrorInvalidValue;
    kernels::exl3::Exl3BatchedProjItem<__half> local[8];
    for (int i = 0; i < n_items; ++i) {
        local[i] = {items[i].trellis, items[i].suh, items[i].svh, items[i].bias,
                    items[i].Y, items[i].N, items[i].bits_x2};
    }
    return kernels::exl3::exl3_mul1_gemm_batched_proj<__half, __half>(
        X, local, n_items, M, K, ws, ws_bytes, stream);
}

cudaError_t exl3_gemm_decode_f16_f32(
    const __half* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream
) {
    return kernels::exl3::exl3_mul1_gemm_decode<__half, float>(
        X, trellis, suh, svh, Y, M, K, N, bits_x2, ws, ws_bytes, stream);
}

cudaError_t exl3_gemm_decode_bf16_f32(
    const __nv_bfloat16* X, const uint16_t* trellis, const __half* suh, const __half* svh,
    float* Y, int M, int K, int N, int bits_x2, void* ws, size_t ws_bytes, cudaStream_t stream
) {
    return kernels::exl3::exl3_mul1_gemm_decode<__nv_bfloat16, float>(
        X, trellis, suh, svh, Y, M, K, N, bits_x2, ws, ws_bytes, stream);
}

cudaError_t exl3_moe_csr_gate_up_swiglu_f16(
    const __half* X, const Exl3ExpertWeightsPod& ew_gate, const Exl3ExpertWeightsPod& ew_up,
    const Exl3MoeCsrDescPod& csr, __half* Y_act, int max_slots, int K, int I, int bits_x2,
    void* ws, size_t ws_bytes, cudaStream_t stream,
    const Exl3ExpertWeightsPod* ew_down_next, float* out_row_amax
) {
    const auto g = to_exl3_ew(ew_gate);
    const auto u = to_exl3_ew(ew_up);
    const auto c = to_exl3_csr(csr);
    kernels::exl3::Exl3ExpertWeights dn{};
    if (ew_down_next != nullptr) dn = to_exl3_ew(*ew_down_next);
    return kernels::exl3::exl3_mul1_moe_csr_gate_up_swiglu<__half, __half>(
        X, g, u, c, Y_act, max_slots, K, I, bits_x2, ws, ws_bytes, stream,
        ew_down_next != nullptr ? &dn : nullptr, out_row_amax);
}

cudaError_t exl3_moe_csr_gemm_f16(
    const __half* X, const Exl3ExpertWeightsPod& ew, const Exl3MoeCsrDescPod& csr,
    __half* Y, int max_slots, int K, int N, int bits_x2,
    void* ws, size_t ws_bytes, cudaStream_t stream,
    bool x_is_pre_rotated, const float* in_row_amax
) {
    const auto w = to_exl3_ew(ew);
    const auto c = to_exl3_csr(csr);
    return kernels::exl3::exl3_mul1_moe_csr_gemm<__half, __half>(
        X, w, c, Y, max_slots, K, N, bits_x2, ws, ws_bytes, stream,
        kernels::exl3::Exl3Epilogue::NONE, 16.0f, x_is_pre_rotated,
        nullptr, nullptr, in_row_amax);
}

// ============================================================================
// DFlash-2 Drafter Launchers
// ============================================================================
int dflash2_tree_effective_steps(int S, int B_verify, int max_depth) noexcept {
    return kernels::dflash2_tree_effective_steps(S, B_verify, max_depth);
}

void dflash2_fill_block_toks(
    const int32_t* d_anchor_tok, int32_t* out_toks, int B, int32_t mask_tok, cudaStream_t stream
) {
    fn_dflash2_fill_block_toks_kernel<<<1, 32, 0, stream>>>(d_anchor_tok, out_toks, B, mask_tok);
}

void dflash2_nvfp4_linear(
    const __nv_bfloat16* X, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y, int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_linear(X, W_q4, W_s1, W_s2, Y, T, N, K, stream);
}

void dflash2_nvfp4_dense_linear_bf16(
    const __nv_bfloat16* X, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y, int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_nvfp4_dense_linear(
        X, W_q4, W_s1, W_s2, Y, T, N, K, stream,
        nullptr, nullptr, nullptr, nullptr, /*bf16_act_prefill=*/true);
}

void dflash2_bf16_linear_b16(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_bf16_linear_b16(X, W, Y, T, N, K, stream);
}

void dflash2_bf16_dense_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
    int T, int N, int K, cudaStream_t stream
) {
    kernels::launch_bf16_dense_linear(X, W, Y, T, N, K, stream);
}

void dflash2_rmsnorm_bf16_f32w(
    const __nv_bfloat16* X, const float* W, __nv_bfloat16* Y,
    int T, int H, float eps, cudaStream_t stream
) {
    kernels::launch_dflash2_rmsnorm_bf16_f32w(X, W, Y, T, H, eps, stream);
}

void dflash2_nvfp4_batched_kv_slice(
    const __nv_bfloat16* X, const DFlash2Nvfp4KvSliceBatchPod& desc,
    __nv_bfloat16* Y_all, int T, int N_kv, int K, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_batched_kv_slice(
        X, *reinterpret_cast<const kernels::DFlash2Nvfp4KvSliceBatchDesc*>(&desc),
        Y_all, T, N_kv, K, stream);
}

void dflash2_ctx_kv_prep_ring_batched(
    const __nv_bfloat16* KV_all, const DFlash2CtxKvRingBatchPod& desc, const int32_t* pos_ids,
    int T, int Hkv, float rope_theta, float eps, cudaStream_t stream
) {
    kernels::launch_dflash2_ctx_kv_prep_ring_batched(
        KV_all, *reinterpret_cast<const kernels::DFlash2CtxKvRingBatchDesc*>(&desc),
        pos_ids, T, Hkv, rope_theta, eps, stream);
}

void dflash2_ctx_kv_prep_ring(
    const __nv_bfloat16* KV_ctx, const float* k_norm_w, const int32_t* pos_ids,
    __nv_bfloat16* K_ring, __nv_bfloat16* V_ring,
    int T, int Hkv, int window, float rope_theta, float eps,
    cudaStream_t stream, int ring_cap, bool apply_rope
) {
    kernels::launch_dflash2_ctx_kv_prep_ring(
        KV_ctx, k_norm_w, pos_ids, K_ring, V_ring,
        T, Hkv, window, rope_theta, eps, stream, ring_cap, apply_rope);
}

void dflash2_ingest_ctx_kv_tree(
    const DFlash2IngestTreePod& desc, const __nv_bfloat16* d_tap_buf,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_pos_ref,
    __nv_bfloat16* d_tap_compact, __nv_bfloat16* d_ctx_proj, __nv_bfloat16* d_ctx_kv_all,
    int T_cap, bool pos_is_post_commit, cudaStream_t stream
) {
    kernels::launch_dflash2_ingest_ctx_kv_tree(
        *reinterpret_cast<const kernels::DFlash2IngestTreeDesc*>(&desc),
        d_tap_buf, d_win_path, d_n_commit, d_pos_ref,
        d_tap_compact, d_ctx_proj, d_ctx_kv_all, T_cap, pos_is_post_commit, stream);
}

void dflash2_grouped_conv_apply(
    const __nv_bfloat16* X, const __nv_bfloat16* base_k, const __nv_bfloat16* delta_k,
    __nv_bfloat16* Y, int B, int H, int group_size, int side, cudaStream_t stream, int K_conv
) {
    kernels::launch_dflash2_grouped_conv_apply(X, base_k, delta_k, Y, B, H, group_size, side, stream, K_conv);
}

void dflash2_qkv_prep_block(
    const __nv_bfloat16* QKV, const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_anchor_pos, __nv_bfloat16* Q_out, __nv_bfloat16* K_out, __nv_bfloat16* V_out,
    int B, int Hq, int Hkv, float rope_theta, float eps, cudaStream_t stream, bool apply_rope
) {
    kernels::launch_dflash2_qkv_prep_block(
        QKV, q_norm_w, k_norm_w, d_anchor_pos, Q_out, K_out, V_out,
        B, Hq, Hkv, rope_theta, eps, stream, apply_rope);
}

void dflash2_noncausal_swa_attn(
    const __nv_bfloat16* Q, const __nv_bfloat16* K_ring, const __nv_bfloat16* V_ring,
    const __nv_bfloat16* K_blk, const __nv_bfloat16* V_blk, __nv_bfloat16* Y_out,
    const int32_t* d_anchor_pos, int B, int Hq, int Hkv, int window,
    cudaStream_t stream, int ring_cap
) {
    kernels::launch_dflash2_noncausal_swa_attn(
        Q, K_ring, V_ring, K_blk, V_blk, Y_out, d_anchor_pos, B, Hq, Hkv, window, stream, ring_cap);
}

void dflash2_conv_res_norm_bf16(
    const __nv_bfloat16* X_sub, const __nv_bfloat16* base_k, const __nv_bfloat16* delta_k,
    __nv_bfloat16* H_res, const float* next_norm_w, __nv_bfloat16* norm_out,
    int B, int H, int group_size, int side, float eps,
    cudaStream_t stream, int norm_row_offset, int K_conv
) {
    kernels::launch_dflash2_conv_res_norm_bf16(
        X_sub, base_k, delta_k, H_res, next_norm_w, norm_out,
        B, H, group_size, side, eps, stream, norm_row_offset, K_conv);
}

void dflash2_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* X, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    __nv_bfloat16* Y_act, int B, int I, int H, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_gate_up_swiglu(X, W_q4, W_s1, W_s2, Y_act, B, I, H, stream);
}

void dflash2_swiglu_packed_bf16(
    const __nv_bfloat16* GU, __nv_bfloat16* Y_act, int B, int I, cudaStream_t stream
) {
    kernels::launch_swiglu_packed_bf16(GU, Y_act, B, I, stream);
}

void dflash2_nvfp4_draft_head_selector_tree(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* blk_val_scratch, int32_t* blk_idx_scratch, float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanPod* out_plan,
    int S, int K_sel, int R, int V_draft, int H, int B_verify,
    int max_depth, int max_fanout, float tau_tree, float output_multiplier,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree, float* logits_fallback
) {
    kernels::launch_dflash2_nvfp4_draft_head_selector_tree(
        H_in, W_q4, W_s1, W_s2, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos,
        reinterpret_cast<kernels::DFlash2TreePlanDevice*>(out_plan),
        S, K_sel, R, V_draft, H, B_verify, max_depth, max_fanout, tau_tree,
        output_multiplier, stream, vocab_ids, V_global, out_block_toks, d_tau_tree, logits_fallback);
}

void dflash2_candidate_selector_tree(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, DFlash2TreePlanPod* out_plan,
    int S, int K_sel, int R, int V_draft, int B_verify,
    int max_depth, int max_fanout, float tau_tree,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global,
    int32_t* out_block_toks, const float* d_tau_tree
) {
    kernels::launch_dflash2_candidate_selector_tree(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos,
        reinterpret_cast<kernels::DFlash2TreePlanDevice*>(out_plan),
        S, K_sel, R, V_draft, B_verify, max_depth, max_fanout, tau_tree,
        stream, vocab_ids, V_global, out_block_toks, d_tau_tree);
}

void dflash2_nvfp4_draft_head_logits(
    const __nv_bfloat16* H_in, const uint64_t* W_q4, const uint8_t* W_s1, const float* W_s2,
    float* logits, int S, int V_draft, int H, float output_multiplier, cudaStream_t stream
) {
    kernels::launch_dflash2_nvfp4_draft_head_logits(
        H_in, W_q4, W_s1, W_s2, logits, S, V_draft, H, output_multiplier, stream);
}

void dflash2_candidate_selector_dev(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos,
    const float* d_temp, const uint64_t* d_seed, int32_t* out_toks,
    int S, int K_sel, int R, int V_draft,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global
) {
    kernels::launch_dflash2_candidate_selector_dev(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos, d_temp, d_seed, out_toks,
        S, K_sel, R, V_draft, stream, vocab_ids, V_global);
}

void dflash2_candidate_selector(
    const float* U_logits, float* blk_val_scratch, int32_t* blk_idx_scratch,
    float* cand_unary, int32_t* cand_ids,
    const __nv_bfloat16* Z_proj, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* d_anchor_tok, const int32_t* d_anchor_pos, int32_t* out_toks,
    int S, int K_sel, int R, int V_draft, float temperature, uint64_t seed,
    cudaStream_t stream, const int32_t* vocab_ids, int V_global
) {
    kernels::launch_dflash2_candidate_selector(
        U_logits, blk_val_scratch, blk_idx_scratch, cand_unary, cand_ids,
        Z_proj, pred_cb, succ_cb, d_anchor_tok, d_anchor_pos, out_toks,
        S, K_sel, R, V_draft, temperature, seed, stream, vocab_ids, V_global);
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
void tree_spec_while_epilogue(
    const int32_t* d_out_tok, const DFlash2TreePlanPod* plan,
    int32_t* d_win_path, int32_t* d_n_commit, int32_t* d_pre_anchor,
    int32_t* d_anchor_tok, int32_t* d_anchor_pos,
    PleHistDevice* d_ple_hist, PleServiceMappedIO* d_ple_io_split_root,
    SpecWhileControlDevice* d_ctrl, SpecWhileMappedIO* d_io,
    cudaGraphConditionalHandle while_handle, bool is_while,
    cudaGraphConditionalHandle if_draft_handle, bool use_if_draft,
    cudaStream_t stream
) {
    fn_tree_spec_while_epilogue_kernel<<<1, 32, 0, stream>>>(
        d_out_tok, reinterpret_cast<const kernels::DFlash2TreePlanDevice*>(plan),
        d_win_path, d_n_commit, d_pre_anchor, d_anchor_tok, d_anchor_pos,
        d_ple_hist, d_ple_io_split_root, d_ctrl, d_io,
        while_handle, is_while, if_draft_handle, use_if_draft);
}
#endif

} // namespace optc::fn_launch
