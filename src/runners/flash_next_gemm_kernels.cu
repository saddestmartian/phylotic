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

// Wave F3-5a: 4-Warp (`128T`) Unwindowed Single-X-Read Dual-Bank `input_had_i8` for Flash-Next MoE Prefill!
//   - Strictly 4 warps/CTA (`128T`, NOT 2-warp `dual_win` — Dead-End #26!) with `40,960 B <= 48 KB` SMEM (`K=2560`)!
//   - Reads `X[tok, 0..K-1]` ONCE from HBM (halving input HBM traffic!) and emits BOTH `X_q_gate/scale_gate`
//     AND `X_q_up/scale_up` in 1 single unwindowed pass (`128 -> 64` launches/chunk), 0-bit identical to 2-pass!
template <typename InT>
static __global__ __launch_bounds__(128, 2)
void fn_exl3_moe_csr_input_had_i8_dual_4w_kernel(
    const InT*                       __restrict__ X,
    kernels::exl3::Exl3ExpertWeights              gate_weights,
    kernels::exl3::Exl3ExpertWeights              up_weights,
    kernels::exl3::Exl3MoeCsrDesc                 csr,
    int8_t*                          __restrict__ X_q_gate,
    float*                           __restrict__ scale_gate,
    int8_t*                          __restrict__ X_q_up,
    float*                           __restrict__ scale_up,
    const int                                     K
) {
    namespace xd = kernels::exl3::detail;
    xd::pdl_wait();
    const int U = *csr.d_u_active;
    if (U <= 0) {
        xd::pdl_trigger();
        return;
    }

    const int p_start = csr.tok_offsets[0];
    const int p_end   = csr.tok_offsets[U];
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int local_p = static_cast<int>(blockIdx.x) * 4 + warp;
    const int p       = p_start + local_p;
    if (p >= p_end) {
        xd::pdl_trigger();
        return;
    }

    int lo = 0;
    int hi = U;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (csr.tok_offsets[mid + 1] <= p) lo = mid + 1;
        else hi = mid;
    }
    const int u = lo;

    extern __shared__ __half s_fn_dual_xh[];
    __half* const sh_g = s_fn_dual_xh + static_cast<size_t>(warp) * static_cast<size_t>(2 * K);
    __half* const sh_u = sh_g + K;
    const uint4* const sh_g_u4 = reinterpret_cast<const uint4*>(sh_g);
    const uint4* const sh_u_u4 = reinterpret_cast<const uint4*>(sh_u);

    const int e    = csr.active_exp[u];
    const int n_ch = K >> 7;
    const int k_u4 = K >> 3;
    const __half* const suh_g = xd::get_expert_suh(gate_weights, e, K);
    const __half* const suh_u = xd::get_expert_suh(up_weights, e, K);
    const int tok = (csr.tok_ids != nullptr) ? csr.tok_ids[p] : p;
    const InT* const x_row = X + static_cast<size_t>(tok) * static_cast<size_t>(K);

    __half2 hmax_g = __float2half2_rn(0.0f);
    __half2 hmax_u = __float2half2_rn(0.0f);
    for (int ch = 0; ch < n_ch; ++ch) {
        float x0, x1, x2, x3;
        xd::load4_f32(x_row + ch * 128, lane, x0, x1, x2, x3);

        // Bank 0: gate (`x * suh_g -> had_128`)
        float g0 = x0, g1 = x1, g2 = x2, g3 = x3;
        if (suh_g != nullptr) {
            float sg0, sg1, sg2, sg3;
            xd::load4_f32(suh_g + ch * 128, lane, sg0, sg1, sg2, sg3);
            g0 *= sg0; g1 *= sg1; g2 *= sg2; g3 *= sg3;
        }
        kernels::exl3::had_128_warp_f32(g0, g1, g2, g3, lane, kernels::exl3::kHad128Scale);
        const __half2 hg01 = __floats2half2_rn(g0, g1);
        const __half2 hg23 = __floats2half2_rn(g2, g3);
        hmax_g = __hmax2(hmax_g, __habs2(hg01));
        hmax_g = __hmax2(hmax_g, __habs2(hg23));
        uint2 rg2;
        rg2.x = *reinterpret_cast<const uint32_t*>(&hg01);
        rg2.y = *reinterpret_cast<const uint32_t*>(&hg23);
        reinterpret_cast<uint2*>(sh_g + ch * 128)[lane] = rg2;

        // Bank 1: up (`x * suh_u -> had_128`) — ZERO second HBM read of `X`!
        float u0 = x0, u1 = x1, u2 = x2, u3 = x3;
        if (suh_u != nullptr) {
            float su0, su1, su2, su3;
            xd::load4_f32(suh_u + ch * 128, lane, su0, su1, su2, su3);
            u0 *= su0; u1 *= su1; u2 *= su2; u3 *= su3;
        }
        kernels::exl3::had_128_warp_f32(u0, u1, u2, u3, lane, kernels::exl3::kHad128Scale);
        const __half2 hu01 = __floats2half2_rn(u0, u1);
        const __half2 hu23 = __floats2half2_rn(u2, u3);
        hmax_u = __hmax2(hmax_u, __habs2(hu01));
        hmax_u = __hmax2(hmax_u, __habs2(hu23));
        uint2 ru2;
        ru2.x = *reinterpret_cast<const uint32_t*>(&hu01);
        ru2.y = *reinterpret_cast<const uint32_t*>(&hu23);
        reinterpret_cast<uint2*>(sh_u + ch * 128)[lane] = ru2;
    }

    float am_g = fmaxf(__low2float(hmax_g), __high2float(hmax_g));
    float am_u = fmaxf(__low2float(hmax_u), __high2float(hmax_u));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        am_g = fmaxf(am_g, __shfl_xor_sync(0xffffffffu, am_g, o));
        am_u = fmaxf(am_u, __shfl_xor_sync(0xffffffffu, am_u, o));
    }
    __syncwarp();

    if (lane == 0) {
        scale_gate[local_p] = am_g * (1.0f / 127.0f);
        scale_up[local_p]   = am_u * (1.0f / 127.0f);
    }
    const float inv_g = (am_g > 0.0f) ? (127.0f / am_g) : 0.0f;
    const float inv_u = (am_u > 0.0f) ? (127.0f / am_u) : 0.0f;
    uint2* const dst_g = reinterpret_cast<uint2*>(X_q_gate + static_cast<size_t>(local_p) * static_cast<size_t>(K));
    uint2* const dst_u = reinterpret_cast<uint2*>(X_q_up   + static_cast<size_t>(local_p) * static_cast<size_t>(K));
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 raw_g = sh_g_u4[c];
        uint2 qg;
        qg.x = xd::quant4_h2_to_i8_u32(raw_g.x, raw_g.y, inv_g, true);
        qg.y = xd::quant4_h2_to_i8_u32(raw_g.z, raw_g.w, inv_g, true);
        dst_g[c] = qg;

        const uint4 raw_u = sh_u_u4[c];
        uint2 qu;
        qu.x = xd::quant4_h2_to_i8_u32(raw_u.x, raw_u.y, inv_u, true);
        qu.y = xd::quant4_h2_to_i8_u32(raw_u.z, raw_u.w, inv_u, true);
        dst_u[c] = qu;
    }
    xd::pdl_trigger();
}

static inline bool fn_pf_dual_had_env() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_FLASH_NEXT_PF_DUAL_HAD");
        return (v != nullptr && *v != '\0' && std::atoi(v) != 0);
    }();
    return enabled;
}

cudaError_t exl3_moe_csr_gate_up_swiglu_f16(
    const __half* X, const Exl3ExpertWeightsPod& ew_gate, const Exl3ExpertWeightsPod& ew_up,
    const Exl3MoeCsrDescPod& csr, __half* Y_act, int max_slots, int K, int I, int bits_x2,
    void* ws, size_t ws_bytes, cudaStream_t stream,
    const Exl3ExpertWeightsPod* ew_down_next, float* out_row_amax,
    void* dual_ws_extra, size_t dual_ws_extra_bytes,
    int pf_dual_had_override
) {
    const auto g = to_exl3_ew(ew_gate);
    const auto u = to_exl3_ew(ew_up);
    const auto c = to_exl3_csr(csr);
    kernels::exl3::Exl3ExpertWeights dn{};
    if (ew_down_next != nullptr) dn = to_exl3_ew(*ew_down_next);

    // Wave F3-5a: 4-warp unwindowed dual `input_had_i8` (`OPTC_FLASH_NEXT_PF_DUAL_HAD={0|1}`, default `0`)
    // Uses `ws` for `X_q_gate + scale_gate + worklist` and `dual_ws_extra` (idle `d_moe_down_`) for `X_q_up + scale_up`!
    const bool want_dual = (pf_dual_had_override >= 0) ? (pf_dual_had_override != 0) : fn_pf_dual_had_env();
    if (want_dual && dual_ws_extra != nullptr && ws != nullptr &&
        c.max_active > 0 && max_slots >= 2048 && K > 0 && I > 0 &&
        (K & 127) == 0 && (I & 127) == 0 && bits_x2 <= 10 &&
        kernels::exl3::is_supported_bits_x2(bits_x2)) {
        namespace xd = kernels::exl3::detail;
        const auto& ctrl = kernels::exl3::dispatch_control();
        const int tc_mode_top = ctrl.moe_prefill_tc_mode;
        const bool use_rows8_top = (max_slots <= c.max_active * 4);
        const bool tc_elig_top = (tc_mode_top != 0) &&
                                 ((tc_mode_top == 1) || (tc_mode_top < 0 && !use_rows8_top && max_slots >= 2048));
        const size_t dual_smem = 4ULL * 2ULL * static_cast<size_t>(K) * sizeof(__half); // 40,960 B @ K=2560 <= 48 KB!
        auto align_ptr = [](void* p, size_t bytes, size_t& rem) -> uint8_t* {
            const uintptr_t raw = reinterpret_cast<uintptr_t>(p);
            const uintptr_t al  = (raw + 255ULL) & ~255ULL;
            const size_t pad    = static_cast<size_t>(al - raw);
            if (pad >= bytes) { rem = 0ULL; return nullptr; }
            rem = bytes - pad;
            return reinterpret_cast<uint8_t*>(al);
        };
        size_t ws_rem = 0ULL, ex_rem = 0ULL;
        uint8_t* ws_base = align_ptr(ws, ws_bytes, ws_rem);
        uint8_t* ex_base = align_ptr(dual_ws_extra, dual_ws_extra_bytes, ex_rem);
        const int max_tiles   = c.max_active + (max_slots / 64);
        const size_t wl_bytes = kernels::exl3::align_up_256(16ULL + static_cast<size_t>(max_tiles) * sizeof(xd::MoeTileWork));
        const size_t xq_bytes = kernels::exl3::align_up_256(static_cast<size_t>(max_slots) * static_cast<size_t>(K));
        const size_t sc_bytes = kernels::exl3::align_up_256(static_cast<size_t>(max_slots) * sizeof(float));

        if (tc_elig_top && dual_smem <= 49152ULL &&
            ws_base != nullptr && ws_rem >= xq_bytes + sc_bytes + wl_bytes &&
            ex_base != nullptr && ex_rem >= xq_bytes + sc_bytes) {
            const bool enable_pdl = (ctrl.enable_pdl != 0);
            int8_t*  x_q_g = reinterpret_cast<int8_t*>(ws_base);
            float*   sc_g  = reinterpret_cast<float*>(ws_base + xq_bytes);
            uint8_t* wl_p  = ws_base + xq_bytes + sc_bytes;
            int32_t* d_total_tiles = reinterpret_cast<int32_t*>(wl_p);
            xd::MoeTileWork* d_work = reinterpret_cast<xd::MoeTileWork*>(wl_p + 16ULL);
            int8_t*  x_q_u = reinterpret_cast<int8_t*>(ex_base);
            float*   sc_u  = reinterpret_cast<float*>(ex_base + xq_bytes);

            xd::Exl3PostHadDesc post_had{};
            if (ew_down_next != nullptr) {
                post_had.suh_base = dn.suh_base;
                post_had.suh_ptrs = dn.suh_ptrs;
                post_had.enabled  = 1;
            }

            const dim3 hgrid(static_cast<unsigned int>((max_slots + 3) >> 2));
            cudaError_t eq = xd::launch_exl3_kernel(
                enable_pdl, hgrid, dim3(128), dual_smem, stream,
                fn_exl3_moe_csr_input_had_i8_dual_4w_kernel<__half>,
                X, g, u, c, x_q_g, sc_g, x_q_u, sc_u, K);
            if (eq != cudaSuccess) return eq;

            cudaError_t ew = xd::launch_exl3_kernel(
                enable_pdl, dim3(1), dim3(512), 0, stream,
                xd::build_moe_tile_worklist_kernel<64>,
                c, d_total_tiles, d_work, max_tiles, out_row_amax,
                static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), 0, 0);
            if (ew != cudaSuccess) return ew;

            const int n_chunks = I >> 7;
            auto launch_i8 = [&](auto ph_tag, auto swiglu_tag, int8_t* xq_use, float* sc_use,
                                 const kernels::exl3::Exl3ExpertWeights& w_use,
                                 const xd::Exl3PostHadDesc& ph_use, float* amax_use) -> cudaError_t {
                constexpr bool PH = decltype(ph_tag)::value;
                constexpr bool SW = decltype(swiglu_tag)::value;
                return xd::dispatch_bits_x2(bits_x2, [&](auto tag) -> cudaError_t {
                    constexpr int BX2 = decltype(tag)::value;
                    if constexpr (BX2 <= 10) {
                        auto kfn = xd::exl3_mul1_moe_csr_i8tc_bm64_kernel<BX2, true, PH, __half, SW>;
                        static bool carveout_done = false;
                        if (!carveout_done) {
                            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                            if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                                cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                     cudaSharedmemCarveoutMaxShared);
                                carveout_done = true;
                            }
                        }
                        const dim3 grid(static_cast<unsigned int>(n_chunks), static_cast<unsigned int>(max_tiles), 1);
                        return xd::launch_exl3_kernel(
                            enable_pdl, grid, dim3(256), 0, stream,
                            kfn,
                            xq_use, nullptr, sc_use, nullptr, w_use, c, d_total_tiles, d_work, Y_act,
                            K, I, -1, kernels::exl3::Exl3Epilogue::NONE, 16.0f, 1.0f / 16.0f, ph_use,
                            amax_use, nullptr);
                    }
                    return cudaErrorInvalidValue;
                });
            };

            cudaError_t eg1 = launch_i8(std::false_type{}, std::false_type{}, x_q_g, sc_g, g, xd::Exl3PostHadDesc{}, nullptr);
            if (eg1 != cudaSuccess) return eg1;
            if (post_had.enabled) {
                return launch_i8(std::true_type{}, std::true_type{}, x_q_u, sc_u, u, post_had, out_row_amax);
            }
            return launch_i8(std::false_type{}, std::true_type{}, x_q_u, sc_u, u, xd::Exl3PostHadDesc{}, out_row_amax);
        }
    }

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
