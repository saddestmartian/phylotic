// ============================================================================
// Shared CUDA Kernel Launchers for `hydra_eagle_archc_v1` (Track B4 + Exp #2/#4)
// Compiled once as `-rdc=false` inside `phylotic-runners` and called from pure
// C++20 runner TUs (`nemochonk_runner.cpp`, `flash_next_runner.cpp`,
// `dense_hybrid_runner.cpp`) via `include/optc/hydra_drafter_runtime.hpp`.
// ============================================================================

#include "hydra_eagle_archc.cuh"

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace optc {
namespace hydra_launch {

namespace {

__device__ __forceinline__ float hydra_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Flash-Next `[T, 4, H]` BF16 -> `0.25 * sum_{s=0..3} x_hc4[row, s, h]` -> BF16 `[H]` (RNE parity)
__global__ void hydra_extract_hc4_mean_row_kernel(
    const __nv_bfloat16* __restrict__ d_x_hc4,
    int row_idx,
    __nv_bfloat16* __restrict__ d_dst,
    int H
) {
    const int tid = static_cast<int>(threadIdx.x) + static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x);
    if (tid >= H) return;
    const size_t base = static_cast<size_t>(row_idx) * 4ULL * static_cast<size_t>(H);
    const float s0 = __bfloat162float(d_x_hc4[base + 0ULL * static_cast<size_t>(H) + static_cast<size_t>(tid)]);
    const float s1 = __bfloat162float(d_x_hc4[base + 1ULL * static_cast<size_t>(H) + static_cast<size_t>(tid)]);
    const float s2 = __bfloat162float(d_x_hc4[base + 2ULL * static_cast<size_t>(H) + static_cast<size_t>(tid)]);
    const float s3 = __bfloat162float(d_x_hc4[base + 3ULL * static_cast<size_t>(H) + static_cast<size_t>(tid)]);
    d_dst[tid] = __float2bfloat16_rn(0.25f * (s0 + s1 + s2 + s3));
}

// Nano `[T, 3, H]` FP32 + `read_logit[3]` FP32 -> `sum_{s=0..2} sigmoid(read_logit[s]) * streams[row, s, h]` -> BF16 `[H]`
// Matches `kernels/nemochonk_ops.cuh::wide_residual_read_rmsnorm_kernel` (L305-329) with `expf`, nested `fmaf`, and RNE!
__global__ void hydra_extract_wide_res_row_kernel(
    const float* __restrict__ d_streams,
    const float* __restrict__ d_readout_logit,
    int row_idx,
    __nv_bfloat16* __restrict__ d_dst,
    int H
) {
    const int tid = static_cast<int>(threadIdx.x) + static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x);
    if (tid >= H) return;
    const float a0 = hydra_sigmoid_f32(__ldg(d_readout_logit + 0));
    const float a1 = hydra_sigmoid_f32(__ldg(d_readout_logit + 1));
    const float a2 = hydra_sigmoid_f32(__ldg(d_readout_logit + 2));
    const size_t base = static_cast<size_t>(row_idx) * 3ULL * static_cast<size_t>(H);
    const float s0 = d_streams[base + 0ULL * static_cast<size_t>(H) + static_cast<size_t>(tid)];
    const float s1 = d_streams[base + 1ULL * static_cast<size_t>(H) + static_cast<size_t>(tid)];
    const float s2 = d_streams[base + 2ULL * static_cast<size_t>(H) + static_cast<size_t>(tid)];
    const float v = fmaf(a0, s0, fmaf(a1, s1, a2 * s2));
    d_dst[tid] = __float2bfloat16_rn(v);
}

} // namespace

// Legacy single-row BF16 step (retained for exact API backwards compatibility)
cudaError_t step(
    const __nv_bfloat16* h_prev,
    const __nv_bfloat16* embed_table,
    const int32_t* d_prev_tok,
    const float* norm_w,
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* W_up,
    const __nv_bfloat16* W_down,
    const float* final_nw,
    const __nv_bfloat16* lm_head,
    const int32_t* draft_vocab_ids,
    __nv_bfloat16* d_mid,
    __nv_bfloat16* h_next,
    float* d_blk_val,
    int32_t* d_blk_idx,
    int32_t* d_out_tok,
    int H, int R, int V_draft, int V_target,
    cudaStream_t stream,
    float eps
) {
    if (H <= 0 || R <= 0 || V_draft <= 0 || (H & 7) != 0 || (R & 7) != 0 || H > 12288 || R > 12288) {
        return cudaErrorInvalidValue;
    }
    optc::hydra::launch_hydra_eagle_step(
        h_prev, embed_table, d_prev_tok, norm_w,
        W_gate, W_up, W_down, final_nw, lm_head, draft_vocab_ids,
        d_mid, h_next, d_blk_val, d_blk_idx, d_out_tok,
        H, R, V_draft, stream, eps, V_target);
    return cudaGetLastError();
}

// Batched (B=1..8) Hydra residual head step: `h_prev[prev_h_idx[b]] + embed[tok[b]] -> h_next[b]`
cudaError_t step_hidden_batched(
    const __nv_bfloat16* h_prev,
    const int32_t* d_prev_h_idx,
    const __nv_bfloat16* embed_table,
    const int32_t* d_prev_tok,
    const float* norm_w,
    const __nv_bfloat16* W_gate,
    const __nv_bfloat16* W_up,
    const __nv_bfloat16* W_down,
    __nv_bfloat16* d_mid,
    __nv_bfloat16* h_next,
    int B, int H, int R, int V_target,
    bool embed_per_batch,
    cudaStream_t stream,
    float eps
) {
    if (B <= 0 || B > optc::hydra::kMaxHydraHeads || H <= 0 || R <= 0 ||
        (H & 7) != 0 || (R & 7) != 0 || H > 12288 || R > 12288) {
        return cudaErrorInvalidValue;
    }
    if (B == 1 && d_prev_h_idx == nullptr && !embed_per_batch) {
        optc::hydra::hydra_eagle_step_proj_kernel<<<(R + 7) / 8, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
            h_prev, embed_table, d_prev_tok, norm_w, W_gate, W_up, d_mid, H, R, eps, V_target);
        optc::hydra::hydra_eagle_step_down_kernel<<<(H + 7) / 8, 256, static_cast<size_t>(R) * sizeof(float), stream>>>(
            h_prev, d_mid, W_down, h_next, H, R);
    } else {
        const dim3 g_proj(static_cast<unsigned int>((R + 7) / 8), static_cast<unsigned int>(B));
        const dim3 g_down(static_cast<unsigned int>((H + 7) / 8), static_cast<unsigned int>(B));
        optc::hydra::hydra_eagle_step_proj_batched_kernel<<<g_proj, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
            h_prev, d_prev_h_idx, embed_table, d_prev_tok, norm_w, W_gate, W_up, d_mid,
            H, R, eps, V_target, embed_per_batch ? 1 : 0);
        optc::hydra::hydra_eagle_step_down_batched_kernel<<<g_down, 256, static_cast<size_t>(R) * sizeof(float), stream>>>(
            h_prev, d_prev_h_idx, d_mid, W_down, h_next, H, R);
    }
    return cudaGetLastError();
}

// Pre-RMSNormed Batched Top-K LM-Head (BF16)
cudaError_t lm_head_bf16_batched_topk(
    const __nv_bfloat16* h_all,
    const float* final_nw,
    const __nv_bfloat16* lm_head,
    const int32_t* draft_vocab_ids,
    const uint32_t* d_copy_mask,
    float copy_bias,
    __nv_bfloat16* d_h_norm_bf16,
    float* d_blk_top_val,
    int32_t* d_blk_top_idx,
    float* d_blk_lse_max,
    float* d_blk_lse_sum,
    int32_t* d_out_tok,
    float* d_out_logp,
    float* d_out_logit,
    int B, int H, int V_draft, int top_k,
    cudaStream_t stream,
    float eps
) {
    if (B <= 0 || B > optc::hydra::kMaxHydraHeads || H <= 0 || (H & 7) != 0 || V_draft <= 0 ||
        top_k < 1 || top_k > optc::hydra::kMaxHydraTopK) {
        return cudaErrorInvalidValue;
    }
    optc::hydra::launch_hydra_lm_head_bf16_batched_topk(
        h_all, final_nw, lm_head, draft_vocab_ids, d_copy_mask, copy_bias,
        d_h_norm_bf16, d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum,
        d_out_tok, d_out_logp, d_out_logit, B, H, V_draft, top_k, stream, eps);
    return cudaGetLastError();
}

// Pre-RMSNormed Batched Top-K LM-Head (H64-INT6)
cudaError_t lm_head_h64_batched_topk(
    const __nv_bfloat16* h_all,
    const float* final_nw,
    const uint32_t* W_qlo,
    const uint16_t* W_qhi,
    const __half* W_sc,
    const int32_t* draft_vocab_ids,
    const uint32_t* d_copy_mask,
    float copy_bias,
    __half* d_h_rot_fp16,
    float* d_blk_top_val,
    int32_t* d_blk_top_idx,
    float* d_blk_lse_max,
    float* d_blk_lse_sum,
    int32_t* d_out_tok,
    float* d_out_logp,
    float* d_out_logit,
    int B, int H, int V_draft, int top_k,
    cudaStream_t stream,
    float eps
) {
    if (B <= 0 || B > optc::hydra::kMaxHydraHeads || H <= 0 || (H & 63) != 0 || V_draft <= 0 ||
        top_k < 1 || top_k > optc::hydra::kMaxHydraTopK) {
        return cudaErrorInvalidValue;
    }
    optc::hydra::launch_hydra_lm_head_h64_batched_topk(
        h_all, final_nw, W_qlo, W_qhi, W_sc, draft_vocab_ids, d_copy_mask, copy_bias,
        d_h_rot_fp16, d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum,
        d_out_tok, d_out_logp, d_out_logit, B, H, V_draft, top_k, stream, eps);
    return cudaGetLastError();
}

// Pre-RMSNormed Batched Top-K LM-Head (NVFP4)
cudaError_t lm_head_nvfp4_batched_topk(
    const __nv_bfloat16* h_all,
    const float* final_nw,
    const uint64_t* W_q4,
    const uint8_t* W_s1,
    const float* W_s2,
    const int32_t* draft_vocab_ids,
    const uint32_t* d_copy_mask,
    float copy_bias,
    __half* d_h_norm_fp16,
    float* d_blk_top_val,
    int32_t* d_blk_top_idx,
    float* d_blk_lse_max,
    float* d_blk_lse_sum,
    int32_t* d_out_tok,
    float* d_out_logp,
    float* d_out_logit,
    int B, int H, int V_draft, int top_k,
    cudaStream_t stream,
    float eps
) {
    if (B <= 0 || B > optc::hydra::kMaxHydraHeads || H <= 0 || (H & 15) != 0 || V_draft <= 0 ||
        top_k < 1 || top_k > optc::hydra::kMaxHydraTopK) {
        return cudaErrorInvalidValue;
    }
    optc::hydra::launch_hydra_lm_head_nvfp4_batched_topk(
        h_all, final_nw, W_q4, W_s1, W_s2, draft_vocab_ids, d_copy_mask, copy_bias,
        d_h_norm_fp16, d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum,
        d_out_tok, d_out_logp, d_out_logit, B, H, V_draft, top_k, stream, eps);
    return cudaGetLastError();
}

cudaError_t select_row_bf16(
    const __nv_bfloat16* d_src,
    int row_idx,
    int max_rows,
    __nv_bfloat16* d_dst,
    int H,
    cudaStream_t stream
) {
    if (!d_src || !d_dst || row_idx < 0 || max_rows <= 0 || row_idx >= max_rows || H <= 0) {
        return cudaErrorInvalidValue;
    }
    return cudaMemcpyAsync(
        d_dst,
        d_src + static_cast<size_t>(row_idx) * static_cast<size_t>(H),
        static_cast<size_t>(H) * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice,
        stream);
}

cudaError_t extract_hc4_mean_row_bf16(
    const __nv_bfloat16* d_x_hc4,
    int row_idx,
    int max_rows,
    __nv_bfloat16* d_dst,
    int H,
    cudaStream_t stream
) {
    if (!d_x_hc4 || !d_dst || row_idx < 0 || max_rows <= 0 || row_idx >= max_rows || H <= 0) {
        return cudaErrorInvalidValue;
    }
    const int grid = (H + 255) / 256;
    hydra_extract_hc4_mean_row_kernel<<<grid, 256, 0, stream>>>(d_x_hc4, row_idx, d_dst, H);
    return cudaGetLastError();
}

cudaError_t extract_wide_res_row_bf16(
    const float* d_streams,
    const float* d_readout_logit,
    int row_idx,
    int max_rows,
    __nv_bfloat16* d_dst,
    int H,
    cudaStream_t stream
) {
    if (!d_streams || !d_readout_logit || !d_dst || row_idx < 0 || max_rows <= 0 || row_idx >= max_rows || H <= 0) {
        return cudaErrorInvalidValue;
    }
    const int grid = (H + 255) / 256;
    hydra_extract_wide_res_row_kernel<<<grid, 256, 0, stream>>>(d_streams, d_readout_logit, row_idx, d_dst, H);
    return cudaGetLastError();
}

} // namespace hydra_launch
} // namespace optc
