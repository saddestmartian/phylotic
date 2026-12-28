#pragma once
// ============================================================================
// Track B Rank 4 (B4) + Exp #2/#4: Cross-Model `Hydra-EAGLE` (`Arch C`)
// Blackwell sm_120a Kernels (BF16, H64-INT6, and NVFP4 LM-Head + Batched Top-K)
//   Models: Muse-Glimmer-1.5-30B (H=6656), Mistral 5 Nano 95B (H=3072),
//           Qwen 3.8 Flash-Next 125B (H=2560), Qwen4-35B-A3B (H=2048).
//
// Architecture:
//   Given target anchor hidden state `h_0` [H] and `K=8` sequential-conditioned
//   low-rank Hydra heads (rank `R=512`, 100% L2-resident on RTX 5090 96 MB L2):
//     1) `hydra_eagle_step_proj[_batched]_kernel`:
//        x_in = RMSNorm(h_{k-1} + embed[tok_{k-1}])
//        mid  = SiLU(W_gate_k @ x_in) * (W_up_k @ x_in)     [B, R]
//     2) `hydra_eagle_step_down[_batched]_kernel`:
//        h_k  = h_{k-1} + W_down_k @ mid                    [B, H]
//     3) Pre-RMSNorm ONCE per depth (eliminates 1,024-1,536x repeated RMSNorm!)
//        + Quantized (`H64-INT6` / `NVFP4`) or `BF16` Batched (`B=1, 4, 8`)
//        Top-K (`top_k <= 4`) + exact online-softmax `log_softmax` LM-Head
//        with optional Training-Free Context-Copy Logit Bias (`d_copy_mask`).
//   All kernels maintain 0 B register spills on sm_120a!
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

#include "ptx_cache_hints.cuh"

namespace optc {
namespace hydra {

static constexpr int kMaxHydraHeads    = 8;
static constexpr int kMaxHydraTopK     = 4;
static constexpr int kHydraHeadBlkRows = 32; // 32 vocab rows/CTA (8 warps x 4 rows/warp)

// ============================================================================
// Device Math & Unpack Helpers (Zero-Spill Scalar Primitives)
// ============================================================================

// Exact normalized 64-point Walsh-Hadamard transform (bit-exact with `h64_int6_gemv.cuh` & `pack_optc.py`)
__device__ __forceinline__ void hydra_wht64_warp(float& a, float& b) {
    const float t0 = a + b;
    const float t1 = a - b;
    a = t0;
    b = t1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
        const float ob = __shfl_xor_sync(0xffffffffu, b, mask);
        const bool hi  = (threadIdx.x & mask) != 0;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    constexpr float kInvSqrt64 = 0.125f;
    a *= kInvSqrt64;
    b *= kInvSqrt64;
}

// Native Blackwell sm_120a E2M1x2 -> __half2 decode (bit-exact with `moe_nvfp4_grouped.cuh`)
__device__ __forceinline__ __half2 hydra_decode_e2m1x2_h2(uint32_t byte8) {
    return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte8 & 0xFFu), __NV_E2M1));
}

__device__ __forceinline__ float hydra_decode_ue4m3(uint8_t bits) {
    __nv_fp8_e4m3 f;
    f.__x = bits;
    return static_cast<float>(f);
}

// Pure-register sorted Top-4 insertion (descending value, deterministic smaller-index tiebreak)
__device__ __forceinline__ void hydra_topk4_insert_scalar(
    float& v0, float& v1, float& v2, float& v3,
    int32_t& i0, int32_t& i1, int32_t& i2, int32_t& i3,
    float val, int32_t idx
) {
    if (idx < 0 || val < v3 || (val == v3 && idx >= i3)) return;
    if (val > v0 || (val == v0 && idx < i0)) {
        v3 = v2; i3 = i2;
        v2 = v1; i2 = i1;
        v1 = v0; i1 = i0;
        v0 = val; i0 = idx;
    } else if (val > v1 || (val == v1 && idx < i1)) {
        v3 = v2; i3 = i2;
        v2 = v1; i2 = i1;
        v1 = val; i1 = idx;
    } else if (val > v2 || (val == v2 && idx < i2)) {
        v3 = v2; i3 = i2;
        v2 = val; i2 = idx;
    } else {
        v3 = val; i3 = idx;
    }
}

// Exact Milakov-Gimelshein safe online-softmax merge for exact log_softmax over full V_draft
__device__ __forceinline__ void hydra_lse_combine(float& m_acc, float& s_acc, float m_in, float s_in) {
    if (s_in <= 0.0f) return;
    if (s_acc <= 0.0f) {
        m_acc = m_in;
        s_acc = s_in;
        return;
    }
    const float m = fmaxf(m_acc, m_in);
    s_acc = s_acc * __expf(m_acc - m) + s_in * __expf(m_in - m);
    m_acc = m;
}

__device__ __forceinline__ float hydra_apply_copy_bias(
    float logit, int row, const uint32_t* d_copy_mask, float copy_bias
) {
    if (copy_bias != 0.0f && d_copy_mask != nullptr) {
        const uint32_t word = __ldg(d_copy_mask + (row >> 5));
        if ((word >> (row & 31)) & 1u) {
            logit += copy_bias;
        }
    }
    return logit;
}

// ============================================================================
// Step 1 & Step 2: Single-Row & Batched (B=1..8) Hydra SwiGLU Residual Heads
// ============================================================================

// Step 1 (Single-row): Fused RMSNorm(h_prev + embed[prev_tok]) -> Gate & Up SwiGLU -> mid[R] (BF16)
// Grid: R / 8 CTAs, Block: 256 threads (8 warps, 1 row/warp). Dynamic SMEM: `H * sizeof(float)`.
__global__ void __launch_bounds__(256, 2) hydra_eagle_step_proj_kernel(
    const __nv_bfloat16* __restrict__ h_prev,      // [H]
    const __nv_bfloat16* __restrict__ embed_table, // [V_target, H]
    const int32_t*       __restrict__ d_prev_tok,  // [1] device token ID
    const float*         __restrict__ norm_w,      // [H] FP32
    const __nv_bfloat16* __restrict__ W_gate,      // [R, H] BF16
    const __nv_bfloat16* __restrict__ W_up,        // [R, H] BF16
    __nv_bfloat16*       __restrict__ mid_out,     // [R] BF16
    int H, int R, float eps = 1e-6f, int V_target = 0
) {
    extern __shared__ float sh_x[]; // [H]
    __shared__ float sm_red[8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int raw_tok = __ldg(d_prev_tok);
    const int tok     = (raw_tok >= 0 && (V_target <= 0 || raw_tok < V_target)) ? raw_tok : 0;
    const __nv_bfloat16* e_row = embed_table + static_cast<size_t>(tok) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(h_prev[i]) + __bfloat162float(__ldg(e_row + i));
        sh_x[i] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm_red[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sm_red[0];
    for (int i = tid; i < H; i += 256) {
        sh_x[i] = sh_x[i] * inv * __ldg(norm_w + i);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= R) return;
    const __nv_bfloat16* wg = W_gate + static_cast<size_t>(row) * H;
    const __nv_bfloat16* wu = W_up   + static_cast<size_t>(row) * H;
    float ag = 0.0f, au = 0.0f;
    const int h8 = H >> 3;
    for (int k = lane; k < h8; k += 32) {
        const int i0 = k << 3;
        const uint4 rg = __ldg(reinterpret_cast<const uint4*>(wg + i0));
        const uint4 ru = __ldg(reinterpret_cast<const uint4*>(wu + i0));
        const auto* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
        const auto* bu = reinterpret_cast<const __nv_bfloat162*>(&ru);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float x0 = sh_x[i0 + p * 2 + 0];
            const float x1 = sh_x[i0 + p * 2 + 1];
            const float2 fg = __bfloat1622float2(bg[p]);
            const float2 fu = __bfloat1622float2(bu[p]);
            ag = fmaf(fg.x, x0, fmaf(fg.y, x1, ag));
            au = fmaf(fu.x, x0, fmaf(fu.y, x1, au));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ag += __shfl_down_sync(0xffffffffu, ag, o);
        au += __shfl_down_sync(0xffffffffu, au, o);
    }
    if (lane == 0) {
        const float silu_g = ag / (1.0f + __expf(-ag));
        mid_out[row] = __float2bfloat16(silu_g * au);
    }
}

// Step 1 (Batched B=1..8): Grid `dim3((R + 7) / 8, B)`, Block 256, Dynamic SMEM `H * sizeof(float)`.
// `d_prev_h_idx` (nullable): parent hidden index in `h_prev` for branch `b` (0 if null).
// If `embed_per_batch != 0`: `embed_table` is pre-gathered `[B, H]` (row `b`), ignoring `d_prev_tok`.
__global__ void __launch_bounds__(256, 2) hydra_eagle_step_proj_batched_kernel(
    const __nv_bfloat16* __restrict__ h_prev,       // [B_in, H]
    const int32_t*       __restrict__ d_prev_h_idx, // [B] nullable (0 if null)
    const __nv_bfloat16* __restrict__ embed_table,  // [V_target, H] or [B, H]
    const int32_t*       __restrict__ d_prev_tok,   // [B] device token IDs (unused if embed_per_batch)
    const float*         __restrict__ norm_w,       // [H] FP32
    const __nv_bfloat16* __restrict__ W_gate,       // [R, H] BF16
    const __nv_bfloat16* __restrict__ W_up,         // [R, H] BF16
    __nv_bfloat16*       __restrict__ mid_out,      // [B, R] BF16
    int H, int R, float eps, int V_target, int embed_per_batch
) {
    extern __shared__ float sh_x[]; // [H]
    __shared__ float sm_red[8];

    const int b    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int h_idx = (d_prev_h_idx != nullptr) ? __ldg(d_prev_h_idx + b) : 0;
    const __nv_bfloat16* h_row = h_prev + static_cast<size_t>(h_idx >= 0 ? h_idx : 0) * H;

    int tok = b;
    if (!embed_per_batch) {
        const int raw_tok = __ldg(d_prev_tok + b);
        tok = (raw_tok >= 0 && (V_target <= 0 || raw_tok < V_target)) ? raw_tok : 0;
    }
    const __nv_bfloat16* e_row = embed_table + static_cast<size_t>(tok) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(h_row[i]) + __bfloat162float(__ldg(e_row + i));
        sh_x[i] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm_red[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sm_red[0];
    for (int i = tid; i < H; i += 256) {
        sh_x[i] = sh_x[i] * inv * __ldg(norm_w + i);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= R) return;
    const __nv_bfloat16* wg = W_gate + static_cast<size_t>(row) * H;
    const __nv_bfloat16* wu = W_up   + static_cast<size_t>(row) * H;
    float ag = 0.0f, au = 0.0f;
    const int h8 = H >> 3;
    for (int k = lane; k < h8; k += 32) {
        const int i0 = k << 3;
        const uint4 rg = __ldg(reinterpret_cast<const uint4*>(wg + i0));
        const uint4 ru = __ldg(reinterpret_cast<const uint4*>(wu + i0));
        const auto* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
        const auto* bu = reinterpret_cast<const __nv_bfloat162*>(&ru);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float x0 = sh_x[i0 + p * 2 + 0];
            const float x1 = sh_x[i0 + p * 2 + 1];
            const float2 fg = __bfloat1622float2(bg[p]);
            const float2 fu = __bfloat1622float2(bu[p]);
            ag = fmaf(fg.x, x0, fmaf(fg.y, x1, ag));
            au = fmaf(fu.x, x0, fmaf(fu.y, x1, au));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ag += __shfl_down_sync(0xffffffffu, ag, o);
        au += __shfl_down_sync(0xffffffffu, au, o);
    }
    if (lane == 0) {
        const float silu_g = ag / (1.0f + __expf(-ag));
        mid_out[static_cast<size_t>(b) * R + row] = __float2bfloat16(silu_g * au);
    }
}

// Step 2 (Single-row): Residual Down Projection `h_next = h_prev + W_down @ mid` -> BF16 [H]
// Grid: H / 8 CTAs, Block: 256 threads (8 warps, 1 row/warp). Dynamic SMEM: `R * sizeof(float)`.
__global__ void __launch_bounds__(256, 4) hydra_eagle_step_down_kernel(
    const __nv_bfloat16* __restrict__ h_prev,  // [H]
    const __nv_bfloat16* __restrict__ mid_in,  // [R]
    const __nv_bfloat16* __restrict__ W_down,  // [H, R]
    __nv_bfloat16*       __restrict__ h_next,  // [H]
    int H, int R
) {
    extern __shared__ float sh_m[]; // [R]
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < R; i += 256) {
        sh_m[i] = __bfloat162float(mid_in[i]);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= H) return;
    const __nv_bfloat16* wd = W_down + static_cast<size_t>(row) * R;
    float acc = 0.0f;
    const int r8 = R >> 3;
    for (int k = lane; k < r8; k += 32) {
        const int i0 = k << 3;
        const uint4 rd = __ldg(reinterpret_cast<const uint4*>(wd + i0));
        const auto* bd = reinterpret_cast<const __nv_bfloat162*>(&rd);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 fd = __bfloat1622float2(bd[p]);
            acc = fmaf(fd.x, sh_m[i0 + p * 2 + 0], fmaf(fd.y, sh_m[i0 + p * 2 + 1], acc));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        h_next[row] = __float2bfloat16(__bfloat162float(h_prev[row]) + acc);
    }
}

// Step 2 (Batched B=1..8): Grid `dim3((H + 7) / 8, B)`, Block 256, Dynamic SMEM `R * sizeof(float)`.
__global__ void __launch_bounds__(256, 4) hydra_eagle_step_down_batched_kernel(
    const __nv_bfloat16* __restrict__ h_prev,       // [B_in, H]
    const int32_t*       __restrict__ d_prev_h_idx, // [B] nullable (0 if null)
    const __nv_bfloat16* __restrict__ mid_in,       // [B, R]
    const __nv_bfloat16* __restrict__ W_down,       // [H, R]
    __nv_bfloat16*       __restrict__ h_next,       // [B, H]
    int H, int R
) {
    extern __shared__ float sh_m[]; // [R]
    const int b    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* m_row = mid_in + static_cast<size_t>(b) * R;
    for (int i = tid; i < R; i += 256) {
        sh_m[i] = __bfloat162float(m_row[i]);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= H) return;
    const int h_idx = (d_prev_h_idx != nullptr) ? __ldg(d_prev_h_idx + b) : 0;
    const __nv_bfloat16* h_in_row = h_prev + static_cast<size_t>(h_idx >= 0 ? h_idx : 0) * H;
    const __nv_bfloat16* wd = W_down + static_cast<size_t>(row) * R;
    float acc = 0.0f;
    const int r8 = R >> 3;
    for (int k = lane; k < r8; k += 32) {
        const int i0 = k << 3;
        const uint4 rd = __ldg(reinterpret_cast<const uint4*>(wd + i0));
        const auto* bd = reinterpret_cast<const __nv_bfloat162*>(&rd);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 fd = __bfloat1622float2(bd[p]);
            acc = fmaf(fd.x, sh_m[i0 + p * 2 + 0], fmaf(fd.y, sh_m[i0 + p * 2 + 1], acc));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        h_next[static_cast<size_t>(b) * H + row] = __float2bfloat16(__bfloat162float(h_in_row[row]) + acc);
    }
}

// ============================================================================
// Legacy Single-Row BF16 Stage-1/Stage-2 (Retained for backwards-compat tests)
// ============================================================================

__global__ void __launch_bounds__(256, 2) hydra_eagle_head_stage1_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [H]
    const float*         __restrict__ final_nw, // [H]
    const __nv_bfloat16* __restrict__ lm_head,  // [V_draft, H]
    float*               __restrict__ blk_val,  // [n_blks]
    int32_t*             __restrict__ blk_idx,  // [n_blks]
    int H, int V_draft, float eps = 1e-6f
) {
    extern __shared__ float sh_h[]; // [H]
    __shared__ float sm_red[8];
    __shared__ float sm_bv[8];
    __shared__ int32_t sm_bi[8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(h_in[i]);
        sh_h[i] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm_red[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sm_red[0];
    for (int i = tid; i < H; i += 256) {
        sh_h[i] = sh_h[i] * inv * __ldg(final_nw + i);
    }
    __syncthreads();

    const int row0 = static_cast<int>(blockIdx.x) * kHydraHeadBlkRows + warp * 4;
    const int h8   = H >> 3;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row < V_draft) {
            const __nv_bfloat16* w_row = lm_head + static_cast<size_t>(row) * H;
            float acc = 0.0f;
            for (int k = lane; k < h8; k += 32) {
                const int i0 = k << 3;
                const uint4 rw = __ldg(reinterpret_cast<const uint4*>(w_row + i0));
                const auto* bw = reinterpret_cast<const __nv_bfloat162*>(&rw);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 fw = __bfloat1622float2(bw[p]);
                    acc = fmaf(fw.x, sh_h[i0 + p * 2 + 0], fmaf(fw.y, sh_h[i0 + p * 2 + 1], acc));
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0 && acc > best_v) {
                best_v = acc;
                best_i = row;
            }
        }
    }
    if (lane == 0) {
        sm_bv[warp] = best_v;
        sm_bi[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = -FLT_MAX;
        int32_t bi = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_bv[w] > bv) { bv = sm_bv[w]; bi = sm_bi[w]; }
        }
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(256, 2) hydra_eagle_head_stage2_kernel(
    const float*   __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    const int32_t* __restrict__ draft_vocab_ids, // nullable (identity if null)
    int32_t*       __restrict__ out_tok,
    int n_blks
) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    if (n_blks <= 0) {
        if (tid == 0) out_tok[0] = 0;
        return;
    }
    for (int i = tid; i < n_blks; i += 256) {
        const float v = blk_val[i];
        if (v > bv) { bv = v; bi = blk_idx[i]; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = -FLT_MAX;
        int32_t fi = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_v[w] > fv) { fv = sm_v[w]; fi = sm_i[w]; }
        }
        out_tok[0] = (draft_vocab_ids != nullptr) ? __ldg(draft_vocab_ids + fi) : fi;
    }
}

inline void launch_hydra_eagle_step(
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
    int H, int R, int V_draft,
    cudaStream_t stream = nullptr,
    float eps = 1e-6f,
    int V_target = 0
) {
    if (H <= 0 || R <= 0 || V_draft <= 0 || (H & 7) != 0 || (R & 7) != 0 || H > 12288 || R > 12288) return;
    hydra_eagle_step_proj_kernel<<<(R + 7) / 8, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
        h_prev, embed_table, d_prev_tok, norm_w, W_gate, W_up, d_mid, H, R, eps, V_target);
    hydra_eagle_step_down_kernel<<<(H + 7) / 8, 256, static_cast<size_t>(R) * sizeof(float), stream>>>(
        h_prev, d_mid, W_down, h_next, H, R);
    const int n_blks = (V_draft + kHydraHeadBlkRows - 1) / kHydraHeadBlkRows;
    hydra_eagle_head_stage1_kernel<<<n_blks, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
        h_next, final_nw, lm_head, d_blk_val, d_blk_idx, H, V_draft, eps);
    hydra_eagle_head_stage2_kernel<<<1, 256, 0, stream>>>(
        d_blk_val, d_blk_idx, draft_vocab_ids, d_out_tok, n_blks);
}

// ============================================================================
// Pre-RMSNorm Kernels (Runs ONCE per depth, ZERO repeated 1,024-1,536x RMSNorm!)
// ============================================================================

// BF16 output: `h_norm[B, H]` (for BF16 LM-Head)
__global__ void __launch_bounds__(256, 4) hydra_eagle_batch_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ h_all,    // [B, H]
    const float*         __restrict__ final_nw, // [H]
    __nv_bfloat16*       __restrict__ h_norm,   // [B, H]
    int H, float eps = 1e-6f
) {
    __shared__ float sm_red[8];
    const int k_idx = static_cast<int>(blockIdx.x);
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const __nv_bfloat16* src = h_all  + static_cast<size_t>(k_idx) * H;
    __nv_bfloat16*       dst = h_norm + static_cast<size_t>(k_idx) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(src[i]);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm_red[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sm_red[0];
    for (int i = tid; i < H; i += 256) {
        dst[i] = __float2bfloat16(__bfloat162float(src[i]) * inv * __ldg(final_nw + i));
    }
}

// FP16 output: `h_norm_fp16[B, H]` (for NVFP4 LM-Head)
__global__ void __launch_bounds__(256, 4) hydra_eagle_batch_rmsnorm_fp16_kernel(
    const __nv_bfloat16* __restrict__ h_all,       // [B, H]
    const float*         __restrict__ final_nw,    // [H]
    __half*              __restrict__ h_norm_fp16, // [B, H]
    int H, float eps = 1e-6f
) {
    __shared__ float sm_red[8];
    const int k_idx = static_cast<int>(blockIdx.x);
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const __nv_bfloat16* src = h_all       + static_cast<size_t>(k_idx) * H;
    __half*              dst = h_norm_fp16 + static_cast<size_t>(k_idx) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(src[i]);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm_red[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sm_red[0];
    for (int i = tid; i < H; i += 256) {
        dst[i] = __float2half(__bfloat162float(src[i]) * inv * __ldg(final_nw + i));
    }
}

// Fused RMSNorm + 64-pt Walsh-Hadamard Rotation -> FP16 `h_rot_fp16[B, H]` (for H64-INT6 LM-Head!)
// Grid: B CTAs, Block: 256 threads (8 warps). Works for any H % 64 == 0, ZERO dynamic SMEM!
__global__ void __launch_bounds__(256, 4) hydra_eagle_batch_rmsnorm_h64_fp16_kernel(
    const __nv_bfloat16* __restrict__ h_all,      // [B, H]
    const float*         __restrict__ final_nw,   // [H]
    __half*              __restrict__ h_rot_fp16, // [B, H]
    int H, float eps = 1e-6f
) {
    __shared__ float sm_red[8];
    const int b    = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* src = h_all      + static_cast<size_t>(b) * H;
    __half*              dst = h_rot_fp16 + static_cast<size_t>(b) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(src[i]);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm_red[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = sm_red[0];

    const int n_kb = H >> 6;
    for (int kb = warp; kb < n_kb; kb += 8) {
        const int off = (kb << 6) + (lane << 1);
        float a = __bfloat162float(src[off])     * inv * __ldg(final_nw + off);
        float c = __bfloat162float(src[off + 1]) * inv * __ldg(final_nw + off + 1);
        hydra_wht64_warp(a, c);
        dst[off]     = __float2half(a);
        dst[off + 1] = __float2half(c);
    }
}

// ============================================================================
// Batched Top-K (top_k <= 4) + Exact Online-LSE Stage-1 Kernels (B=1, 4, 8)
//   - Pre-RMSNormed ONCE before launch (zero repeated RMSNorm across vocab CTAs!)
//   - Reads `lm_head` ONCE across all `B` rows!
//   - Per-warp Top-4 & online-LSE kept in SMEM (~1.25-2.5 KiB) -> 0 B reg spills!
//   - Supports optional Context-Copy Logit Bias (`d_copy_mask`, `copy_bias`).
// ============================================================================

// Shared block epilogue: merge 8 warps' Top-4 and online-LSE in SMEM -> write per-block results
template <int kBatch>
__device__ __forceinline__ void hydra_stage1_block_reduce_topk4_lse(
    float (&sm_top_v)[kBatch][8][4],
    int32_t (&sm_top_i)[kBatch][8][4],
    float (&sm_lse_m)[kBatch][8],
    float (&sm_lse_s)[kBatch][8],
    float*   __restrict__ blk_top_val, // [active_B, n_blks, 4]
    int32_t* __restrict__ blk_top_idx, // [active_B, n_blks, 4]
    float*   __restrict__ blk_lse_max, // [active_B, n_blks]
    float*   __restrict__ blk_lse_sum, // [active_B, n_blks]
    int active_B, int n_blks
) {
    const int tid = threadIdx.x;
    if (tid < active_B) {
        const int b = tid;
        float v0 = -FLT_MAX, v1 = -FLT_MAX, v2 = -FLT_MAX, v3 = -FLT_MAX;
        int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
        float gm = -FLT_MAX;
        float gs = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            hydra_lse_combine(gm, gs, sm_lse_m[b][w], sm_lse_s[b][w]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, sm_top_v[b][w][j], sm_top_i[b][w][j]);
            }
        }
        const size_t base4 = (static_cast<size_t>(b) * static_cast<size_t>(n_blks) + static_cast<size_t>(blockIdx.x)) * 4ULL;
        blk_top_val[base4 + 0] = v0; blk_top_idx[base4 + 0] = i0;
        blk_top_val[base4 + 1] = v1; blk_top_idx[base4 + 1] = i1;
        blk_top_val[base4 + 2] = v2; blk_top_idx[base4 + 2] = i2;
        blk_top_val[base4 + 3] = v3; blk_top_idx[base4 + 3] = i3;
        const size_t base1 = static_cast<size_t>(b) * static_cast<size_t>(n_blks) + static_cast<size_t>(blockIdx.x);
        blk_lse_max[base1] = gm;
        blk_lse_sum[base1] = gs;
    }
}

// A) H64-INT6 Batched Top-K Stage-1 (`kBatch` in {1, 4, 8}, works for any H % 64 == 0!)
template <int kBatch>
__global__ void __launch_bounds__(256, 2) hydra_eagle_head_h64_batched_topk_stage1_kernel(
    const __half*   __restrict__ h_rot_fp16,  // [active_B, H] pre-RMSNormed & H64-rotated FP16
    const uint32_t* __restrict__ W_qlo,       // [V_draft, H/8]
    const uint16_t* __restrict__ W_qhi,       // [V_draft, H/8]
    const __half*   __restrict__ W_sc,        // [V_draft, H/64]
    const uint32_t* __restrict__ d_copy_mask, // [ceil(V_draft/32)] nullable bitmask
    float                        copy_bias,   // 0.0f disables
    float*          __restrict__ blk_top_val, // [active_B, n_blks, 4]
    int32_t*        __restrict__ blk_top_idx, // [active_B, n_blks, 4]
    float*          __restrict__ blk_lse_max, // [active_B, n_blks]
    float*          __restrict__ blk_lse_sum, // [active_B, n_blks]
    int H, int V_draft, int active_B, int n_blks
) {
    static_assert(kBatch >= 1 && kBatch <= kMaxHydraHeads, "kBatch in 1..8");
    __shared__ float   sm_top_v[kBatch][8][4];
    __shared__ int32_t sm_top_i[kBatch][8][4];
    __shared__ float   sm_lse_m[kBatch][8];
    __shared__ float   sm_lse_s[kBatch][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            sm_top_v[b][warp][0] = -FLT_MAX; sm_top_i[b][warp][0] = -1;
            sm_top_v[b][warp][1] = -FLT_MAX; sm_top_i[b][warp][1] = -1;
            sm_top_v[b][warp][2] = -FLT_MAX; sm_top_i[b][warp][2] = -1;
            sm_top_v[b][warp][3] = -FLT_MAX; sm_top_i[b][warp][3] = -1;
            sm_lse_m[b][warp] = -FLT_MAX;
            sm_lse_s[b][warp] = 0.0f;
        }
    }

    const int row0    = static_cast<int>(blockIdx.x) * kHydraHeadBlkRows + warp * 4;
    const int h8      = H >> 3;
    const int n_kb64  = H >> 6;
    const __half2 bias = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc::kernels::optc_l2_evict_first_policy();

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row < V_draft) {
            const uint32_t* wlo = W_qlo + static_cast<size_t>(row) * static_cast<size_t>(h8);
            const uint16_t* whi = W_qhi + static_cast<size_t>(row) * static_cast<size_t>(h8);
            const __half*   wsc = W_sc  + static_cast<size_t>(row) * static_cast<size_t>(n_kb64);

            float acc[kBatch];
            #pragma unroll
            for (int b = 0; b < kBatch; ++b) acc[b] = 0.0f;

            for (int k8 = lane; k8 < h8; k8 += 32) {
                const uint32_t lo = optc::kernels::ldg_stream_u32(wlo + k8, l2_pol);
                const uint16_t hi = optc::kernels::ldg_stream_u16(whi + k8, l2_pol);
                const float s     = __half2float(__ldg(wsc + (k8 >> 3)));

                __half2 q[4];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int i0 = p * 2;
                    const int i1 = p * 2 + 1;
                    const uint32_t a0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
                    const uint32_t a1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
                    const uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
                    q[p] = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
                }

                const int k_base = k8 << 3;
                #pragma unroll
                for (int b = 0; b < kBatch; ++b) {
                    const int b_src = (b < active_B) ? b : 0;
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        h_rot_fp16 + static_cast<size_t>(b_src) * H + k_base));
                    const __half2* xv = reinterpret_cast<const __half2*>(&raw);
                    __half2 ha = __hmul2(xv[0], q[0]);
                    ha = __hfma2(xv[1], q[1], ha);
                    ha = __hfma2(xv[2], q[2], ha);
                    ha = __hfma2(xv[3], q[3], ha);
                    const float2 hf = __half22float2(ha);
                    acc[b] = fmaf(hf.x + hf.y, s, acc[b]);
                }
            }

            #pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                float a = acc[b];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
                if (lane == 0 && b < active_B) {
                    a = hydra_apply_copy_bias(a, row, d_copy_mask, copy_bias);
                    hydra_lse_combine(sm_lse_m[b][warp], sm_lse_s[b][warp], a, 1.0f);
                    float v0 = sm_top_v[b][warp][0], v1 = sm_top_v[b][warp][1];
                    float v2 = sm_top_v[b][warp][2], v3 = sm_top_v[b][warp][3];
                    int32_t i0 = sm_top_i[b][warp][0], i1 = sm_top_i[b][warp][1];
                    int32_t i2 = sm_top_i[b][warp][2], i3 = sm_top_i[b][warp][3];
                    hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, a, row);
                    sm_top_v[b][warp][0] = v0; sm_top_i[b][warp][0] = i0;
                    sm_top_v[b][warp][1] = v1; sm_top_i[b][warp][1] = i1;
                    sm_top_v[b][warp][2] = v2; sm_top_i[b][warp][2] = i2;
                    sm_top_v[b][warp][3] = v3; sm_top_i[b][warp][3] = i3;
                }
            }
        }
    }
    __syncthreads();
    hydra_stage1_block_reduce_topk4_lse<kBatch>(
        sm_top_v, sm_top_i, sm_lse_m, sm_lse_s,
        blk_top_val, blk_top_idx, blk_lse_max, blk_lse_sum, active_B, n_blks);
}

// B) NVFP4 (E2M1 + UE4M3 g16 + FP32 s2) Batched Top-K Stage-1 (`kBatch` in {1, 4, 8}, any H % 16 == 0)
template <int kBatch>
__global__ void __launch_bounds__(256, 2) hydra_eagle_head_nvfp4_batched_topk_stage1_kernel(
    const __half*   __restrict__ h_norm_fp16, // [active_B, H] pre-RMSNormed FP16
    const uint64_t* __restrict__ W_q4,        // [V_draft, H/16]
    const uint8_t*  __restrict__ W_s1,        // [V_draft, H/16] UE4M3
    const float*    __restrict__ W_s2,        // [1] FP32
    const uint32_t* __restrict__ d_copy_mask, // [ceil(V_draft/32)] nullable
    float                        copy_bias,
    float*          __restrict__ blk_top_val, // [active_B, n_blks, 4]
    int32_t*        __restrict__ blk_top_idx, // [active_B, n_blks, 4]
    float*          __restrict__ blk_lse_max, // [active_B, n_blks]
    float*          __restrict__ blk_lse_sum, // [active_B, n_blks]
    int H, int V_draft, int active_B, int n_blks
) {
    static_assert(kBatch >= 1 && kBatch <= kMaxHydraHeads, "kBatch in 1..8");
    __shared__ float   sm_top_v[kBatch][8][4];
    __shared__ int32_t sm_top_i[kBatch][8][4];
    __shared__ float   sm_lse_m[kBatch][8];
    __shared__ float   sm_lse_s[kBatch][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            sm_top_v[b][warp][0] = -FLT_MAX; sm_top_i[b][warp][0] = -1;
            sm_top_v[b][warp][1] = -FLT_MAX; sm_top_i[b][warp][1] = -1;
            sm_top_v[b][warp][2] = -FLT_MAX; sm_top_i[b][warp][2] = -1;
            sm_top_v[b][warp][3] = -FLT_MAX; sm_top_i[b][warp][3] = -1;
            sm_lse_m[b][warp] = -FLT_MAX;
            sm_lse_s[b][warp] = 0.0f;
        }
    }

    const int row0 = static_cast<int>(blockIdx.x) * kHydraHeadBlkRows + warp * 4;
    const int ng   = H >> 4;
    const float s2 = __ldg(W_s2);
    const uint64_t l2_pol = optc::kernels::optc_l2_evict_first_policy();

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row < V_draft) {
            const uint64_t* wq4 = W_q4 + static_cast<size_t>(row) * static_cast<size_t>(ng);
            const uint8_t*  ws1 = W_s1 + static_cast<size_t>(row) * static_cast<size_t>(ng);

            float acc[kBatch];
            #pragma unroll
            for (int b = 0; b < kBatch; ++b) acc[b] = 0.0f;

            for (int g = lane; g < ng; g += 32) {
                const uint64_t q64 = optc::kernels::ldg_stream_u64(wq4 + g, l2_pol);
                const uint8_t  s1b = optc::kernels::ldg_stream_u8(ws1 + g, l2_pol);
                const float sc     = hydra_decode_ue4m3(s1b) * s2;
                const uint32_t qlo = static_cast<uint32_t>(q64 & 0xFFFFFFFFULL);
                const uint32_t qhi = static_cast<uint32_t>(q64 >> 32);

                const __half2 w0 = hydra_decode_e2m1x2_h2(qlo);
                const __half2 w1 = hydra_decode_e2m1x2_h2(qlo >> 8);
                const __half2 w2 = hydra_decode_e2m1x2_h2(qlo >> 16);
                const __half2 w3 = hydra_decode_e2m1x2_h2(qlo >> 24);
                const __half2 w4 = hydra_decode_e2m1x2_h2(qhi);
                const __half2 w5 = hydra_decode_e2m1x2_h2(qhi >> 8);
                const __half2 w6 = hydra_decode_e2m1x2_h2(qhi >> 16);
                const __half2 w7 = hydra_decode_e2m1x2_h2(qhi >> 24);

                const int k_base = g << 4;
                #pragma unroll
                for (int b = 0; b < kBatch; ++b) {
                    const int b_src = (b < active_B) ? b : 0;
                    const __half* xp = h_norm_fp16 + static_cast<size_t>(b_src) * H + k_base;
                    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(xp));
                    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
                    const __half2* x0 = reinterpret_cast<const __half2*>(&r0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&r1);
                    __half2 ha = __hmul2(x0[0], w0);
                    ha = __hfma2(x0[1], w1, ha);
                    ha = __hfma2(x0[2], w2, ha);
                    ha = __hfma2(x0[3], w3, ha);
                    ha = __hfma2(x1[0], w4, ha);
                    ha = __hfma2(x1[1], w5, ha);
                    ha = __hfma2(x1[2], w6, ha);
                    ha = __hfma2(x1[3], w7, ha);
                    const float2 hf = __half22float2(ha);
                    acc[b] = fmaf(hf.x + hf.y, sc, acc[b]);
                }
            }

            #pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                float a = acc[b];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
                if (lane == 0 && b < active_B) {
                    a = hydra_apply_copy_bias(a, row, d_copy_mask, copy_bias);
                    hydra_lse_combine(sm_lse_m[b][warp], sm_lse_s[b][warp], a, 1.0f);
                    float v0 = sm_top_v[b][warp][0], v1 = sm_top_v[b][warp][1];
                    float v2 = sm_top_v[b][warp][2], v3 = sm_top_v[b][warp][3];
                    int32_t i0 = sm_top_i[b][warp][0], i1 = sm_top_i[b][warp][1];
                    int32_t i2 = sm_top_i[b][warp][2], i3 = sm_top_i[b][warp][3];
                    hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, a, row);
                    sm_top_v[b][warp][0] = v0; sm_top_i[b][warp][0] = i0;
                    sm_top_v[b][warp][1] = v1; sm_top_i[b][warp][1] = i1;
                    sm_top_v[b][warp][2] = v2; sm_top_i[b][warp][2] = i2;
                    sm_top_v[b][warp][3] = v3; sm_top_i[b][warp][3] = i3;
                }
            }
        }
    }
    __syncthreads();
    hydra_stage1_block_reduce_topk4_lse<kBatch>(
        sm_top_v, sm_top_i, sm_lse_m, sm_lse_s,
        blk_top_val, blk_top_idx, blk_lse_max, blk_lse_sum, active_B, n_blks);
}

// C) BF16 Batched Top-K Stage-1 (`kBatch` in {1, 4, 8}, pre-RMSNormed ONCE before launch!)
template <int kBatch>
__global__ void __launch_bounds__(256, 2) hydra_eagle_head_bf16_batched_topk_stage1_kernel(
    const __nv_bfloat16* __restrict__ h_norm_bf16, // [active_B, H] pre-RMSNormed BF16
    const __nv_bfloat16* __restrict__ lm_head,     // [V_draft, H] BF16 (read ONCE!)
    const uint32_t*      __restrict__ d_copy_mask, // [ceil(V_draft/32)] nullable
    float                             copy_bias,
    float*               __restrict__ blk_top_val, // [active_B, n_blks, 4]
    int32_t*             __restrict__ blk_top_idx, // [active_B, n_blks, 4]
    float*               __restrict__ blk_lse_max, // [active_B, n_blks]
    float*               __restrict__ blk_lse_sum, // [active_B, n_blks]
    int H, int V_draft, int active_B, int n_blks
) {
    static_assert(kBatch >= 1 && kBatch <= kMaxHydraHeads, "kBatch in 1..8");
    __shared__ float   sm_top_v[kBatch][8][4];
    __shared__ int32_t sm_top_i[kBatch][8][4];
    __shared__ float   sm_lse_m[kBatch][8];
    __shared__ float   sm_lse_s[kBatch][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            sm_top_v[b][warp][0] = -FLT_MAX; sm_top_i[b][warp][0] = -1;
            sm_top_v[b][warp][1] = -FLT_MAX; sm_top_i[b][warp][1] = -1;
            sm_top_v[b][warp][2] = -FLT_MAX; sm_top_i[b][warp][2] = -1;
            sm_top_v[b][warp][3] = -FLT_MAX; sm_top_i[b][warp][3] = -1;
            sm_lse_m[b][warp] = -FLT_MAX;
            sm_lse_s[b][warp] = 0.0f;
        }
    }

    const int row0 = static_cast<int>(blockIdx.x) * kHydraHeadBlkRows + warp * 4;
    const int h8   = H >> 3;
    const uint64_t l2_pol = optc::kernels::optc_l2_evict_first_policy();

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row < V_draft) {
            const __nv_bfloat16* w_row = lm_head + static_cast<size_t>(row) * H;
            float acc[kBatch];
            #pragma unroll
            for (int b = 0; b < kBatch; ++b) acc[b] = 0.0f;

            for (int k8 = lane; k8 < h8; k8 += 32) {
                const int i0 = k8 << 3;
                const uint4 rw = optc::kernels::ldg_stream_u4(reinterpret_cast<const uint4*>(w_row + i0), l2_pol);
                const auto* bw = reinterpret_cast<const __nv_bfloat162*>(&rw);
                const float2 fw0 = __bfloat1622float2(bw[0]);
                const float2 fw1 = __bfloat1622float2(bw[1]);
                const float2 fw2 = __bfloat1622float2(bw[2]);
                const float2 fw3 = __bfloat1622float2(bw[3]);

                #pragma unroll
                for (int b = 0; b < kBatch; ++b) {
                    const int b_src = (b < active_B) ? b : 0;
                    const uint4 rh = __ldg(reinterpret_cast<const uint4*>(
                        h_norm_bf16 + static_cast<size_t>(b_src) * H + i0));
                    const auto* bh = reinterpret_cast<const __nv_bfloat162*>(&rh);
                    const float2 fh0 = __bfloat1622float2(bh[0]);
                    const float2 fh1 = __bfloat1622float2(bh[1]);
                    const float2 fh2 = __bfloat1622float2(bh[2]);
                    const float2 fh3 = __bfloat1622float2(bh[3]);
                    float a = acc[b];
                    a = fmaf(fw0.x, fh0.x, fmaf(fw0.y, fh0.y, a));
                    a = fmaf(fw1.x, fh1.x, fmaf(fw1.y, fh1.y, a));
                    a = fmaf(fw2.x, fh2.x, fmaf(fw2.y, fh2.y, a));
                    a = fmaf(fw3.x, fh3.x, fmaf(fw3.y, fh3.y, a));
                    acc[b] = a;
                }
            }

            #pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                float a = acc[b];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
                if (lane == 0 && b < active_B) {
                    a = hydra_apply_copy_bias(a, row, d_copy_mask, copy_bias);
                    hydra_lse_combine(sm_lse_m[b][warp], sm_lse_s[b][warp], a, 1.0f);
                    float v0 = sm_top_v[b][warp][0], v1 = sm_top_v[b][warp][1];
                    float v2 = sm_top_v[b][warp][2], v3 = sm_top_v[b][warp][3];
                    int32_t i0 = sm_top_i[b][warp][0], i1 = sm_top_i[b][warp][1];
                    int32_t i2 = sm_top_i[b][warp][2], i3 = sm_top_i[b][warp][3];
                    hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, a, row);
                    sm_top_v[b][warp][0] = v0; sm_top_i[b][warp][0] = i0;
                    sm_top_v[b][warp][1] = v1; sm_top_i[b][warp][1] = i1;
                    sm_top_v[b][warp][2] = v2; sm_top_i[b][warp][2] = i2;
                    sm_top_v[b][warp][3] = v3; sm_top_i[b][warp][3] = i3;
                }
            }
        }
    }
    __syncthreads();
    hydra_stage1_block_reduce_topk4_lse<kBatch>(
        sm_top_v, sm_top_i, sm_lse_m, sm_lse_s,
        blk_top_val, blk_top_idx, blk_lse_max, blk_lse_sum, active_B, n_blks);
}

// ============================================================================
// Stage-2 Batched Top-K (top_k <= 4) + Exact log_softmax Reduction Kernel
//   Grid: `active_B` CTAs, Block: 256 threads. 0 B register spills!
// ============================================================================
__global__ void __launch_bounds__(256, 2) hydra_eagle_head_batched_topk_stage2_kernel(
    const float*   __restrict__ blk_top_val,     // [active_B, n_blks, 4]
    const int32_t* __restrict__ blk_top_idx,     // [active_B, n_blks, 4]
    const float*   __restrict__ blk_lse_max,     // [active_B, n_blks]
    const float*   __restrict__ blk_lse_sum,     // [active_B, n_blks]
    const int32_t* __restrict__ draft_vocab_ids, // nullable (identity if null)
    int32_t*       __restrict__ out_tok,         // [active_B, top_k]
    float*         __restrict__ out_logp,        // [active_B, top_k] nullable
    float*         __restrict__ out_logit,       // [active_B, top_k] nullable
    int n_blks, int top_k
) {
    __shared__ float   sm_v[8][4];
    __shared__ int32_t sm_i[8][4];
    __shared__ float   sm_m[8];
    __shared__ float   sm_s[8];

    const int b    = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int eff_k = (top_k < 1) ? 1 : ((top_k > kMaxHydraTopK) ? kMaxHydraTopK : top_k);

    if (n_blks <= 0) {
        if (tid == 0) {
            for (int j = 0; j < eff_k; ++j) {
                out_tok[b * eff_k + j] = 0;
                if (out_logp)  out_logp[b * eff_k + j]  = 0.0f;
                if (out_logit) out_logit[b * eff_k + j] = 0.0f;
            }
        }
        return;
    }

    const size_t base1 = static_cast<size_t>(b) * static_cast<size_t>(n_blks);
    const size_t base4 = base1 * 4ULL;
    const float*   tv_in = blk_top_val + base4;
    const int32_t* ti_in = blk_top_idx + base4;
    const float*   lm_in = blk_lse_max + base1;
    const float*   ls_in = blk_lse_sum + base1;

    float v0 = -FLT_MAX, v1 = -FLT_MAX, v2 = -FLT_MAX, v3 = -FLT_MAX;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    float tm = -FLT_MAX, ts = 0.0f;

    for (int blk = tid; blk < n_blks; blk += 256) {
        hydra_lse_combine(tm, ts, lm_in[blk], ls_in[blk]);
        const size_t o4 = static_cast<size_t>(blk) * 4ULL;
        hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, tv_in[o4 + 0], ti_in[o4 + 0]);
        hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, tv_in[o4 + 1], ti_in[o4 + 1]);
        hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, tv_in[o4 + 2], ti_in[o4 + 2]);
        hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, tv_in[o4 + 3], ti_in[o4 + 3]);
    }

    // Warp reduction for online-LSE and scalar Top-4
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_down_sync(0xffffffffu, tm, o);
        const float os = __shfl_down_sync(0xffffffffu, ts, o);
        hydra_lse_combine(tm, ts, om, os);

        const float ov0 = __shfl_down_sync(0xffffffffu, v0, o);
        const int32_t oi0 = __shfl_down_sync(0xffffffffu, i0, o);
        const float ov1 = __shfl_down_sync(0xffffffffu, v1, o);
        const int32_t oi1 = __shfl_down_sync(0xffffffffu, i1, o);
        const float ov2 = __shfl_down_sync(0xffffffffu, v2, o);
        const int32_t oi2 = __shfl_down_sync(0xffffffffu, i2, o);
        const float ov3 = __shfl_down_sync(0xffffffffu, v3, o);
        const int32_t oi3 = __shfl_down_sync(0xffffffffu, i3, o);
        hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, ov0, oi0);
        hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, ov1, oi1);
        hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, ov2, oi2);
        hydra_topk4_insert_scalar(v0, v1, v2, v3, i0, i1, i2, i3, ov3, oi3);
    }

    if (lane == 0) {
        sm_v[warp][0] = v0; sm_i[warp][0] = i0;
        sm_v[warp][1] = v1; sm_i[warp][1] = i1;
        sm_v[warp][2] = v2; sm_i[warp][2] = i2;
        sm_v[warp][3] = v3; sm_i[warp][3] = i3;
        sm_m[warp] = tm;
        sm_s[warp] = ts;
    }
    __syncthreads();

    if (tid == 0) {
        float fv0 = -FLT_MAX, fv1 = -FLT_MAX, fv2 = -FLT_MAX, fv3 = -FLT_MAX;
        int32_t fi0 = -1, fi1 = -1, fi2 = -1, fi3 = -1;
        float gm = -FLT_MAX, gs = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            hydra_lse_combine(gm, gs, sm_m[w], sm_s[w]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                hydra_topk4_insert_scalar(fv0, fv1, fv2, fv3, fi0, fi1, fi2, fi3, sm_v[w][j], sm_i[w][j]);
            }
        }
        const float lse = (gs > 0.0f) ? (gm + logf(gs)) : 0.0f;
        const float   fvals[4] = {fv0, fv1, fv2, fv3};
        const int32_t fidxs[4] = {fi0, fi1, fi2, fi3};
        for (int j = 0; j < eff_k; ++j) {
            const int32_t row_id = (fidxs[j] >= 0) ? fidxs[j] : 0;
            const int32_t tok_id = (draft_vocab_ids != nullptr) ? __ldg(draft_vocab_ids + row_id) : row_id;
            const float   logit  = (fidxs[j] >= 0) ? fvals[j] : -1e9f;
            const float   logp   = (fidxs[j] >= 0 && gs > 0.0f) ? fminf(0.0f, logit - lse) : -1e9f;
            out_tok[b * eff_k + j] = tok_id;
            if (out_logp)  out_logp[b * eff_k + j]  = logp;
            if (out_logit) out_logit[b * eff_k + j] = logit;
        }
    }
}

// ============================================================================
// High-Level Launchers for Pre-RMSNormed Batched Top-K (BF16 / H64-INT6 / NVFP4)
// ============================================================================

inline void launch_hydra_lm_head_bf16_batched_topk(
    const __nv_bfloat16* h_all,           // [B, H]
    const float*         final_nw,        // [H]
    const __nv_bfloat16* lm_head,         // [V_draft, H]
    const int32_t*       draft_vocab_ids, // nullable
    const uint32_t*      d_copy_mask,     // nullable
    float                copy_bias,
    __nv_bfloat16*       d_h_norm_bf16,   // [B, H] scratch
    float*               d_blk_top_val,   // [B, n_blks, 4]
    int32_t*             d_blk_top_idx,   // [B, n_blks, 4]
    float*               d_blk_lse_max,   // [B, n_blks]
    float*               d_blk_lse_sum,   // [B, n_blks]
    int32_t*             d_out_tok,       // [B, top_k]
    float*               d_out_logp,      // [B, top_k] nullable
    float*               d_out_logit,     // [B, top_k] nullable
    int B, int H, int V_draft, int top_k,
    cudaStream_t stream = nullptr,
    float eps = 1e-6f
) {
    if (B <= 0 || B > kMaxHydraHeads || H <= 0 || (H & 7) != 0 || V_draft <= 0) return;
    hydra_eagle_batch_rmsnorm_kernel<<<B, 256, 0, stream>>>(h_all, final_nw, d_h_norm_bf16, H, eps);
    const int n_blks = (V_draft + kHydraHeadBlkRows - 1) / kHydraHeadBlkRows;
    if (B == 1) {
        hydra_eagle_head_bf16_batched_topk_stage1_kernel<1><<<n_blks, 256, 0, stream>>>(
            d_h_norm_bf16, lm_head, d_copy_mask, copy_bias,
            d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum, H, V_draft, B, n_blks);
    } else if (B <= 4) {
        hydra_eagle_head_bf16_batched_topk_stage1_kernel<4><<<n_blks, 256, 0, stream>>>(
            d_h_norm_bf16, lm_head, d_copy_mask, copy_bias,
            d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum, H, V_draft, B, n_blks);
    } else {
        hydra_eagle_head_bf16_batched_topk_stage1_kernel<8><<<n_blks, 256, 0, stream>>>(
            d_h_norm_bf16, lm_head, d_copy_mask, copy_bias,
            d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum, H, V_draft, B, n_blks);
    }
    hydra_eagle_head_batched_topk_stage2_kernel<<<B, 256, 0, stream>>>(
        d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum,
        draft_vocab_ids, d_out_tok, d_out_logp, d_out_logit, n_blks, top_k);
}

inline void launch_hydra_lm_head_h64_batched_topk(
    const __nv_bfloat16* h_all,           // [B, H]
    const float*         final_nw,        // [H]
    const uint32_t*      W_qlo,           // [V_draft, H/8]
    const uint16_t*      W_qhi,           // [V_draft, H/8]
    const __half*        W_sc,            // [V_draft, H/64]
    const int32_t*       draft_vocab_ids, // nullable
    const uint32_t*      d_copy_mask,     // nullable
    float                copy_bias,
    __half*              d_h_rot_fp16,    // [B, H] scratch
    float*               d_blk_top_val,   // [B, n_blks, 4]
    int32_t*             d_blk_top_idx,   // [B, n_blks, 4]
    float*               d_blk_lse_max,   // [B, n_blks]
    float*               d_blk_lse_sum,   // [B, n_blks]
    int32_t*             d_out_tok,       // [B, top_k]
    float*               d_out_logp,      // [B, top_k] nullable
    float*               d_out_logit,     // [B, top_k] nullable
    int B, int H, int V_draft, int top_k,
    cudaStream_t stream = nullptr,
    float eps = 1e-6f
) {
    if (B <= 0 || B > kMaxHydraHeads || H <= 0 || (H & 63) != 0 || V_draft <= 0) return;
    hydra_eagle_batch_rmsnorm_h64_fp16_kernel<<<B, 256, 0, stream>>>(h_all, final_nw, d_h_rot_fp16, H, eps);
    const int n_blks = (V_draft + kHydraHeadBlkRows - 1) / kHydraHeadBlkRows;
    if (B == 1) {
        hydra_eagle_head_h64_batched_topk_stage1_kernel<1><<<n_blks, 256, 0, stream>>>(
            d_h_rot_fp16, W_qlo, W_qhi, W_sc, d_copy_mask, copy_bias,
            d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum, H, V_draft, B, n_blks);
    } else if (B <= 4) {
        hydra_eagle_head_h64_batched_topk_stage1_kernel<4><<<n_blks, 256, 0, stream>>>(
            d_h_rot_fp16, W_qlo, W_qhi, W_sc, d_copy_mask, copy_bias,
            d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum, H, V_draft, B, n_blks);
    } else {
        hydra_eagle_head_h64_batched_topk_stage1_kernel<8><<<n_blks, 256, 0, stream>>>(
            d_h_rot_fp16, W_qlo, W_qhi, W_sc, d_copy_mask, copy_bias,
            d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum, H, V_draft, B, n_blks);
    }
    hydra_eagle_head_batched_topk_stage2_kernel<<<B, 256, 0, stream>>>(
        d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum,
        draft_vocab_ids, d_out_tok, d_out_logp, d_out_logit, n_blks, top_k);
}

inline void launch_hydra_lm_head_nvfp4_batched_topk(
    const __nv_bfloat16* h_all,           // [B, H]
    const float*         final_nw,        // [H]
    const uint64_t*      W_q4,            // [V_draft, H/16]
    const uint8_t*       W_s1,            // [V_draft, H/16]
    const float*         W_s2,            // [1]
    const int32_t*       draft_vocab_ids, // nullable
    const uint32_t*      d_copy_mask,     // nullable
    float                copy_bias,
    __half*              d_h_norm_fp16,   // [B, H] scratch
    float*               d_blk_top_val,   // [B, n_blks, 4]
    int32_t*             d_blk_top_idx,   // [B, n_blks, 4]
    float*               d_blk_lse_max,   // [B, n_blks]
    float*               d_blk_lse_sum,   // [B, n_blks]
    int32_t*             d_out_tok,       // [B, top_k]
    float*               d_out_logp,      // [B, top_k] nullable
    float*               d_out_logit,     // [B, top_k] nullable
    int B, int H, int V_draft, int top_k,
    cudaStream_t stream = nullptr,
    float eps = 1e-6f
) {
    if (B <= 0 || B > kMaxHydraHeads || H <= 0 || (H & 15) != 0 || V_draft <= 0) return;
    hydra_eagle_batch_rmsnorm_fp16_kernel<<<B, 256, 0, stream>>>(h_all, final_nw, d_h_norm_fp16, H, eps);
    const int n_blks = (V_draft + kHydraHeadBlkRows - 1) / kHydraHeadBlkRows;
    if (B == 1) {
        hydra_eagle_head_nvfp4_batched_topk_stage1_kernel<1><<<n_blks, 256, 0, stream>>>(
            d_h_norm_fp16, W_q4, W_s1, W_s2, d_copy_mask, copy_bias,
            d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum, H, V_draft, B, n_blks);
    } else if (B <= 4) {
        hydra_eagle_head_nvfp4_batched_topk_stage1_kernel<4><<<n_blks, 256, 0, stream>>>(
            d_h_norm_fp16, W_q4, W_s1, W_s2, d_copy_mask, copy_bias,
            d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum, H, V_draft, B, n_blks);
    } else {
        hydra_eagle_head_nvfp4_batched_topk_stage1_kernel<8><<<n_blks, 256, 0, stream>>>(
            d_h_norm_fp16, W_q4, W_s1, W_s2, d_copy_mask, copy_bias,
            d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum, H, V_draft, B, n_blks);
    }
    hydra_eagle_head_batched_topk_stage2_kernel<<<B, 256, 0, stream>>>(
        d_blk_top_val, d_blk_top_idx, d_blk_lse_max, d_blk_lse_sum,
        draft_vocab_ids, d_out_tok, d_out_logp, d_out_logit, n_blks, top_k);
}

// ============================================================================
// Legacy Batched K-Head Top-1 BF16 LM-Head (Retained for Track B4/B7 tests)
// ============================================================================

template <int kHeads>
__global__ void __launch_bounds__(256, 2) hydra_eagle_head_batched_stage1_kernel(
    const __nv_bfloat16* __restrict__ h_norm,   // [kHeads, H] pre-RMSNormed BF16
    const __nv_bfloat16* __restrict__ lm_head,  // [V_draft, H] BF16 (read ONCE!)
    float*               __restrict__ blk_val,  // [kHeads, n_blks]
    int32_t*             __restrict__ blk_idx,  // [kHeads, n_blks]
    int H, int V_draft, int n_blks
) {
    static_assert(kHeads >= 1 && kHeads <= kMaxHydraHeads, "kHeads in 1..8");
    constexpr int kTileH = 256;
    __shared__ __nv_bfloat16 sh_h[kHeads][kTileH];
    __shared__ float sm_bv[kHeads][8];
    __shared__ int32_t sm_bi[kHeads][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const __nv_bfloat16* w_row = (row < V_draft) ? (lm_head + static_cast<size_t>(row) * H) : nullptr;

    float acc[kHeads];
    #pragma unroll
    for (int h = 0; h < kHeads; ++h) acc[h] = 0.0f;

    for (int h0 = 0; h0 < H; h0 += kTileH) {
        const int rem = min(kTileH, H - h0);
        for (int h = 0; h < kHeads; ++h) {
            if (tid < rem) sh_h[h][tid] = h_norm[static_cast<size_t>(h) * H + h0 + tid];
        }
        __syncthreads();

        if (w_row != nullptr) {
            const int tile8 = rem >> 3;
            for (int k = lane; k < tile8; k += 32) {
                const int i0 = k << 3;
                const uint4 rw = __ldg(reinterpret_cast<const uint4*>(w_row + h0 + i0));
                const auto* bw = reinterpret_cast<const __nv_bfloat162*>(&rw);
                float wf[8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 fw = __bfloat1622float2(bw[p]);
                    wf[p * 2 + 0] = fw.x;
                    wf[p * 2 + 1] = fw.y;
                }
                #pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    const uint4 rh = *reinterpret_cast<const uint4*>(&sh_h[h][i0]);
                    const auto* bh = reinterpret_cast<const __nv_bfloat162*>(&rh);
                    float a = acc[h];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 fh = __bfloat1622float2(bh[p]);
                        a = fmaf(wf[p * 2 + 0], fh.x, fmaf(wf[p * 2 + 1], fh.y, a));
                    }
                    acc[h] = a;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        float a = acc[h];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) {
            sm_bv[h][warp] = (row < V_draft) ? a : -FLT_MAX;
            sm_bi[h][warp] = (row < V_draft) ? row : 0;
        }
    }
    __syncthreads();

    if (tid < kHeads) {
        const int h = tid;
        float bv = -FLT_MAX;
        int32_t bi = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_bv[h][w] > bv) { bv = sm_bv[h][w]; bi = sm_bi[h][w]; }
        }
        blk_val[static_cast<size_t>(h) * n_blks + blockIdx.x] = bv;
        blk_idx[static_cast<size_t>(h) * n_blks + blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(256, 2) hydra_eagle_head_batched_stage2_kernel(
    const float*   __restrict__ blk_val,         // [K, n_blks]
    const int32_t* __restrict__ blk_idx,         // [K, n_blks]
    const int32_t* __restrict__ draft_vocab_ids, // nullable
    int32_t*       __restrict__ out_toks,        // [K]
    int n_blks
) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    const int h    = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float*   bv_row = blk_val + static_cast<size_t>(h) * n_blks;
    const int32_t* bi_row = blk_idx + static_cast<size_t>(h) * n_blks;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    if (n_blks <= 0) {
        if (tid == 0) out_toks[h] = 0;
        return;
    }
    for (int i = tid; i < n_blks; i += 256) {
        const float v = bv_row[i];
        if (v > bv) { bv = v; bi = bi_row[i]; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = -FLT_MAX;
        int32_t fi = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_v[w] > fv) { fv = sm_v[w]; fi = sm_i[w]; }
        }
        out_toks[h] = (draft_vocab_ids != nullptr) ? __ldg(draft_vocab_ids + fi) : fi;
    }
}

inline void launch_hydra_batched_lm_head_k8(
    const __nv_bfloat16* h_all,           // [8, H]
    const float*         final_nw,        // [H]
    const __nv_bfloat16* lm_head,         // [V_draft, H]
    const int32_t*       draft_vocab_ids, // nullable
    __nv_bfloat16*       d_h_norm,        // [8, H] scratch
    float*               d_blk_val,       // [8, (V_draft+7)/8]
    int32_t*             d_blk_idx,       // [8, (V_draft+7)/8]
    int32_t*             d_out_toks,      // [8]
    int H, int V_draft,
    cudaStream_t stream = nullptr,
    float eps = 1e-6f
) {
    if (H <= 0 || V_draft <= 0 || (H & 7) != 0) return;
    hydra_eagle_batch_rmsnorm_kernel<<<8, 256, 0, stream>>>(h_all, final_nw, d_h_norm, H, eps);
    const int n_blks = (V_draft + 7) / 8;
    hydra_eagle_head_batched_stage1_kernel<8><<<n_blks, 256, 0, stream>>>(
        d_h_norm, lm_head, d_blk_val, d_blk_idx, H, V_draft, n_blks);
    hydra_eagle_head_batched_stage2_kernel<<<8, 256, 0, stream>>>(
        d_blk_val, d_blk_idx, draft_vocab_ids, d_out_toks, n_blks);
}

} // namespace hydra
} // namespace optc
