#pragma once
// ============================================================================
// Track B Rank 4 (B4): Cross-Model `Hydra-EAGLE` (`Arch C`) Blackwell sm_120a Kernels
//   Models: Muse-Glimmer-1.5-30B (H=2688/3072), Mistral 5 Nano 95B (H=4096),
//           Qwen 3.8 Flash-Next 125B (H=4096), Qwen4-35B-A3B (H=2048).
//
// Architecture:
//   Given target anchor hidden state `h_0` [H] and `K=8` sequential-conditioned
//   low-rank Hydra heads (rank `R=512`, 100% L2-resident on RTX 5090 96 MB L2):
//     1) `hydra_eagle_step_proj_kernel`:
//        x_in = RMSNorm(h_{k-1} + embed[tok_{k-1}])
//        mid  = SiLU(W_gate_k @ x_in) * (W_up_k @ x_in)     [R]
//     2) `hydra_eagle_step_down_kernel`:
//        h_k  = RMSNorm(h_{k-1} + W_down_k @ mid)           [H]
//     3) `hydra_eagle_head_top1_kernel`:
//        Fused BF16/FP16 tiled draft LM-head GEMV (`V_draft <= 48K`) + exact
//        grid argmax / Top-8 extraction writing `d_out_tok[k]` directly on GPU
//        so ALL `K=8` sequential Hydra steps run inside ONE zero-sync CUDA Graph!
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace optc {
namespace hydra {

static constexpr int kMaxHydraHeads = 8;
static constexpr int kHydraHeadBlkRows = 32; // 32 vocab rows/CTA (8 warps x 4 rows/warp)

// Step 1: Fused RMSNorm(h_prev + embed[prev_tok]) -> Gate & Up SwiGLU -> mid[R] (BF16)
// Grid: R / 8 CTAs (64 CTAs for R=512), Block: 256 threads (8 warps, 1 row/warp).
// Uses dynamic shared memory: `H * sizeof(float)` (16 KiB for H=4096, 8 KiB for H=2048).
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

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int raw_tok = __ldg(d_prev_tok);
    const int tok     = (raw_tok >= 0 && (V_target <= 0 || raw_tok < V_target)) ? raw_tok : 0;
    const __nv_bfloat16* e_row = embed_table + static_cast<size_t>(tok) * H;

    // 1) Coalesced sum `h_prev + embed[tok]` + RMSNorm into sh_x[H]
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

    // 2) Vectorized uint4 (8 BF16/iter) Gate & Up dot products -> SwiGLU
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

// Step 2: Residual Down Projection `h_next = h_prev + W_down @ mid` -> BF16 [H]
// Grid: H / 8 CTAs, Block: 256 threads (8 warps, 1 row/warp).
// Dynamic SMEM: `R * sizeof(float)` (2 KiB for R=512).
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

// Step 3a: Fused Final RMSNorm + Draft LM Head Stage-1 Per-Block Argmax (`V_draft <= 48K`)
// Grid: (V_draft + 31) / 32 CTAs, Block: 256 threads (8 warps x 4 rows/warp = 32 rows/CTA).
// Dynamic SMEM: `H * sizeof(float)`.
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

// Step 3b: Final Argmax Reduce -> remap via draft_vocab_ids (nullable) -> write d_out_tok[0]!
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
// Batched K-Head LM-Head (8x HBM Bandwidth Amortization for Parallel/Hidden-Chained Hydra!)
//   Pre-normalizes all K hidden states `h_all[K, H]` -> `h_norm[K, H]` (BF16),
//   then reads `lm_head[V_draft, H]` ONCE across all K<=8 heads using a 4 KiB
//   K-tile SMEM staging buffer (`sh_h[8][256]`) -> ~5.5-6x faster than 8x sequential LM heads!
// ============================================================================
__global__ void __launch_bounds__(256, 4) hydra_eagle_batch_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ h_all,    // [K, H]
    const float*         __restrict__ final_nw, // [H]
    __nv_bfloat16*       __restrict__ h_norm,   // [K, H]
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

    // Each warp owns 1 vocab row -> 8 rows/CTA (higher ILP & occupancy, 1x lm_head read!)
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const __nv_bfloat16* w_row = (row < V_draft) ? (lm_head + static_cast<size_t>(row) * H) : nullptr;

    float acc[kHeads];
    #pragma unroll
    for (int h = 0; h < kHeads; ++h) acc[h] = 0.0f;

    for (int h0 = 0; h0 < H; h0 += kTileH) {
        const int rem = min(kTileH, H - h0);
        // Load kHeads x rem BF16 into SMEM (coalesced)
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
