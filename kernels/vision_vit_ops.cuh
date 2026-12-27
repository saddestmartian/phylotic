#pragma once
// Track D4 — Blackwell sm_120a Vision Transformer (ViT) Kernels (`vision_vit_ops.cuh`)
// Supports all 3 multimodal ViT families:
//   1. `muse_vision` (SigLIP): 2D bilinear-interpolated abs pos-embed, LayerNorm, GELU MLP, 2-layer MLP projector
//   2. `pixtral`     (Mistral): 2D interleaved RoPE, RMSNorm, SwiGLU MLP, optional patch_merge + 2-layer projector
//   3. `qwen_vl`     (Qwen-VL/3.8/4): 2D split RoPE, LayerNorm/RMSNorm, GELU/SwiGLU MLP, 2x2 spatial merger MLP
//
// Invariants:
//   - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads (`nvcc -Xptxas=-v`)
//   - 0 `(LDG|STG|LDGSTS) [R+UR]` SASS traps (`scripts/check_ptxas_gate.py --check-sass`)
//   - Deterministic bit-exact execution (zero atomics, fixed reduction order)
//   - Multi-image variable-resolution batches in a single block-diagonal `cu_seqlens` attention launch
//   - Native support for both BF16 and FP16 `.jane` vision weights, producing BF16 `[N_vis_tokens, H_text]`

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace optc::kernels {

enum class VitActMode : int32_t {
    NONE       = 0,
    GELU_TANH  = 1,
    SILU       = 2,
    GELU_EXACT = 3,
};

enum class VitRopeMode : int32_t {
    QWEN_VL_SPLIT       = 0, // HF Qwen-VL: emb=cat([h,w,h,w]), rotate_half (j, j+D/2), inv_freq=theta^(-2k/(D/2))
    PIXTRAL_INTERLEAVED = 1, // HF Pixtral: freqs=cat([h*f[::2],w*f[1::2]]), rotate_half (j, j+D/2), inv_freq=theta^(-2*(2k|2k+1)/D)
};

namespace vit_detail {

template <typename T>
__device__ __forceinline__ float load_weight_f32(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_weight_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx) {
    return __bfloat162float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_weight_f32<__half>(const __half* ptr, int64_t idx) {
    return __half2float(ptr[idx]);
}

__device__ __forceinline__ float apply_vit_act(float x, int32_t act_mode) {
    if (act_mode == static_cast<int32_t>(VitActMode::GELU_TANH)) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float x3 = x * x * x;
        const float inner = kSqrt2OverPi * (x + 0.044715f * x3);
        return 0.5f * x * (1.0f + tanhf(inner));
    }
    if (act_mode == static_cast<int32_t>(VitActMode::SILU)) {
        return x / (1.0f + expf(-x));
    }
    if (act_mode == static_cast<int32_t>(VitActMode::GELU_EXACT)) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
    }
    return x;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

} // namespace vit_detail

// ============================================================================
// 1. Tiled Shared-Memory BF16/FP16 Linear / GEMM (+ Optional Bias, Act, Residual)
//    Y[M, N] = Act(X[M, K] @ W[N, K]^T + bias[N]) + (Res ? Res[M, N] : 0)
//    Tile: BM=32, BN=32, BK=32, 256 threads (16x16), 2x2 outputs/thread.
//    Static SMEM: 2 * 32 * 33 * 4 B = 8,448 B (0 spills, arbitrary M/N/K).
// ============================================================================
template <typename WeightT, int32_t ACT_MODE, bool ADD_RESIDUAL>
__global__ __launch_bounds__(256, 4)
void vit_linear_tiled_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K]
    const WeightT* __restrict__       W,     // [N, K]
    const float* __restrict__         bias,  // [N] or nullptr
    const __nv_bfloat16* __restrict__ res,   // [M, N] or nullptr (used if ADD_RESIDUAL)
    __nv_bfloat16* __restrict__       Y,     // [M, N]
    int32_t M, int32_t N, int32_t K)
{
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 32;

    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];

    const int tx = static_cast<int>(threadIdx.x); // 0..15
    const int ty = static_cast<int>(threadIdx.y); // 0..15
    const int tid = ty * 16 + tx;                 // 0..255

    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int n_base = static_cast<int>(blockIdx.x) * BN;

    // 4 loads per thread per K tile: 256 threads * 4 = 1024 = 32 * 32
    const int load_r_base = tid >> 3;      // 0..31 (row within tile)
    const int load_c_base = (tid & 7) * 4; // 0, 4, 8, 12, 16, 20, 24, 28

    const int g_m = m_base + load_r_base;
    const int g_n = n_base + load_r_base;

    const __nv_bfloat16* x_row = (g_m < M) ? (X + static_cast<int64_t>(g_m) * K) : nullptr;
    const WeightT*       w_row = (g_n < N) ? (W + static_cast<int64_t>(g_n) * K) : nullptr;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    const int m0 = ty * 2;
    const int n0 = tx * 2;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kc = k0 + load_c_base;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k_idx = kc + j;
            sA[load_r_base][load_c_base + j] =
                (x_row != nullptr && k_idx < K) ? __bfloat162float(x_row[k_idx]) : 0.0f;
            sB[load_r_base][load_c_base + j] =
                (w_row != nullptr && k_idx < K) ? vit_detail::load_weight_f32<WeightT>(w_row, k_idx) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float a0 = sA[m0 + 0][kk];
            const float a1 = sA[m0 + 1][kk];
            const float b0 = sB[n0 + 0][kk];
            const float b1 = sB[n0 + 1][kk];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }

    const int out_m0 = m_base + m0;
    const int out_m1 = out_m0 + 1;
    const int out_n0 = n_base + n0;
    const int out_n1 = out_n0 + 1;

    const float b0_val = (bias != nullptr && out_n0 < N) ? bias[out_n0] : 0.0f;
    const float b1_val = (bias != nullptr && out_n1 < N) ? bias[out_n1] : 0.0f;

    auto finish_elem = [](float acc, float bv, const __nv_bfloat16* r_ptr, int64_t idx) -> __nv_bfloat16 {
        float v = acc + bv;
        if constexpr (ACT_MODE != static_cast<int32_t>(VitActMode::NONE)) {
            v = vit_detail::apply_vit_act(v, ACT_MODE);
        }
        if constexpr (ADD_RESIDUAL) {
            if (r_ptr != nullptr) v += __bfloat162float(r_ptr[idx]);
        }
        return __float2bfloat16(v);
    };

    if (out_m0 < M) {
        const int64_t row_off = static_cast<int64_t>(out_m0) * N;
        if (out_n0 < N) Y[row_off + out_n0] = finish_elem(c00, b0_val, res, row_off + out_n0);
        if (out_n1 < N) Y[row_off + out_n1] = finish_elem(c01, b1_val, res, row_off + out_n1);
    }
    if (out_m1 < M) {
        const int64_t row_off = static_cast<int64_t>(out_m1) * N;
        if (out_n0 < N) Y[row_off + out_n0] = finish_elem(c10, b0_val, res, row_off + out_n0);
        if (out_n1 < N) Y[row_off + out_n1] = finish_elem(c11, b1_val, res, row_off + out_n1);
    }
}

template <typename WeightT>
inline void launch_vit_linear(
    const __nv_bfloat16* X,
    const WeightT* W,
    const float* bias,
    const __nv_bfloat16* res,
    __nv_bfloat16* Y,
    int32_t M, int32_t N, int32_t K,
    VitActMode act,
    bool add_residual,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 block(16, 16);
    dim3 grid((N + 31) / 32, (M + 31) / 32);

    if (add_residual) {
        switch (act) {
            case VitActMode::GELU_TANH:
                vit_linear_tiled_kernel<WeightT, 1, true><<<grid, block, 0, stream>>>(X, W, bias, res, Y, M, N, K);
                return;
            case VitActMode::SILU:
                vit_linear_tiled_kernel<WeightT, 2, true><<<grid, block, 0, stream>>>(X, W, bias, res, Y, M, N, K);
                return;
            case VitActMode::GELU_EXACT:
                vit_linear_tiled_kernel<WeightT, 3, true><<<grid, block, 0, stream>>>(X, W, bias, res, Y, M, N, K);
                return;
            default:
                vit_linear_tiled_kernel<WeightT, 0, true><<<grid, block, 0, stream>>>(X, W, bias, res, Y, M, N, K);
                return;
        }
    } else {
        switch (act) {
            case VitActMode::GELU_TANH:
                vit_linear_tiled_kernel<WeightT, 1, false><<<grid, block, 0, stream>>>(X, W, bias, nullptr, Y, M, N, K);
                return;
            case VitActMode::SILU:
                vit_linear_tiled_kernel<WeightT, 2, false><<<grid, block, 0, stream>>>(X, W, bias, nullptr, Y, M, N, K);
                return;
            case VitActMode::GELU_EXACT:
                vit_linear_tiled_kernel<WeightT, 3, false><<<grid, block, 0, stream>>>(X, W, bias, nullptr, Y, M, N, K);
                return;
            default:
                vit_linear_tiled_kernel<WeightT, 0, false><<<grid, block, 0, stream>>>(X, W, bias, nullptr, Y, M, N, K);
                return;
        }
    }
}

// ============================================================================
// 2. LayerNorm & RMSNorm (FP32 stats, arbitrary hidden dim H, 0 spills)
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void vit_layernorm_bf16_kernel(
    const __nv_bfloat16*              X,      // [N_tok, H] (may alias Y for in-place norm)
    const float* __restrict__         weight, // [H]
    const float* __restrict__         bias,   // [H] or nullptr
    __nv_bfloat16*                    Y,      // [N_tok, H]
    int32_t N_tok, int32_t H, float eps)
{
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N_tok) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x_row = X + static_cast<int64_t>(tok) * H;
    __nv_bfloat16*       y_row = Y + static_cast<int64_t>(tok) * H;

    float sum = 0.0f;
    for (int i = tid; i < H; i += 256) {
        sum += __bfloat162float(x_row[i]);
    }
    sum = vit_detail::warp_sum_f32(sum);

    __shared__ float sm[8];
    if (lane == 0) sm[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = vit_detail::warp_sum_f32(v);
        if (lane == 0) sm[0] = v / static_cast<float>(H);
    }
    __syncthreads();
    const float mean = sm[0];
    __syncthreads();

    float var = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float d = __bfloat162float(x_row[i]) - mean;
        var = fmaf(d, d, var);
    }
    var = vit_detail::warp_sum_f32(var);
    if (lane == 0) sm[warp_id] = var;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = vit_detail::warp_sum_f32(v);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_std = sm[0];

    for (int i = tid; i < H; i += 256) {
        const float x_n = (__bfloat162float(x_row[i]) - mean) * inv_std;
        const float w_v = (weight != nullptr) ? weight[i] : 1.0f;
        const float b_v = (bias != nullptr) ? bias[i] : 0.0f;
        y_row[i] = __float2bfloat16(fmaf(x_n, w_v, b_v));
    }
}

static __global__ __launch_bounds__(256, 4)
void vit_rmsnorm_bf16_kernel(
    const __nv_bfloat16*              X,      // [N_tok, H] (may alias Y for in-place norm)
    const float* __restrict__         weight, // [H]
    __nv_bfloat16*                    Y,      // [N_tok, H]
    int32_t N_tok, int32_t H, float eps)
{
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N_tok) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x_row = X + static_cast<int64_t>(tok) * H;
    __nv_bfloat16*       y_row = Y + static_cast<int64_t>(tok) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(x_row[i]);
        ss = fmaf(v, v, ss);
    }
    ss = vit_detail::warp_sum_f32(ss);

    __shared__ float sm[8];
    if (lane == 0) sm[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = vit_detail::warp_sum_f32(v);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];

    for (int i = tid; i < H; i += 256) {
        const float w_v = (weight != nullptr) ? weight[i] : 1.0f;
        y_row[i] = __float2bfloat16(__bfloat162float(x_row[i]) * inv_rms * w_v);
    }
}

// ============================================================================
// 3. Bilinear-Interpolated 2D Absolute Positional Embedding (Muse Vision / SigLIP)
//    pos_embed: [G_src * G_src, H] (WeightT = BF16 or FP16).
//    Supports exact direct add when (gh == G_src && gw == G_src), and exact
//    align-corners-false 2D bilinear interpolation for arbitrary (gh, gw).
// ============================================================================
template <typename WeightT>
__global__ __launch_bounds__(256, 4)
void vit_add_2d_abs_pos_embed_kernel(
    __nv_bfloat16* __restrict__   X,          // [total_tokens, H] (updated in-place)
    const WeightT* __restrict__   pos_embed,  // [G_src * G_src, H]
    const int32_t* __restrict__   cu_seqlens, // [num_images + 1]
    const int32_t* __restrict__   grid_thw,   // [num_images * 3]
    const int32_t* __restrict__   pos_hw,     // [total_tokens * 2]
    int32_t G_src, int32_t H, int32_t num_images)
{
    const int img_id = static_cast<int>(blockIdx.y);
    if (img_id >= num_images) return;

    const int seg_start = cu_seqlens[img_id];
    const int seg_end   = cu_seqlens[img_id + 1];
    const int tok = seg_start + static_cast<int>(blockIdx.x);
    if (tok >= seg_end) return;

    const int gh = grid_thw[img_id * 3 + 1];
    const int gw = grid_thw[img_id * 3 + 2];
    const int py = pos_hw[static_cast<int64_t>(tok) * 2 + 0];
    const int px = pos_hw[static_cast<int64_t>(tok) * 2 + 1];

    __nv_bfloat16* x_row = X + static_cast<int64_t>(tok) * H;
    const int tid = static_cast<int>(threadIdx.x);

    if (gh == G_src && gw == G_src) {
        const WeightT* p_row = pos_embed + static_cast<int64_t>(py * G_src + px) * H;
        for (int c = tid; c < H; c += 256) {
            const float v = __bfloat162float(x_row[c]) + vit_detail::load_weight_f32<WeightT>(p_row, c);
            x_row[c] = __float2bfloat16(v);
        }
        return;
    }

    float sy = (static_cast<float>(py) + 0.5f) * (static_cast<float>(G_src) / static_cast<float>(gh)) - 0.5f;
    float sx = (static_cast<float>(px) + 0.5f) * (static_cast<float>(G_src) / static_cast<float>(gw)) - 0.5f;
    sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(G_src - 1));
    sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(G_src - 1));

    const int y0 = static_cast<int>(floorf(sy));
    const int x0 = static_cast<int>(floorf(sx));
    const int y1 = (y0 + 1 < G_src) ? (y0 + 1) : (G_src - 1);
    const int x1 = (x0 + 1 < G_src) ? (x0 + 1) : (G_src - 1);

    const float wy1 = sy - static_cast<float>(y0);
    const float wx1 = sx - static_cast<float>(x0);
    const float w00 = (1.0f - wy1) * (1.0f - wx1);
    const float w01 = (1.0f - wy1) * wx1;
    const float w10 = wy1 * (1.0f - wx1);
    const float w11 = wy1 * wx1;

    const WeightT* p00 = pos_embed + static_cast<int64_t>(y0 * G_src + x0) * H;
    const WeightT* p01 = pos_embed + static_cast<int64_t>(y0 * G_src + x1) * H;
    const WeightT* p10 = pos_embed + static_cast<int64_t>(y1 * G_src + x0) * H;
    const WeightT* p11 = pos_embed + static_cast<int64_t>(y1 * G_src + x1) * H;

    for (int c = tid; c < H; c += 256) {
        const float pe = w00 * vit_detail::load_weight_f32<WeightT>(p00, c) +
                         w01 * vit_detail::load_weight_f32<WeightT>(p01, c) +
                         w10 * vit_detail::load_weight_f32<WeightT>(p10, c) +
                         w11 * vit_detail::load_weight_f32<WeightT>(p11, c);
        x_row[c] = __float2bfloat16(__bfloat162float(x_row[c]) + pe);
    }
}

// ============================================================================
// 4. 2D Rotary Positional Embedding on Fused QKV[N_tok, 3 * H] (Pixtral & Qwen-VL)
//    Rotates Q (offset 0) and K (offset H) in-place using per-token (row, col) pos_hw.
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void vit_apply_2d_rope_qkv_kernel(
    __nv_bfloat16* __restrict__ QKV,      // [N_tok, 3 * H]
    const int32_t* __restrict__ pos_hw,   // [N_tok * 2]
    int32_t N_tok, int32_t n_heads, int32_t head_dim,
    float rope_theta, int32_t rope_mode)
{
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N_tok) return;

    const int H = n_heads * head_dim;
    const int half_d = head_dim >> 1;
    const int quarter_d = head_dim >> 2;
    if (quarter_d <= 0) return;

    const float pos_y = static_cast<float>(pos_hw[static_cast<int64_t>(tok) * 2 + 0]);
    const float pos_x = static_cast<float>(pos_hw[static_cast<int64_t>(tok) * 2 + 1]);

    const int total_pairs = n_heads * half_d;
    const int64_t base_q = static_cast<int64_t>(tok) * (3 * H);
    const int64_t base_k = base_q + H;

    for (int idx = static_cast<int>(threadIdx.x); idx < total_pairs; idx += 256) {
        const int h = idx / half_d;
        const int j = idx - h * half_d; // 0 .. half_d - 1

        const bool is_w = (j >= quarter_d);
        const int k = is_w ? (j - quarter_d) : j;
        float inv_freq = 0.0f;

        if (rope_mode == static_cast<int32_t>(VitRopeMode::QWEN_VL_SPLIT)) {
            // Upstream HF Qwen2/2.5/3-VL: emb = cat([freqs_h, freqs_w, freqs_h, freqs_w]) with rotate_half:
            //   - 0 <= k < quarter_d: pair (k, k + half_d) with H-freq theta^(-2*k / half_d)
            //   - 0 <= k < quarter_d: pair (quarter_d + k, quarter_d + k + half_d) with W-freq theta^(-2*k / half_d)
            inv_freq = powf(rope_theta, -static_cast<float>(2 * k) / static_cast<float>(half_d));
        } else {
            // Upstream HF Pixtral: freqs = cat([outer(h, inv_freq[::2]), outer(w, inv_freq[1::2])]),
            // emb = cat([freqs, freqs]) with rotate_half pairs (j, j + half_d):
            //   - H uses inv_freq[2*k]   = theta^(-2*(2*k) / head_dim)
            //   - W uses inv_freq[2*k+1] = theta^(-2*(2*k+1) / head_dim)
            const int freq_idx = is_w ? (2 * k + 1) : (2 * k);
            inv_freq = powf(rope_theta, -static_cast<float>(2 * freq_idx) / static_cast<float>(head_dim));
        }
        const float angle = (is_w ? pos_x : pos_y) * inv_freq;
        const int d0 = j;
        const int d1 = j + half_d;

        float s = 0.0f, c = 0.0f;
        __sincosf(angle, &s, &c);

        const int64_t h_off = static_cast<int64_t>(h) * head_dim;
        // Rotate Q
        {
            const float q0 = __bfloat162float(QKV[base_q + h_off + d0]);
            const float q1 = __bfloat162float(QKV[base_q + h_off + d1]);
            QKV[base_q + h_off + d0] = __float2bfloat16(fmaf(q0, c, -q1 * s));
            QKV[base_q + h_off + d1] = __float2bfloat16(fmaf(q0, s,  q1 * c));
        }
        // Rotate K
        {
            const float k0 = __bfloat162float(QKV[base_k + h_off + d0]);
            const float k1 = __bfloat162float(QKV[base_k + h_off + d1]);
            QKV[base_k + h_off + d0] = __float2bfloat16(fmaf(k0, c, -k1 * s));
            QKV[base_k + h_off + d1] = __float2bfloat16(fmaf(k0, s,  k1 * c));
        }
    }
}

// ============================================================================
// 5. Bidirectional Multi-Image Block-Diagonal Flash-Style ViT Self-Attention
//    Reads Q, K, V directly from fused QKV[total_tokens, 3 * H].
//    Grid: (max_q_tiles, n_heads, num_images), Block: 128 threads (4 warps).
//    Each warp computes 1 query token strictly attending over [seg_start, seg_end)
//    of `img_id = blockIdx.z` (0 cross-image leakage, single launch for all images).
//    Static SMEM: MAX_D=128 -> 16 KiB; MAX_D=256 -> 32 KiB. 0 spills!
// ============================================================================
template <int MAX_D>
__global__ __launch_bounds__(128, 2)
void vit_flash_attn_varlen_bf16_kernel(
    const __nv_bfloat16* __restrict__ QKV,        // [total_tokens, 3 * H]
    const int32_t* __restrict__       cu_seqlens, // [num_images + 1]
    __nv_bfloat16* __restrict__       O,          // [total_tokens, H]
    int32_t n_heads, int32_t head_dim, int32_t num_images, float scale)
{
    constexpr int BK = 32;
    constexpr int ELEMS = MAX_D / 32; // 4 for MAX_D=128, 8 for MAX_D=256

    const int img_id = static_cast<int>(blockIdx.z);
    if (img_id >= num_images) return;

    const int seg_start = cu_seqlens[img_id];
    const int seg_end   = cu_seqlens[img_id + 1];
    const int q_base    = seg_start + static_cast<int>(blockIdx.x) * 4;
    if (q_base >= seg_end) return; // Entire CTA out of range for this shorter image

    const int head_id = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..3
    const int lane    = tid & 31; // 0..31

    const int H          = n_heads * head_dim;
    const int64_t stride = static_cast<int64_t>(3) * H;
    const int64_t h_off  = static_cast<int64_t>(head_id) * head_dim;

    const int q_tok = q_base + warp_id;
    const bool q_valid = (q_tok < seg_end);

    float q_r[ELEMS];
    float o_r[ELEMS];
    #pragma unroll
    for (int r = 0; r < ELEMS; ++r) {
        q_r[r] = 0.0f;
        o_r[r] = 0.0f;
    }

    if (q_valid) {
        const __nv_bfloat16* q_ptr = QKV + static_cast<int64_t>(q_tok) * stride + h_off;
        #pragma unroll
        for (int r = 0; r < ELEMS; ++r) {
            const int d = lane + r * 32;
            if (d < head_dim) {
                q_r[r] = __bfloat162float(q_ptr[d]);
            }
        }
    }

    __shared__ __nv_bfloat16 sK[BK][MAX_D];
    __shared__ __nv_bfloat16 sV[BK][MAX_D];
    const __nv_bfloat16 bf16_zero = __float2bfloat16(0.0f);

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int k_tile = seg_start; k_tile < seg_end; k_tile += BK) {
        const int tile_len = ((seg_end - k_tile) < BK) ? (seg_end - k_tile) : BK;

        // Cooperative coalesced load of [tile_len, head_dim] into sK and sV
        for (int j = warp_id; j < BK; j += 4) {
            const int k_tok = k_tile + j;
            if (k_tok < seg_end) {
                const __nv_bfloat16* k_ptr = QKV + static_cast<int64_t>(k_tok) * stride + H + h_off;
                const __nv_bfloat16* v_ptr = k_ptr + H;
                #pragma unroll
                for (int r = 0; r < ELEMS; ++r) {
                    const int d = lane + r * 32;
                    sK[j][d] = (d < head_dim) ? k_ptr[d] : bf16_zero;
                    sV[j][d] = (d < head_dim) ? v_ptr[d] : bf16_zero;
                }
            }
        }
        __syncthreads();

        if (q_valid) {
            for (int j = 0; j < tile_len; ++j) {
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < ELEMS; ++r) {
                    dot = fmaf(q_r[r], __bfloat162float(sK[j][lane + r * 32]), dot);
                }
                dot = vit_detail::warp_sum_f32(dot);
                const float score = dot * scale;
                const float m_new = fmaxf(m_i, score);
                const float alpha = __expf(m_i - m_new);
                const float p     = __expf(score - m_new);
                l_i = fmaf(l_i, alpha, p);
                m_i = m_new;
                #pragma unroll
                for (int r = 0; r < ELEMS; ++r) {
                    o_r[r] = fmaf(o_r[r], alpha, p * __bfloat162float(sV[j][lane + r * 32]));
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* o_ptr = O + static_cast<int64_t>(q_tok) * H + h_off;
        #pragma unroll
        for (int r = 0; r < ELEMS; ++r) {
            const int d = lane + r * 32;
            if (d < head_dim) {
                o_ptr[d] = __float2bfloat16(o_r[r] * inv_l);
            }
        }
    }
}

inline bool launch_vit_flash_attn_varlen(
    const __nv_bfloat16* QKV,
    const int32_t* d_cu_seqlens,
    __nv_bfloat16* O,
    int32_t n_heads, int32_t head_dim,
    int32_t num_images, int32_t max_seqlen,
    cudaStream_t stream)
{
    if (num_images <= 0 || max_seqlen <= 0 || n_heads <= 0 || head_dim <= 0) return false;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    dim3 block(128);
    dim3 grid((max_seqlen + 3) / 4, n_heads, num_images);
    if (head_dim <= 128) {
        vit_flash_attn_varlen_bf16_kernel<128><<<grid, block, 0, stream>>>(
            QKV, d_cu_seqlens, O, n_heads, head_dim, num_images, scale);
        return true;
    }
    if (head_dim <= 256) {
        vit_flash_attn_varlen_bf16_kernel<256><<<grid, block, 0, stream>>>(
            QKV, d_cu_seqlens, O, n_heads, head_dim, num_images, scale);
        return true;
    }
    return false;
}

// ============================================================================
// 6. SwiGLU Activation on Fused Gate+Up [N_tok, 2 * I] -> [N_tok, I]
// ============================================================================
static __global__ __launch_bounds__(256, 4)
void vit_swiglu_gate_up_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [N_tok, 2 * I]
    __nv_bfloat16* __restrict__       out,     // [N_tok, I]
    int32_t N_tok, int32_t I)
{
    const int tok = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (tok >= N_tok || col >= I) return;

    const int64_t row_in  = static_cast<int64_t>(tok) * (2 * I);
    const int64_t row_out = static_cast<int64_t>(tok) * I;
    const float g = __bfloat162float(gate_up[row_in + col]);
    const float u = __bfloat162float(gate_up[row_in + I + col]);
    const float silu_g = g / (1.0f + expf(-g));
    out[row_out + col] = __float2bfloat16(silu_g * u);
}

inline void launch_vit_swiglu_gate_up(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int32_t N_tok, int32_t I,
    cudaStream_t stream)
{
    if (N_tok <= 0 || I <= 0) return;
    dim3 block(256);
    dim3 grid(N_tok, (I + 255) / 256);
    vit_swiglu_gate_up_bf16_kernel<<<grid, block, 0, stream>>>(gate_up, out, N_tok, I);
}

} // namespace optc::kernels
