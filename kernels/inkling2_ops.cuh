#pragma once
// Phylotic Runner #5 — Inkling-2-Mini (Looped MoE) Blackwell sm_120a CUDA Kernels (`kernels/inkling2_ops.cuh`)
// Target: RTX 5090 (sm_120a, CUDA 13.2), 0B register spills, 100% CUDA-graphable (zero host sync).
//
// Implements all Inkling-2-Mini specific primitives:
//   1. Embed gather + weighted RMSNorm (`w * rms(x)`), unweighted RMSNorm
//   2. Block Attention Residuals (`AttnRes`, 1/3/4-query softmax over <= 6 normalized block states)
//   3. Cross-Pass Loop Message Gate (`(1 - tanh(fg)) * h + tanh(mg) * m` with optional fused RMSNorm)
//   4. Per-head Scaled L2 Clip + optional LogScale (full layers), K L2 Clip, V Unweighted RMSNorm
//   5. Static & Dynamic Causal Short Conv1d (k=4, ring state [C, 3], residual + 1/sqrt(5) or 1/sqrt(9))
//   6. SWA-1024 & Full-Attention Decode + Prefill with on-the-fly RelPosBias + per-token sink logit
//      (supports both BF16 and FP8-E4M3 KV caches; ZERO RoPE!)
//   7. Sigmoid Top-8 Router (`e_score_correction_bias`, `route_scale=8.0`)
//   8. Native Blackwell NVFP4 (`L0..19`, `cvt.rn.f16x2.e2m1x2`) & MXFP8 (`L20..23`, `cvt.rn.f16x2.e4m3x2` + UE8M0)
//      Grouped MoE with fused `SiTU-GLU`: `4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25)`
//   9. Unpadded FP8-E4M3 LM Head (`V_unpad=200058`) with `30*tanh(logit/30)` softcapping

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace optc::inkling2 {

static constexpr int kWarp = 32;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem_w) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem_w[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem_w[threadIdx.x] : 0.0f;
    if (wid == 0) {
        tot = warp_sum(tot);
        if (lane == 0) smem_w[0] = tot;
    }
    __syncthreads();
    return smem_w[0];
}

__device__ __forceinline__ float fast_fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 x;
    x.__x = b;
    return static_cast<float>(x);
}

__device__ __forceinline__ uint8_t fast_f32_to_fp8_e4m3(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    __nv_fp8_e4m3 x(v);
    return x.__x;
}

__device__ __forceinline__ float2 cvt_e2m1x2_f32(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t out_h2;
    uint16_t in_u16 = static_cast<uint16_t>(packed);
    asm("{ .reg .b8 __b0, __b1;           \n"
        "  mov.b16 {__b0, __b1}, %1;      \n"
        "  cvt.rn.f16x2.e2m1x2 %0, __b0; }\n"
        : "=r"(out_h2) : "h"(in_u16));
    __half2 h2 = *reinterpret_cast<const __half2*>(&out_h2);
    return __half22float2(h2);
#else
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return make_float2(kLut[packed & 0x0F], kLut[(packed >> 4) & 0x0F]);
#endif
}

__device__ __forceinline__ float2 cvt_e4m3x2_f32(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out_h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_h2) : "h"(packed));
    __half2 h2 = *reinterpret_cast<const __half2*>(&out_h2);
    return __half22float2(h2);
#else
    return make_float2(fast_fp8_e4m3_to_f32(packed & 0xFF), fast_fp8_e4m3_to_f32(packed >> 8));
#endif
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return ldexpf(1.0f, -127);
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

// ============================================================================
// 1. Embed + RMSNorm & Standard Weighted RMSNorm (`w * rms(x)`)
// ============================================================================
__global__ void inkling2_embed_rmsnorm_kernel(
    const int32_t*       __restrict__ token_ids,   // [T]
    const __nv_bfloat16* __restrict__ embed_w,     // [V, H]
    const float*         __restrict__ norm_w,      // [H]
    __nv_bfloat16*       __restrict__ out,         // [T, H]
    int H, float eps
) {
    __shared__ float s_w[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t id = token_ids[t];
    const __nv_bfloat16* row = embed_w + static_cast<size_t>(id) * H;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(H) + eps);
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(row[i]) * inv * norm_w[i];
        dst[i] = __float2bfloat16(v);
    }
}

__global__ void inkling2_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,      // [T, H]
    const float*         __restrict__ w,      // [H]
    __nv_bfloat16*       __restrict__ out,    // [T, H]
    int H, float eps
) {
    __shared__ float s_w[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* src = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(src[i]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(H) + eps);
    for (int i = tid; i < H; i += blockDim.x) {
        dst[i] = __float2bfloat16(__bfloat162float(src[i]) * inv * w[i]);
    }
}

// Residual add: out[i] = a[i] + b[i] (BF16)
__global__ void inkling2_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16*       __restrict__ out,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
    }
}

// ============================================================================
// 2. Block Attention Residual (`AttnRes`) — 1, 3, or 4 queries over N <= 8 states
//    `block_states`: [max_blocks, T, H] BF16 (only indices [blk_start .. blk_start+n_blk-1])
//    `partial`:      [T, H] BF16 (appended as state index n_blk)
//    `queries`:      [Q, H] FP32
//    `out`:          [Q, T, H] BF16 (contiguous per query q -> out[q * T * H + t * H])
// ============================================================================
__global__ void inkling2_attn_res_mix_kernel(
    const __nv_bfloat16* __restrict__ block_states, // [max_blocks, T_stride, H]
    int blk_start,
    int n_blk,
    int T_stride,
    const __nv_bfloat16* __restrict__ partial,      // [T, H]
    const float*         __restrict__ queries,      // [Q, H]
    __nv_bfloat16*       __restrict__ out,          // [Q, T, H]
    int T, int H, int Q, float eps
) {
    __shared__ float s_w[8];
    __shared__ float s_inv[8];
    __shared__ float s_prob[8];

    const int t = blockIdx.x;
    const int q = blockIdx.y;
    const int tid = threadIdx.x;
    const int N = n_blk + 1; // <= 8

    // 1) Compute inv_rms for each of the N states & dot with query[q]
    const float* qrow = queries + static_cast<size_t>(q) * H;
    const float scale = rsqrtf(static_cast<float>(H));
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < N) {
            const __nv_bfloat16* st = (b < n_blk)
                ? (block_states + (static_cast<size_t>(blk_start + b) * T_stride + t) * H)
                : (partial + static_cast<size_t>(t) * H);
            float ss = 0.0f;
            float dp = 0.0f;
            for (int i = tid; i < H; i += blockDim.x) {
                float v = __bfloat162float(st[i]);
                ss += v * v;
                dp += v * qrow[i];
            }
            float tot_ss = block_sum_256(ss, s_w);
            float inv = rsqrtf(tot_ss / static_cast<float>(H) + eps);
            float tot_dp = block_sum_256(dp, s_w);
            if (tid == 0) {
                s_inv[b] = inv;
                s_prob[b] = (tot_dp * inv) * scale;
            }
            __syncthreads();
        }
    }

    // 2) Softmax over N scores in thread 0
    if (tid == 0) {
        float mx = s_prob[0];
        for (int b = 1; b < N; ++b) mx = fmaxf(mx, s_prob[b]);
        float sm = 0.0f;
        for (int b = 0; b < N; ++b) {
            s_prob[b] = expf(s_prob[b] - mx);
            sm += s_prob[b];
        }
        float inv_sm = 1.0f / sm;
        for (int b = 0; b < N; ++b) s_prob[b] *= inv_sm;
    }
    __syncthreads();

    // 3) Weighted combination of normalized states -> out[q, t, :]
    __nv_bfloat16* dst = out + (static_cast<size_t>(q) * T + t) * H;
    for (int i = tid; i < H; i += blockDim.x) {
        float acc = 0.0f;
        for (int b = 0; b < N; ++b) {
            const __nv_bfloat16* st = (b < n_blk)
                ? (block_states + (static_cast<size_t>(blk_start + b) * T_stride + t) * H)
                : (partial + static_cast<size_t>(t) * H);
            acc += s_prob[b] * (__bfloat162float(st[i]) * s_inv[b]);
        }
        dst[i] = __float2bfloat16(acc);
    }
}

// ============================================================================
// 3. Cross-Pass Loop Message Gate (`(1 - tanh(fg)) * h + tanh(mg) * m`)
//    Fuses optional post-RMSNorm when `norm_w != nullptr`!
// ============================================================================
__global__ void inkling2_message_gate_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [T, H]
    const __nv_bfloat16* __restrict__ m_in,     // [T, H]
    const __nv_bfloat16* __restrict__ down_w,   // [R, 2*H] BF16 (R=64)
    const float*         __restrict__ forget_w, // [H, R] FP32
    const float*         __restrict__ gain_w,   // [H, R] FP32
    const float*         __restrict__ norm_w,   // [H] FP32 or nullptr
    __nv_bfloat16*       __restrict__ out,      // [T, H]
    int H, int R, float eps
) {
    extern __shared__ float smem[];
    // smem layout: [8] reduce scratch | [64] mid | [2*H] bf16 packed as float (H floats for h_n + m_n)
    float* s_w   = smem;
    float* s_mid = smem + 8;
    __nv_bfloat16* s_cat = reinterpret_cast<__nv_bfloat16*>(smem + 8 + R); // [2*H] BF16

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* hrow = h_in + static_cast<size_t>(t) * H;
    const __nv_bfloat16* mrow = m_in + static_cast<size_t>(t) * H;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * H;

    float ssh = 0.0f, ssm = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float vh = __bfloat162float(hrow[i]);
        float vm = __bfloat162float(mrow[i]);
        ssh += vh * vh;
        ssm += vm * vm;
    }
    const float inv_h = rsqrtf(block_sum_256(ssh, s_w) / static_cast<float>(H) + eps);
    const float inv_m = rsqrtf(block_sum_256(ssm, s_w) / static_cast<float>(H) + eps);

    // Match PyTorch `cat([norm(h), norm(m)]).to(bf16)` before `down_proj`
    for (int i = tid; i < H; i += blockDim.x) {
        s_cat[i]     = __float2bfloat16(__bfloat162float(hrow[i]) * inv_h);
        s_cat[H + i] = __float2bfloat16(__bfloat162float(mrow[i]) * inv_m);
    }
    __syncthreads();

    // Compute mid[0..R-1] = down_w[R, 2H] @ s_cat[2H] (8 warps x 8 rows = 64 rows!)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int twoH = 2 * H;
    for (int r = wid; r < R; r += 8) {
        const __nv_bfloat16* dw = down_w + static_cast<size_t>(r) * twoH;
        float acc = 0.0f;
        for (int k = lane; k < twoH; k += 32) {
            acc += __bfloat162float(dw[k]) * __bfloat162float(s_cat[k]);
        }
        acc = warp_sum(acc);
        if (lane == 0) s_mid[r] = acc;
    }
    __syncthreads();

    // Compute gated output (and optional RMSNorm)
    float ss_out = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float* fw = forget_w + static_cast<size_t>(i) * R;
        const float* gw = gain_w   + static_cast<size_t>(i) * R;
        float df = 0.0f, dg = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < R; ++r) {
            float mr = s_mid[r];
            df += fw[r] * mr;
            dg += gw[r] * mr;
        }
        float val = (1.0f - tanhf(df)) * __bfloat162float(hrow[i]) + tanhf(dg) * __bfloat162float(mrow[i]);
        if (norm_w != nullptr) {
            // Store FP32? Keep BF16 or recompute; store in s_cat as FP32 (2*H BF16 = H FP32!)
            reinterpret_cast<float*>(s_cat)[i] = val;
            ss_out += val * val;
        } else {
            dst[i] = __float2bfloat16(val);
        }
    }
    if (norm_w != nullptr) {
        const float inv_o = rsqrtf(block_sum_256(ss_out, s_w) / static_cast<float>(H) + eps);
        const float* fp = reinterpret_cast<const float*>(s_cat);
        for (int i = tid; i < H; i += blockDim.x) {
            dst[i] = __float2bfloat16(fp[i] * inv_o * norm_w[i]);
        }
    }
}

// ============================================================================
// 4. Q / Rel Scaled L2 Clip (+ optional LogScale for Full Attention Layers)
// ============================================================================
__global__ void inkling2_scaled_l2_clip_kernel(
    __nv_bfloat16*       __restrict__ x,          // [T, n_heads, head_dim] (in-place)
    const float*         __restrict__ scale_w,    // [n_heads, head_dim]
    int T, int n_heads, int head_dim,
    float threshold,
    int pos_offset,
    bool do_log_scale,
    float log_n_floor,
    float log_alpha
) {
    // 1 warp per (t, h)
    const int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (idx >= T * n_heads) return;
    const int lane = threadIdx.x & 31;
    const int t = idx / n_heads;
    const int h = idx % n_heads;
    __nv_bfloat16* row = x + (static_cast<size_t>(t) * n_heads + h) * head_dim;
    const float* sc = scale_w + static_cast<size_t>(h) * head_dim;

    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float v = __bfloat162float(row[d]) * sc[d];
        ss += v * v;
    }
    float norm = sqrtf(warp_sum(ss));
    float mult = fminf(1.0f, threshold / (norm + 1e-6f));
    if (do_log_scale) {
        float pos1 = static_cast<float>(pos_offset + t + 1);
        float ratio = fmaxf(pos1 / log_n_floor, 1.0f);
        mult *= (1.0f + log_alpha * logf(ratio));
    }
    for (int d = lane; d < head_dim; d += 32) {
        float v = __bfloat162float(row[d]) * sc[d] * mult;
        row[d] = __float2bfloat16(v);
    }
}

// ============================================================================
// 5. Static & Dynamic Causal Short Conv1d (k=4) with persistent [C, 3] ring state
//    conv_state layout: [C, 3] FP32 (state[c*3 + 0]=t-3, +1=t-2, +2=t-1)
// ============================================================================
__global__ void inkling2_static_sconv_kernel(
    __nv_bfloat16* __restrict__ x,          // [T, C] (in-place)
    float*         __restrict__ conv_state, // [C, 3] FP32 (updated in-place)
    const float*   __restrict__ w,          // [C, 4] FP32 (w[0]=t-3, w[1]=t-2, w[2]=t-1, w[3]=t)
    int T, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];
    const float w0 = w[c * 4 + 0];
    const float w1 = w[c * 4 + 1];
    const float w2 = w[c * 4 + 2];
    const float w3 = w[c * 4 + 3];
    const float inv_norm = 0.4472135955f; // 1 / sqrt(5)

    for (int t = 0; t < T; ++t) {
        float cur = __bfloat162float(x[static_cast<size_t>(t) * C + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        x[static_cast<size_t>(t) * C + c] = __float2bfloat16((y + cur) * inv_norm);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

// Compute dynamic conv weights `dyn_w[T, 32] = weight_proj[32, H] @ dyn_in[T, H]`
// Also computes sink logits `sinks[T, 24] = sink_proj[24, H] @ q_in[T, H]` using same tiny FP32 matmul!
__global__ void inkling2_small_fp32_proj_kernel(
    const __nv_bfloat16* __restrict__ x,   // [T, H]
    const float*         __restrict__ w,   // [N, H]
    float*               __restrict__ out, // [T, N]
    int T, int N, int H
) {
    // 1 warp per (t, n)
    const int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (idx >= T * N) return;
    const int t = idx / N;
    const int n = idx % N;
    const __nv_bfloat16* xrow = x + static_cast<size_t>(t) * H;
    const float* wrow = w + static_cast<size_t>(n) * H;
    float acc = 0.0f;
    for (int k = lane; k < H; k += 32) {
        acc += __bfloat162float(xrow[k]) * wrow[k];
    }
    acc = warp_sum(acc);
    if (lane == 0) out[static_cast<size_t>(t) * N + n] = acc;
}

__global__ void inkling2_dynamic_sconv_kernel(
    __nv_bfloat16* __restrict__ x,          // [T, C] (in-place, C=1024 = 8*128)
    float*         __restrict__ conv_state, // [C, 3] FP32 (updated in-place)
    const float*   __restrict__ static_w,   // [4, C] FP32 (lag 0=cur, lag 1=t-1, lag 2=t-2, lag 3=t-3)
    const float*   __restrict__ dyn_w,      // [T, n_heads, 4] FP32 (lag 0..3)
    int T, int C, int head_dim
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const int h = c / head_dim;
    const int n_heads = C / head_dim;
    float s0 = conv_state[c * 3 + 0]; // t-3
    float s1 = conv_state[c * 3 + 1]; // t-2
    float s2 = conv_state[c * 3 + 2]; // t-1
    const float sw0 = static_w[0 * C + c]; // lag 0 (cur)
    const float sw1 = static_w[1 * C + c]; // lag 1 (t-1)
    const float sw2 = static_w[2 * C + c]; // lag 2 (t-2)
    const float sw3 = static_w[3 * C + c]; // lag 3 (t-3)
    const float inv_norm = 0.3333333433f;  // 1 / sqrt(9) = 1/3

    for (int t = 0; t < T; ++t) {
        const float* dw = dyn_w + (static_cast<size_t>(t) * n_heads + h) * 4;
        float cur = __bfloat162float(x[static_cast<size_t>(t) * C + c]);
        float y = (sw0 + dw[0]) * cur + (sw1 + dw[1]) * s2 + (sw2 + dw[2]) * s1 + (sw3 + dw[3]) * s0;
        x[static_cast<size_t>(t) * C + c] = __float2bfloat16((y + cur) * inv_norm);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

// ============================================================================
// 6. K L2-Clip + V Unweighted-RMSNorm + Direct KV Cache Store (BF16 or FP8)
//    KV cache layout per cache layer:
//      BF16: K_cache[slot, 8, 128] BF16, V_cache[slot, 8, 128] BF16
//      FP8:  K_fp8[slot, 8, 128] uint8 + K_sc[slot, 8] FP32 (and V_fp8 + V_sc)
//    For SWA layers: `slot = (pos_offset + t) % swa_cap` (swa_cap = 1024)
//    For Full layers: `slot = pos_offset + t`
// ============================================================================
__global__ void inkling2_kv_norm_store_bf16_kernel(
    const __nv_bfloat16* __restrict__ K_in,    // [T, 8, 128]
    const __nv_bfloat16* __restrict__ V_in,    // [T, 8, 128]
    __nv_bfloat16*       __restrict__ K_cache, // [cap, 8, 128]
    __nv_bfloat16*       __restrict__ V_cache, // [cap, 8, 128]
    int T, int n_kv, int head_dim,
    int pos_offset, int cap, bool is_ring,
    float k_clip_thr, float eps
) {
    const int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (idx >= T * n_kv) return;
    const int t = idx / n_kv;
    const int h = idx % n_kv;
    const int pos = pos_offset + t;
    const int slot = is_ring ? (pos % cap) : pos;

    const __nv_bfloat16* kr = K_in + (static_cast<size_t>(t) * n_kv + h) * head_dim;
    const __nv_bfloat16* vr = V_in + (static_cast<size_t>(t) * n_kv + h) * head_dim;
    __nv_bfloat16* kd = K_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
    __nv_bfloat16* vd = V_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;

    float ssk = 0.0f, ssv = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float kv = __bfloat162float(kr[d]);
        float vv = __bfloat162float(vr[d]);
        ssk += kv * kv;
        ssv += vv * vv;
    }
    float k_mult = fminf(1.0f, k_clip_thr / (sqrtf(warp_sum(ssk)) + 1e-6f));
    float v_mult = rsqrtf(warp_sum(ssv) / static_cast<float>(head_dim) + eps);
    for (int d = lane; d < head_dim; d += 32) {
        kd[d] = __float2bfloat16(__bfloat162float(kr[d]) * k_mult);
        vd[d] = __float2bfloat16(__bfloat162float(vr[d]) * v_mult);
    }
}

__global__ void inkling2_kv_norm_store_fp8_kernel(
    const __nv_bfloat16* __restrict__ K_in,    // [T, 8, 128]
    const __nv_bfloat16* __restrict__ V_in,    // [T, 8, 128]
    uint8_t*             __restrict__ K_cache, // [cap, 8, 128]
    float*               __restrict__ K_sc,    // [cap, 8]
    uint8_t*             __restrict__ V_cache, // [cap, 8, 128]
    float*               __restrict__ V_sc,    // [cap, 8]
    int T, int n_kv, int head_dim,
    int pos_offset, int cap, bool is_ring,
    float k_clip_thr, float eps
) {
    const int idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (idx >= T * n_kv) return;
    const int t = idx / n_kv;
    const int h = idx % n_kv;
    const int pos = pos_offset + t;
    const int slot = is_ring ? (pos % cap) : pos;

    const __nv_bfloat16* kr = K_in + (static_cast<size_t>(t) * n_kv + h) * head_dim;
    const __nv_bfloat16* vr = V_in + (static_cast<size_t>(t) * n_kv + h) * head_dim;

    float ssk = 0.0f, ssv = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float kv = __bfloat162float(kr[d]);
        float vv = __bfloat162float(vr[d]);
        ssk += kv * kv;
        ssv += vv * vv;
    }
    float k_mult = fminf(1.0f, k_clip_thr / (sqrtf(warp_sum(ssk)) + 1e-6f));
    float v_mult = rsqrtf(warp_sum(ssv) / static_cast<float>(head_dim) + eps);

    float kmax = 0.0f, vmax = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        kmax = fmaxf(kmax, fabsf(__bfloat162float(kr[d]) * k_mult));
        vmax = fmaxf(vmax, fabsf(__bfloat162float(vr[d]) * v_mult));
    }
    float ksc = fmaxf(warp_max(kmax) / 448.0f, 1e-8f);
    float vsc = fmaxf(warp_max(vmax) / 448.0f, 1e-8f);
    if (lane == 0) {
        K_sc[static_cast<size_t>(slot) * n_kv + h] = ksc;
        V_sc[static_cast<size_t>(slot) * n_kv + h] = vsc;
    }
    uint8_t* kd = K_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
    uint8_t* vd = V_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
    float iksc = 1.0f / ksc, ivsc = 1.0f / vsc;
    for (int d = lane; d < head_dim; d += 32) {
        kd[d] = fast_f32_to_fp8_e4m3(__bfloat162float(kr[d]) * k_mult * iksc);
        vd[d] = fast_f32_to_fp8_e4m3(__bfloat162float(vr[d]) * v_mult * ivsc);
    }
}

// ============================================================================
// 7. GQA Attention (24Q / 8KV, D=128) with on-the-fly RelPosBias + Sink Logit
//    Supports BOTH SWA-1024 (ring) and Full (linear), BF16 or FP8 KV, T=1 & T>1!
//    Grid: (T, n_q_heads), Block: 128 threads (4 warps x 32 lanes, each lane holds 4 dims of D=128!)
// ============================================================================
template <bool USE_FP8_KV>
__global__ void inkling2_attn_forward_kernel(
    const __nv_bfloat16* __restrict__ Q,         // [T, 24, 128]
    const __nv_bfloat16* __restrict__ R,         // [T, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj,  // [16, 1024] (row r, col dist)
    const float*         __restrict__ sinks,     // [T, 24]
    const void*          __restrict__ K_cache,   // [cap, 8, 128] BF16 or FP8
    const float*         __restrict__ K_sc,      // [cap, 8] (if FP8)
    const void*          __restrict__ V_cache,   // [cap, 8, 128] BF16 or FP8
    const float*         __restrict__ V_sc,      // [cap, 8] (if FP8)
    __nv_bfloat16*       __restrict__ out,       // [T, 24, 128]
    int T, int pos_offset, int cap, int window_size, bool is_ring
) {
    // 1 CTA = (t, qh), 128 threads = 4 warps collaborating across KV positions!
    constexpr int n_q = 24;
    constexpr int n_kv = 8;
    constexpr int D = 128;
    constexpr int d_rel = 16;
    constexpr int rel_ext = 1024;
    constexpr float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * D];
    __shared__ float s_R[d_rel];

    const int t    = blockIdx.x;
    const int qh   = blockIdx.y;
    const int kvh  = qh / 3;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int q_pos = pos_offset + t;
    const int kv_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int kv_end   = q_pos + 1;

    // Load Q[t, qh, 0..127] into 4 registers per lane (d = lane, lane+32, lane+64, lane+96)
    const __nv_bfloat16* qrow = Q + (static_cast<size_t>(t) * n_q + qh) * D;
    float q0 = __bfloat162float(qrow[lane]);
    float q1 = __bfloat162float(qrow[lane + 32]);
    float q2 = __bfloat162float(qrow[lane + 64]);
    float q3 = __bfloat162float(qrow[lane + 96]);

    // Load R[t, qh, 0..15] into shared memory
    if (tid < d_rel) {
        s_R[tid] = __bfloat162float(R[(static_cast<size_t>(t) * n_q + qh) * d_rel + tid]);
    }
    __syncthreads();

    float r_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) r_reg[r] = s_R[r];

    // Online softmax accumulator per warp
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const __nv_bfloat16* K_bf = reinterpret_cast<const __nv_bfloat16*>(K_cache);
    const __nv_bfloat16* V_bf = reinterpret_cast<const __nv_bfloat16*>(V_cache);
    const uint8_t*       K_u8 = reinterpret_cast<const uint8_t*>(K_cache);
    const uint8_t*       V_u8 = reinterpret_cast<const uint8_t*>(V_cache);

    for (int kv_pos = kv_start + wid; kv_pos < kv_end; kv_pos += 4) {
        const int slot = is_ring ? (kv_pos % cap) : kv_pos;
        const size_t base = (static_cast<size_t>(slot) * n_kv + kvh) * D;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if constexpr (USE_FP8_KV) {
            const float ks = K_sc[static_cast<size_t>(slot) * n_kv + kvh];
            const float vs = V_sc[static_cast<size_t>(slot) * n_kv + kvh];
            k0 = fast_fp8_e4m3_to_f32(K_u8[base + lane])      * ks;
            k1 = fast_fp8_e4m3_to_f32(K_u8[base + lane + 32]) * ks;
            k2 = fast_fp8_e4m3_to_f32(K_u8[base + lane + 64]) * ks;
            k3 = fast_fp8_e4m3_to_f32(K_u8[base + lane + 96]) * ks;
            v0 = fast_fp8_e4m3_to_f32(V_u8[base + lane])      * vs;
            v1 = fast_fp8_e4m3_to_f32(V_u8[base + lane + 32]) * vs;
            v2 = fast_fp8_e4m3_to_f32(V_u8[base + lane + 64]) * vs;
            v3 = fast_fp8_e4m3_to_f32(V_u8[base + lane + 96]) * vs;
        } else {
            k0 = __bfloat162float(K_bf[base + lane]);
            k1 = __bfloat162float(K_bf[base + lane + 32]);
            k2 = __bfloat162float(K_bf[base + lane + 64]);
            k3 = __bfloat162float(K_bf[base + lane + 96]);
            v0 = __bfloat162float(V_bf[base + lane]);
            v1 = __bfloat162float(V_bf[base + lane + 32]);
            v2 = __bfloat162float(V_bf[base + lane + 64]);
            v3 = __bfloat162float(V_bf[base + lane + 96]);
        }

        float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * attn_scale;
        const int dist = q_pos - kv_pos;
        if (dist >= 0 && dist < rel_ext) {
            float rb = 0.0f;
            if (lane < 16) {
                rb = r_reg[lane] * __bfloat162float(rel_proj[lane * rel_ext + dist]);
            }
            dot += warp_sum(rb);
        }

        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float p     = expf(dot - m_new);
        l_i = l_i * alpha + p;
        o0  = o0 * alpha + p * v0;
        o1  = o1 * alpha + p * v1;
        o2  = o2 * alpha + p * v2;
        o3  = o3 * alpha + p * v3;
        m_i = m_new;
    }

    // Store each warp's partial (m, l, o) to smem
    if (lane == 0) {
        s_m[wid] = m_i;
        s_l[wid] = l_i;
    }
    s_o[wid * D + lane]      = o0;
    s_o[wid * D + lane + 32] = o1;
    s_o[wid * D + lane + 64] = o2;
    s_o[wid * D + lane + 96] = o3;
    __syncthreads();

    // Warp 0 merges all 4 warps + per-token sink logit (value=0, absorbs softmax mass!)
    if (wid == 0) {
        const float sink_logit = sinks[static_cast<size_t>(t) * n_q + qh];
        float m_all = sink_logit;
        #pragma unroll
        for (int w = 0; w < 4; ++w) m_all = fmaxf(m_all, s_m[w]);

        float l_all = expf(sink_logit - m_all);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - m_all);
                l_all += s_l[w] * sc;
                a0 += s_o[w * D + lane]      * sc;
                a1 += s_o[w * D + lane + 32] * sc;
                a2 += s_o[w * D + lane + 64] * sc;
                a3 += s_o[w * D + lane + 96] * sc;
            }
        }
        float inv_l = 1.0f / l_all;
        __nv_bfloat16* dst = out + (static_cast<size_t>(t) * n_q + qh) * D;
        dst[lane]      = __float2bfloat16(a0 * inv_l);
        dst[lane + 32] = __float2bfloat16(a1 * inv_l);
        dst[lane + 64] = __float2bfloat16(a2 * inv_l);
        dst[lane + 96] = __float2bfloat16(a3 * inv_l);
    }
}

// In-place sigmoid gating: attn_out[i] *= sigmoid(gate[i])
__global__ void inkling2_sigmoid_gate_mul_kernel(
    __nv_bfloat16*       __restrict__ attn_out, // [N]
    const __nv_bfloat16* __restrict__ gate,     // [N]
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate[i]);
        float sig = 1.0f / (1.0f + expf(-g));
        attn_out[i] = __float2bfloat16(__bfloat162float(attn_out[i]) * sig);
    }
}

// ============================================================================
// 8. Sigmoid Top-8 Router (`e_score_correction_bias`, `route_scale=8.0`)
// ============================================================================
__global__ void inkling2_router_topk8_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, H]
    const float*         __restrict__ router_w,   // [E, H] FP32 (E=128)
    const float*         __restrict__ router_b,   // [E] FP32
    int32_t*             __restrict__ top_idx,    // [T, 8]
    float*               __restrict__ top_w,      // [T, 8]
    int H, int E, float route_scale
) {
    __shared__ float s_scores[128];
    __shared__ float s_biased[128];

    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xrow = x + static_cast<size_t>(t) * H;

    // 8 warps x 16 experts each = 128 experts
    for (int e = wid; e < E; e += 8) {
        const float* wr = router_w + static_cast<size_t>(e) * H;
        float acc = 0.0f;
        for (int k = lane; k < H; k += 32) {
            acc += __bfloat162float(xrow[k]) * wr[k];
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float sc = 1.0f / (1.0f + expf(-acc));
            s_scores[e] = sc;
            s_biased[e] = sc + router_b[e];
        }
    }
    __syncthreads();

    // Thread 0 picks exact Top-8 by s_biased[e] (0B local stack: mask picked experts in smem!)
    if (tid == 0) {
        int best_e[8];
        float best_s[8];
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int be = -1;
            float bv = -3.402823466e+38f;
            for (int e = 0; e < E; ++e) {
                const float v = s_biased[e];
                if (!isnan(v) && (be < 0 || v > bv)) {
                    bv = v;
                    be = e;
                }
            }
            if (be < 0) be = k % E;
            s_biased[be] = -3.402823466e+38f;
            best_e[k] = be;
            best_s[k] = s_scores[be];
            wsum += best_s[k];
        }
        const float inv = route_scale / (wsum + 1e-20f);
        for (int k = 0; k < 8; ++k) {
            top_idx[t * 8 + k] = best_e[k];
            top_w[t * 8 + k]   = best_s[k] * inv;
        }
    }
}

// ============================================================================
// 9. Native Blackwell NVFP4 (`L0..19`) & MXFP8 (`L20..23`) MoE with SiTU-GLU
//    Stage A: w13 (`[E, 2I, H]`) -> `SiTU(g, 4.0) * Softcap(u, 25.0)` -> `mid[T, 8, I]` BF16
//    Stage B: w2 (`[E, H, I]`) weighted sum over k=0..7 -> `out[T, H]` BF16
// ============================================================================
__device__ __forceinline__ float situ_glu(float g, float u, float gate_beta, float up_beta) {
    float situ = gate_beta * tanhf(g / gate_beta) * (1.0f / (1.0f + expf(-g)));
    float up   = up_beta   * tanhf(u / up_beta);
    return situ * up;
}

// Stage A (NVFP4): Grid = (I / 4, T * 8), Block = 128 (4 warps, 1 row of gate + 1 row of up per warp!)
__global__ void inkling2_moe_nvfp4_w13_situ_kernel(
    const __nv_bfloat16* __restrict__ x,       // [T, H]
    const int32_t*       __restrict__ top_idx, // [T, 8]
    const uint8_t*       __restrict__ w13_q4,  // [E, 2I, H/2]
    const uint8_t*       __restrict__ w13_s1,  // [E, 2I, H/16] (FP8 E4M3)
    const float*         __restrict__ w13_s2,  // [E]
    __nv_bfloat16*       __restrict__ mid,     // [T, 8, I]
    int T, int H, int I,
    float gate_beta, float up_beta
) {
    const int tk = blockIdx.y;
    const int t  = tk >> 3;
    const int e  = top_idx[tk];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_i = blockIdx.x * 4 + wid;
    if (row_i >= I) return;

    const int K_half = H >> 1;
    const int K_blk  = H >> 4;
    const float s2 = w13_s2[e];
    const __nv_bfloat16* xrow = x + static_cast<size_t>(t) * H;

    const size_t e_q4 = static_cast<size_t>(e) * (2 * I) * K_half;
    const size_t e_s1 = static_cast<size_t>(e) * (2 * I) * K_blk;
    const uint8_t* g_q4 = w13_q4 + e_q4 + static_cast<size_t>(row_i) * K_half;
    const uint8_t* u_q4 = w13_q4 + e_q4 + static_cast<size_t>(row_i + I) * K_half;
    const uint8_t* g_s1 = w13_s1 + e_s1 + static_cast<size_t>(row_i) * K_blk;
    const uint8_t* u_s1 = w13_s1 + e_s1 + static_cast<size_t>(row_i + I) * K_blk;

    float acc_g = 0.0f, acc_u = 0.0f;
    // Each lane processes whole 16-element blocks (stride 32 blocks = 512 elems/iter)
    for (int blk = lane; blk < K_blk; blk += 32) {
        const float sg = fast_fp8_e4m3_to_f32(g_s1[blk]);
        const float su = fast_fp8_e4m3_to_f32(u_s1[blk]);
        const uint64_t wg8 = *reinterpret_cast<const uint64_t*>(g_q4 + blk * 8);
        const uint64_t wu8 = *reinterpret_cast<const uint64_t*>(u_q4 + blk * 8);
        const __nv_bfloat16* xb = xrow + blk * 16;
        float bg = 0.0f, bu = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x0 = __bfloat162float(xb[2 * j]);
            float x1 = __bfloat162float(xb[2 * j + 1]);
            float2 fg = cvt_e2m1x2_f32(static_cast<uint8_t>((wg8 >> (j * 8)) & 0xFF));
            float2 fu = cvt_e2m1x2_f32(static_cast<uint8_t>((wu8 >> (j * 8)) & 0xFF));
            bg += fg.x * x0 + fg.y * x1;
            bu += fu.x * x0 + fu.y * x1;
        }
        acc_g += bg * sg;
        acc_u += bu * su;
    }
    acc_g = warp_sum(acc_g) * s2;
    acc_u = warp_sum(acc_u) * s2;
    if (lane == 0) {
        mid[static_cast<size_t>(tk) * I + row_i] = __float2bfloat16(situ_glu(acc_g, acc_u, gate_beta, up_beta));
    }
}

// Stage B (NVFP4): Grid = (H / 4, T), Block = 128 (4 warps = 4 output rows, loops over k=0..7!)
__global__ void inkling2_moe_nvfp4_w2_reduce_kernel(
    const __nv_bfloat16* __restrict__ mid,     // [T, 8, I]
    const int32_t*       __restrict__ top_idx, // [T, 8]
    const float*         __restrict__ top_w,   // [T, 8]
    const uint8_t*       __restrict__ w2_q4,   // [E, H, I/2]
    const uint8_t*       __restrict__ w2_s1,   // [E, H, I/16]
    const float*         __restrict__ w2_s2,   // [E]
    __nv_bfloat16*       __restrict__ out,     // [T, H]
    int T, int H, int I
) {
    const int t = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_h = blockIdx.x * 4 + wid;
    if (row_h >= H) return;

    const int K_half = I >> 1;
    const int K_blk  = I >> 4;
    float tot = 0.0f;

    for (int k = 0; k < 8; ++k) {
        const int tk = t * 8 + k;
        const int e  = top_idx[tk];
        const float rw = top_w[tk] * w2_s2[e];
        const __nv_bfloat16* mrow = mid + static_cast<size_t>(tk) * I;
        const uint8_t* q4 = w2_q4 + (static_cast<size_t>(e) * H + row_h) * K_half;
        const uint8_t* s1 = w2_s1 + (static_cast<size_t>(e) * H + row_h) * K_blk;

        float acc = 0.0f;
        for (int blk = lane; blk < K_blk; blk += 32) {
            const float sc = fast_fp8_e4m3_to_f32(s1[blk]);
            const uint64_t w8 = *reinterpret_cast<const uint64_t*>(q4 + blk * 8);
            const __nv_bfloat16* mb = mrow + blk * 16;
            float bsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 fw = cvt_e2m1x2_f32(static_cast<uint8_t>((w8 >> (j * 8)) & 0xFF));
                bsum += fw.x * __bfloat162float(mb[2 * j]) + fw.y * __bfloat162float(mb[2 * j + 1]);
            }
            acc += bsum * sc;
        }
        tot += warp_sum(acc) * rw;
    }
    if (lane == 0) {
        out[static_cast<size_t>(t) * H + row_h] = __float2bfloat16(tot);
    }
}

// Stage A (MXFP8, L20..23): Grid = (I / 4, T * 8), Block = 128
__global__ void inkling2_moe_mxfp8_w13_situ_kernel(
    const __nv_bfloat16* __restrict__ x,       // [T, H]
    const int32_t*       __restrict__ top_idx, // [T, 8]
    const uint8_t*       __restrict__ w13_fp8, // [E, 2I, H]
    const uint8_t*       __restrict__ w13_sc,  // [E, 2I, H/32] (UE8M0)
    __nv_bfloat16*       __restrict__ mid,     // [T, 8, I]
    int T, int H, int I,
    float gate_beta, float up_beta
) {
    const int tk = blockIdx.y;
    const int t  = tk >> 3;
    const int e  = top_idx[tk];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_i = blockIdx.x * 4 + wid;
    if (row_i >= I) return;

    const int K_blk = H >> 5; // 72 blocks of 32
    const __nv_bfloat16* xrow = x + static_cast<size_t>(t) * H;
    const size_t e_w  = static_cast<size_t>(e) * (2 * I) * H;
    const size_t e_sc = static_cast<size_t>(e) * (2 * I) * K_blk;
    const uint8_t* gw = w13_fp8 + e_w  + static_cast<size_t>(row_i) * H;
    const uint8_t* uw = w13_fp8 + e_w  + static_cast<size_t>(row_i + I) * H;
    const uint8_t* gs = w13_sc  + e_sc + static_cast<size_t>(row_i) * K_blk;
    const uint8_t* us = w13_sc  + e_sc + static_cast<size_t>(row_i + I) * K_blk;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int blk = lane; blk < K_blk; blk += 32) {
        const float sg = ue8m0_to_f32(gs[blk]);
        const float su = ue8m0_to_f32(us[blk]);
        const uint16_t* g2 = reinterpret_cast<const uint16_t*>(gw + blk * 32);
        const uint16_t* u2 = reinterpret_cast<const uint16_t*>(uw + blk * 32);
        const __nv_bfloat16* xb = xrow + blk * 32;
        float bg = 0.0f, bu = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float x0 = __bfloat162float(xb[2 * j]);
            float x1 = __bfloat162float(xb[2 * j + 1]);
            float2 fg = cvt_e4m3x2_f32(g2[j]);
            float2 fu = cvt_e4m3x2_f32(u2[j]);
            bg += fg.x * x0 + fg.y * x1;
            bu += fu.x * x0 + fu.y * x1;
        }
        acc_g += bg * sg;
        acc_u += bu * su;
    }
    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0) {
        mid[static_cast<size_t>(tk) * I + row_i] = __float2bfloat16(situ_glu(acc_g, acc_u, gate_beta, up_beta));
    }
}

// Stage B (MXFP8, L20..23): Grid = (H / 4, T), Block = 128
__global__ void inkling2_moe_mxfp8_w2_reduce_kernel(
    const __nv_bfloat16* __restrict__ mid,     // [T, 8, I]
    const int32_t*       __restrict__ top_idx, // [T, 8]
    const float*         __restrict__ top_w,   // [T, 8]
    const uint8_t*       __restrict__ w2_fp8,  // [E, H, I]
    const uint8_t*       __restrict__ w2_sc,   // [E, H, I/32]
    __nv_bfloat16*       __restrict__ out,     // [T, H]
    int T, int H, int I
) {
    const int t = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_h = blockIdx.x * 4 + wid;
    if (row_h >= H) return;

    const int K_blk = I >> 5; // 36 blocks of 32
    float tot = 0.0f;
    for (int k = 0; k < 8; ++k) {
        const int tk = t * 8 + k;
        const int e  = top_idx[tk];
        const float rw = top_w[tk];
        const __nv_bfloat16* mrow = mid + static_cast<size_t>(tk) * I;
        const uint8_t* wp = w2_fp8 + (static_cast<size_t>(e) * H + row_h) * I;
        const uint8_t* sp = w2_sc  + (static_cast<size_t>(e) * H + row_h) * K_blk;

        float acc = 0.0f;
        for (int blk = lane; blk < K_blk; blk += 32) {
            const float sc = ue8m0_to_f32(sp[blk]);
            const uint16_t* w2p = reinterpret_cast<const uint16_t*>(wp + blk * 32);
            const __nv_bfloat16* mb = mrow + blk * 32;
            float bsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float2 fw = cvt_e4m3x2_f32(w2p[j]);
                bsum += fw.x * __bfloat162float(mb[2 * j]) + fw.y * __bfloat162float(mb[2 * j + 1]);
            }
            acc += bsum * sc;
        }
        tot += warp_sum(acc) * rw;
    }
    if (lane == 0) {
        out[static_cast<size_t>(t) * H + row_h] = __float2bfloat16(tot);
    }
}

// ============================================================================
// 10. Unpadded FP8-E4M3 LM Head (`V_unpad=200058`) + Softcapping (`30*tanh(x/30)`)
// ============================================================================
__global__ void inkling2_lm_head_fp8_softcap_kernel(
    const __nv_bfloat16* __restrict__ h_last, // [H]
    const uint8_t*       __restrict__ W_fp8,  // [V_unpad, H]
    const float*         __restrict__ W_sc,   // [V_unpad]
    float*               __restrict__ logits, // [V_unpad] FP32
    int V_unpad, int H, float softcap
) {
    // 4 warps per CTA -> 4 vocab rows per CTA
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v    = blockIdx.x * 4 + wid;
    if (v >= V_unpad) return;

    const uint32_t* w4 = reinterpret_cast<const uint32_t*>(W_fp8 + static_cast<size_t>(v) * H);
    const int H4 = H >> 2;
    float acc = 0.0f;
    for (int i = lane; i < H4; i += 32) {
        uint32_t packed = w4[i];
        float2 f01 = cvt_e4m3x2_f32(static_cast<uint16_t>(packed & 0xFFFFu));
        float2 f23 = cvt_e4m3x2_f32(static_cast<uint16_t>(packed >> 16));
        const int base = i << 2;
        acc += f01.x * __bfloat162float(h_last[base + 0])
             + f01.y * __bfloat162float(h_last[base + 1])
             + f23.x * __bfloat162float(h_last[base + 2])
             + f23.y * __bfloat162float(h_last[base + 3]);
    }
    float val = warp_sum(acc) * W_sc[v];
    if (lane == 0) {
        if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
        logits[v] = val;
    }
}

// ============================================================================
// 11. HIGH-THROUGHPUT PASS-1 KERNELS (170-SM Full-GPU Saturation + Blackwell TC)
// ============================================================================

// 11a. Parallel MessageGate: prep cat[T, 2*H] = [rms(h), rms(m)] BF16
__global__ void inkling2_msg_gate_prep_cat_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ m_in,
    __nv_bfloat16*       __restrict__ cat_out, // [T, 2*H]
    int H, float eps
) {
    __shared__ float s_w[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* hr = h_in + static_cast<size_t>(t) * H;
    const __nv_bfloat16* mr = m_in + static_cast<size_t>(t) * H;
    __nv_bfloat16* dst = cat_out + static_cast<size_t>(t) * (2 * H);

    float ssh = 0.0f, ssm = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float vh = __bfloat162float(hr[i]);
        float vm = __bfloat162float(mr[i]);
        ssh += vh * vh;
        ssm += vm * vm;
    }
    const float inv_h = rsqrtf(block_sum_256(ssh, s_w) / static_cast<float>(H) + eps);
    const float inv_m = rsqrtf(block_sum_256(ssm, s_w) / static_cast<float>(H) + eps);
    for (int i = tid; i < H; i += blockDim.x) {
        dst[i]     = __float2bfloat16(__bfloat162float(hr[i]) * inv_h);
        dst[H + i] = __float2bfloat16(__bfloat162float(mr[i]) * inv_m);
    }
}

// 11b. T=1 Parallel MessageGate Down: Grid=(R/4=16), Block=128 (4 warps = 4 rows/CTA -> 64 rows!)
__global__ void inkling2_msg_gate_down_t1_kernel(
    const __nv_bfloat16* __restrict__ cat_in, // [2*H]
    const __nv_bfloat16* __restrict__ down_w, // [R, 2*H]
    float*               __restrict__ mid_out,// [R]
    int twoH, int R
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * 4 + wid;
    if (r >= R) return;
    const __nv_bfloat16* dw = down_w + static_cast<size_t>(r) * twoH;
    float acc = 0.0f;
    // Vectorized uint2 (4x BF16) loads for 100% HBM bandwidth!
    const int twoH4 = twoH >> 2;
    const uint2* d4 = reinterpret_cast<const uint2*>(dw);
    const uint2* c4 = reinterpret_cast<const uint2*>(cat_in);
    for (int i = lane; i < twoH4; i += 32) {
        uint2 dv = d4[i];
        uint2 cv = c4[i];
        float2 df0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
        float2 df1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
        float2 cf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv.x));
        float2 cf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv.y));
        acc += df0.x * cf0.x + df0.y * cf0.y + df1.x * cf1.x + df1.y * cf1.y;
    }
    acc = warp_sum(acc);
    if (lane == 0) mid_out[r] = acc;
}

// 11c. T=1 Parallel MessageGate Up+Apply: Grid=(H/16=144), Block=128 (16 rows/CTA, 8 lanes/row!)
__global__ void inkling2_msg_gate_up_apply_t1_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [H]
    const __nv_bfloat16* __restrict__ m_in,     // [H]
    const float*         __restrict__ mid_in,   // [R] (R=64)
    const float*         __restrict__ forget_w, // [H, R]
    const float*         __restrict__ gain_w,   // [H, R]
    __nv_bfloat16*       __restrict__ out,      // [H]
    int H, int R
) {
    alignas(16) __shared__ float s_mid[64];
    if (threadIdx.x < R) s_mid[threadIdx.x] = mid_in[threadIdx.x];
    __syncthreads();

    const int sub_row  = threadIdx.x >> 3; // 0..15
    const int sub_lane = threadIdx.x & 7;  // 0..7
    const int row      = blockIdx.x * 16 + sub_row;
    const bool valid   = (row < H);

    float df = 0.0f, dg = 0.0f;
    if (valid) {
        const float* fw = forget_w + static_cast<size_t>(row) * R;
        const float* gw = gain_w   + static_cast<size_t>(row) * R;
        // R=64 -> 8 elements per sub_lane (2x float4!)
        const float4* fw4 = reinterpret_cast<const float4*>(fw);
        const float4* gw4 = reinterpret_cast<const float4*>(gw);
        const float4* sm4 = reinterpret_cast<const float4*>(s_mid);
        const int R4 = R >> 2;
        for (int i = sub_lane; i < R4; i += 8) {
            float4 f = fw4[i];
            float4 g = gw4[i];
            float4 m = sm4[i];
            df += f.x * m.x + f.y * m.y + f.z * m.z + f.w * m.w;
            dg += g.x * m.x + g.y * m.y + g.z * m.z + g.w * m.w;
        }
    }
    // 8-lane sub-warp reduction (all lanes participate to guarantee warp convergence)
    df += __shfl_xor_sync(0xFFFFFFFFu, df, 4);
    dg += __shfl_xor_sync(0xFFFFFFFFu, dg, 4);
    df += __shfl_xor_sync(0xFFFFFFFFu, df, 2);
    dg += __shfl_xor_sync(0xFFFFFFFFu, dg, 2);
    df += __shfl_xor_sync(0xFFFFFFFFu, df, 1);
    dg += __shfl_xor_sync(0xFFFFFFFFu, dg, 1);

    if (valid && sub_lane == 0) {
        float val = (1.0f - tanhf(df)) * __bfloat162float(h_in[row])
                  + tanhf(dg) * __bfloat162float(m_in[row]);
        out[row] = __float2bfloat16(val);
    }
}

// 11d. T>1 MessageGate Combine + Fused RMSNorm (consumes cuBLAS fg[T, H] & mg[T, H] FP32)
__global__ void inkling2_msg_gate_combine_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ h_in,   // [T, H]
    const __nv_bfloat16* __restrict__ m_in,   // [T, H]
    const float*         __restrict__ fg_in,  // [T, H]
    const float*         __restrict__ mg_in,  // [T, H]
    const float*         __restrict__ norm_w, // [H]
    __nv_bfloat16*       __restrict__ out,    // [T, H]
    int H, float eps
) {
    __shared__ float s_w[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(t) * H;
    const __nv_bfloat16* hr = h_in + base;
    const __nv_bfloat16* mr = m_in + base;
    const float* fgr = fg_in + base;
    const float* mgr = mg_in + base;
    __nv_bfloat16* dst = out + base;

    float ss = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = (1.0f - tanhf(fgr[i])) * __bfloat162float(hr[i]) + tanhf(mgr[i]) * __bfloat162float(mr[i]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(H) + eps);
    for (int i = tid; i < H; i += blockDim.x) {
        float v = (1.0f - tanhf(fgr[i])) * __bfloat162float(hr[i]) + tanhf(mgr[i]) * __bfloat162float(mr[i]);
        dst[i] = __float2bfloat16(v * inv * norm_w[i]);
    }
}

// 11e. Parallel Router: T=1 32-CTA dot + Pick-8 (0B stack, ~26x faster!) & BF16->FP32 helper for T>1 cuBLAS
__global__ void inkling2_router_dot_t1_kernel(
    const __nv_bfloat16* __restrict__ x,        // [H]
    const float*         __restrict__ router_w, // [E, H]
    float*               __restrict__ logits,   // [E]
    int H, int E
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e    = blockIdx.x * 4 + wid;
    if (e >= E) return;
    const float* wr = router_w + static_cast<size_t>(e) * H;
    const float4* w4 = reinterpret_cast<const float4*>(wr);
    const uint2*  x4 = reinterpret_cast<const uint2*>(x);
    const int H4 = H >> 2;
    float acc = 0.0f;
    for (int i = lane; i < H4; i += 32) {
        float4 wv = w4[i];
        uint2  xv = x4[i];
        float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        acc += wv.x * xf0.x + wv.y * xf0.y + wv.z * xf1.x + wv.w * xf1.y;
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[e] = acc;
}

__global__ void inkling2_bf16_to_fp32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ dst,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void inkling2_router_pick8_kernel(
    const float*   __restrict__ logits,   // [T, E]
    const float*   __restrict__ router_b, // [E]
    int32_t*       __restrict__ top_idx,  // [T, 8]
    float*         __restrict__ top_w,    // [T, 8]
    int E, float route_scale
) {
    __shared__ float s_scores[128];
    __shared__ float s_biased[128];
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 32 threads
    const float* row = logits + static_cast<size_t>(t) * E;
    for (int e = tid; e < E; e += 32) {
        float sc = 1.0f / (1.0f + expf(-row[e]));
        s_scores[e] = sc;
        s_biased[e] = sc + router_b[e];
    }
    __syncwarp();
    if (tid == 0) {
        int best_e[8];
        float best_s[8];
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int be = -1;
            float bv = -3.402823466e+38f;
            for (int e = 0; e < E; ++e) {
                const float v = s_biased[e];
                if (!isnan(v) && (be < 0 || v > bv)) {
                    bv = v;
                    be = e;
                }
            }
            if (be < 0) be = k % E;
            s_biased[be] = -3.402823466e+38f;
            best_e[k] = be;
            best_s[k] = s_scores[be];
            wsum += best_s[k];
        }
        const float inv = route_scale / (wsum + 1e-20f);
        for (int k = 0; k < 8; ++k) {
            top_idx[t * 8 + k] = best_e[k];
            top_w[t * 8 + k]   = best_s[k] * inv;
        }
    }
}

// 11f. Device-pointer `d_pos` variants for 100% static T=1 CUDA Graph Capture!
__global__ void inkling2_scaled_l2_clip_t1_dev_kernel(
    __nv_bfloat16*       __restrict__ x,          // [n_heads, head_dim]
    const float*         __restrict__ scale_w,    // [n_heads, head_dim]
    const int32_t*       __restrict__ d_pos,      // [1]
    int n_heads, int head_dim,
    float threshold,
    bool do_log_scale,
    float log_n_floor,
    float log_alpha
) {
    const int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (h >= n_heads) return;
    const int lane = threadIdx.x & 31;
    __nv_bfloat16* row = x + static_cast<size_t>(h) * head_dim;
    const float* sc = scale_w + static_cast<size_t>(h) * head_dim;

    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float v = __bfloat162float(row[d]) * sc[d];
        ss += v * v;
    }
    float mult = fminf(1.0f, threshold / (sqrtf(warp_sum(ss)) + 1e-6f));
    if (do_log_scale) {
        float pos1 = static_cast<float>(d_pos[0] + 1);
        float ratio = fmaxf(pos1 / log_n_floor, 1.0f);
        mult *= (1.0f + log_alpha * logf(ratio));
    }
    for (int d = lane; d < head_dim; d += 32) {
        row[d] = __float2bfloat16(__bfloat162float(row[d]) * sc[d] * mult);
    }
}

__global__ void inkling2_kv_norm_store_bf16_t1_dev_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    __nv_bfloat16*       __restrict__ K_cache,
    __nv_bfloat16*       __restrict__ V_cache,
    const int32_t*       __restrict__ d_pos,
    int n_kv, int head_dim, int cap, bool is_ring,
    float k_clip_thr, float eps
) {
    const int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (h >= n_kv) return;
    const int lane = threadIdx.x & 31;
    const int pos = d_pos[0];
    const int slot = is_ring ? (pos % cap) : pos;

    const __nv_bfloat16* kr = K_in + static_cast<size_t>(h) * head_dim;
    const __nv_bfloat16* vr = V_in + static_cast<size_t>(h) * head_dim;
    __nv_bfloat16* kd = K_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
    __nv_bfloat16* vd = V_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;

    float ssk = 0.0f, ssv = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float kv = __bfloat162float(kr[d]);
        float vv = __bfloat162float(vr[d]);
        ssk += kv * kv;
        ssv += vv * vv;
    }
    float k_mult = fminf(1.0f, k_clip_thr / (sqrtf(warp_sum(ssk)) + 1e-6f));
    float v_mult = rsqrtf(warp_sum(ssv) / static_cast<float>(head_dim) + eps);
    for (int d = lane; d < head_dim; d += 32) {
        kd[d] = __float2bfloat16(__bfloat162float(kr[d]) * k_mult);
        vd[d] = __float2bfloat16(__bfloat162float(vr[d]) * v_mult);
    }
}

__global__ void inkling2_kv_norm_store_fp8_t1_dev_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    uint8_t*             __restrict__ K_cache,
    float*               __restrict__ K_sc,
    uint8_t*             __restrict__ V_cache,
    float*               __restrict__ V_sc,
    const int32_t*       __restrict__ d_pos,
    int n_kv, int head_dim, int cap, bool is_ring,
    float k_clip_thr, float eps
) {
    const int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (h >= n_kv) return;
    const int lane = threadIdx.x & 31;
    const int pos = d_pos[0];
    const int slot = is_ring ? (pos % cap) : pos;

    const __nv_bfloat16* kr = K_in + static_cast<size_t>(h) * head_dim;
    const __nv_bfloat16* vr = V_in + static_cast<size_t>(h) * head_dim;

    float ssk = 0.0f, ssv = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float kv = __bfloat162float(kr[d]);
        float vv = __bfloat162float(vr[d]);
        ssk += kv * kv;
        ssv += vv * vv;
    }
    float k_mult = fminf(1.0f, k_clip_thr / (sqrtf(warp_sum(ssk)) + 1e-6f));
    float v_mult = rsqrtf(warp_sum(ssv) / static_cast<float>(head_dim) + eps);

    float kmax = 0.0f, vmax = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        kmax = fmaxf(kmax, fabsf(__bfloat162float(kr[d]) * k_mult));
        vmax = fmaxf(vmax, fabsf(__bfloat162float(vr[d]) * v_mult));
    }
    float ksc = fmaxf(warp_max(kmax) / 448.0f, 1e-8f);
    float vsc = fmaxf(warp_max(vmax) / 448.0f, 1e-8f);
    if (lane == 0) {
        K_sc[static_cast<size_t>(slot) * n_kv + h] = ksc;
        V_sc[static_cast<size_t>(slot) * n_kv + h] = vsc;
    }
    uint8_t* kd = K_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
    uint8_t* vd = V_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
    float iksc = 1.0f / ksc, ivsc = 1.0f / vsc;
    for (int d = lane; d < head_dim; d += 32) {
        kd[d] = fast_f32_to_fp8_e4m3(__bfloat162float(kr[d]) * k_mult * iksc);
        vd[d] = fast_f32_to_fp8_e4m3(__bfloat162float(vr[d]) * v_mult * ivsc);
    }
}

// 11g. FlashDecoding Split-KV T=1 Attention (Grid = (8 splits, 24 heads) = 192 CTAs -> 100% SM saturation!)
template <bool USE_FP8_KV, int N_SPLITS>
__global__ void inkling2_attn_split_t1_dev_kernel(
    const __nv_bfloat16* __restrict__ Q,         // [24, 128]
    const __nv_bfloat16* __restrict__ R,         // [24, 16]
    const __nv_bfloat16* __restrict__ rel_proj,  // [16, 1024]
    const void*          __restrict__ K_cache,
    const float*         __restrict__ K_sc,
    const void*          __restrict__ V_cache,
    const float*         __restrict__ V_sc,
    float*               __restrict__ part_m,    // [24, N_SPLITS]
    float*               __restrict__ part_l,    // [24, N_SPLITS]
    float*               __restrict__ part_o,    // [24, N_SPLITS, 128]
    const int32_t*       __restrict__ d_pos,
    int cap, int window_size, bool is_ring
) {
    constexpr int n_kv = 8;
    constexpr int D = 128;
    constexpr int d_rel = 16;
    constexpr int rel_ext = 1024;
    constexpr float attn_scale = 0.08838834764831845f;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * D];
    __shared__ float s_R[d_rel];

    const int sp   = blockIdx.x;
    const int qh   = blockIdx.y;
    const int kvh  = qh / 3;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int q_pos    = d_pos[0];
    const int kv_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int kv_end   = q_pos + 1;
    const int total_kv = kv_end - kv_start;
    const int chunk    = (total_kv + N_SPLITS - 1) / N_SPLITS;
    const int my_start = kv_start + sp * chunk;
    const int my_end   = min(kv_end, my_start + chunk);

    if (my_start >= my_end) {
        if (tid == 0) {
            part_m[qh * N_SPLITS + sp] = -1e30f;
            part_l[qh * N_SPLITS + sp] = 0.0f;
        }
        return;
    }

    const __nv_bfloat16* qrow = Q + static_cast<size_t>(qh) * D;
    float q0 = __bfloat162float(qrow[lane]);
    float q1 = __bfloat162float(qrow[lane + 32]);
    float q2 = __bfloat162float(qrow[lane + 64]);
    float q3 = __bfloat162float(qrow[lane + 96]);

    if (tid < d_rel) s_R[tid] = __bfloat162float(R[qh * d_rel + tid]);
    __syncthreads();

    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const __nv_bfloat16* K_bf = reinterpret_cast<const __nv_bfloat16*>(K_cache);
    const __nv_bfloat16* V_bf = reinterpret_cast<const __nv_bfloat16*>(V_cache);
    const uint8_t*       K_u8 = reinterpret_cast<const uint8_t*>(K_cache);
    const uint8_t*       V_u8 = reinterpret_cast<const uint8_t*>(V_cache);

    for (int kv_pos = my_start + wid; kv_pos < my_end; kv_pos += 4) {
        const int slot = is_ring ? (kv_pos % cap) : kv_pos;
        const size_t base = (static_cast<size_t>(slot) * n_kv + kvh) * D;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if constexpr (USE_FP8_KV) {
            const float ks = K_sc[static_cast<size_t>(slot) * n_kv + kvh];
            const float vs = V_sc[static_cast<size_t>(slot) * n_kv + kvh];
            k0 = fast_fp8_e4m3_to_f32(K_u8[base + lane])      * ks;
            k1 = fast_fp8_e4m3_to_f32(K_u8[base + lane + 32]) * ks;
            k2 = fast_fp8_e4m3_to_f32(K_u8[base + lane + 64]) * ks;
            k3 = fast_fp8_e4m3_to_f32(K_u8[base + lane + 96]) * ks;
            v0 = fast_fp8_e4m3_to_f32(V_u8[base + lane])      * vs;
            v1 = fast_fp8_e4m3_to_f32(V_u8[base + lane + 32]) * vs;
            v2 = fast_fp8_e4m3_to_f32(V_u8[base + lane + 64]) * vs;
            v3 = fast_fp8_e4m3_to_f32(V_u8[base + lane + 96]) * vs;
        } else {
            k0 = __bfloat162float(K_bf[base + lane]);
            k1 = __bfloat162float(K_bf[base + lane + 32]);
            k2 = __bfloat162float(K_bf[base + lane + 64]);
            k3 = __bfloat162float(K_bf[base + lane + 96]);
            v0 = __bfloat162float(V_bf[base + lane]);
            v1 = __bfloat162float(V_bf[base + lane + 32]);
            v2 = __bfloat162float(V_bf[base + lane + 64]);
            v3 = __bfloat162float(V_bf[base + lane + 96]);
        }

        float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * attn_scale;
        const int dist = q_pos - kv_pos;
        if (dist >= 0 && dist < rel_ext) {
            float rb = 0.0f;
            if (lane < 16) rb = s_R[lane] * __bfloat162float(rel_proj[lane * rel_ext + dist]);
            dot += warp_sum(rb);
        }
        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float p     = expf(dot - m_new);
        l_i = l_i * alpha + p;
        o0  = o0 * alpha + p * v0;
        o1  = o1 * alpha + p * v1;
        o2  = o2 * alpha + p * v2;
        o3  = o3 * alpha + p * v3;
        m_i = m_new;
    }

    if (lane == 0) {
        s_m[wid] = m_i;
        s_l[wid] = l_i;
    }
    s_o[wid * D + lane]      = o0;
    s_o[wid * D + lane + 32] = o1;
    s_o[wid * D + lane + 64] = o2;
    s_o[wid * D + lane + 96] = o3;
    __syncthreads();

    if (wid == 0) {
        float m_sp = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) m_sp = fmaxf(m_sp, s_m[w]);
        float l_sp = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - m_sp);
                l_sp += s_l[w] * sc;
                a0 += s_o[w * D + lane]      * sc;
                a1 += s_o[w * D + lane + 32] * sc;
                a2 += s_o[w * D + lane + 64] * sc;
                a3 += s_o[w * D + lane + 96] * sc;
            }
        }
        if (lane == 0) {
            part_m[qh * N_SPLITS + sp] = m_sp;
            part_l[qh * N_SPLITS + sp] = l_sp;
        }
        float* po = part_o + (static_cast<size_t>(qh) * N_SPLITS + sp) * D;
        po[lane]      = a0;
        po[lane + 32] = a1;
        po[lane + 64] = a2;
        po[lane + 96] = a3;
    }
}

template <int N_SPLITS>
__global__ void inkling2_attn_split_reduce_t1_kernel(
    const float*         __restrict__ part_m, // [24, N_SPLITS]
    const float*         __restrict__ part_l, // [24, N_SPLITS]
    const float*         __restrict__ part_o, // [24, N_SPLITS, 128]
    const float*         __restrict__ sinks,  // [24]
    __nv_bfloat16*       __restrict__ out     // [24, 128]
) {
    constexpr int D = 128;
    const int qh = blockIdx.x;
    const int d  = threadIdx.x; // 0..127

    const float sink_logit = sinks[qh];
    float m_all = sink_logit;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        if (part_l[qh * N_SPLITS + s] > 0.0f) {
            m_all = fmaxf(m_all, part_m[qh * N_SPLITS + s]);
        }
    }
    float l_all = expf(sink_logit - m_all);
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        float ls = part_l[qh * N_SPLITS + s];
        if (ls > 0.0f) {
            float sc = expf(part_m[qh * N_SPLITS + s] - m_all);
            l_all += ls * sc;
            acc += part_o[(static_cast<size_t>(qh) * N_SPLITS + s) * D + d] * sc;
        }
    }
    out[static_cast<size_t>(qh) * D + d] = __float2bfloat16(acc / l_all);
}

// ============================================================================
// 12. GROUPED BLACKWELL TENSOR CORE MoE FOR PREFILL (`T > 16`)
//     Zero host sync! Builds expert-sorted tiles of BM=16 tokens, multiplies using
//     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` with weights loaded ONCE
//     from HBM per tile (16x-32x less HBM traffic, 400 TF BF16 TC compute!).
// ============================================================================
struct MoeTileDesc {
    int32_t expert;
    int32_t m_start;
    int32_t m_count;
};

__device__ __forceinline__ void inkling2_mma_m16n8k16_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t f2_to_bf16x2_u32(float2 f2, float scale) {
    __nv_bfloat162 bf = __floats2bfloat162_rn(f2.x * scale, f2.y * scale);
    return *reinterpret_cast<const uint32_t*>(&bf);
}

__device__ __forceinline__ void inkling2_mma_m16n8k16_f16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ __half2 cvt_e2m1x2_h2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t out_h2;
    uint16_t in_u16 = static_cast<uint16_t>(packed);
    asm("{ .reg .b8 __b0, __b1;           \n"
        "  mov.b16 {__b0, __b1}, %1;      \n"
        "  cvt.rn.f16x2.e2m1x2 %0, __b0; }\n"
        : "=r"(out_h2) : "h"(in_u16));
    return *reinterpret_cast<const __half2*>(&out_h2);
#else
    float2 f = cvt_e2m1x2_f32(packed);
    return __floats2half2_rn(f.x, f.y);
#endif
}

__device__ __forceinline__ __half2 cvt_e4m3x2_h2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out_h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_h2) : "h"(packed));
    return *reinterpret_cast<const __half2*>(&out_h2);
#else
    float2 f = cvt_e4m3x2_f32(packed);
    return __floats2half2_rn(f.x, f.y);
#endif
}

__device__ __forceinline__ __half2 bcast_e4m3_h2(uint8_t b) {
    uint16_t pair = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
    return cvt_e4m3x2_h2(pair);
}

__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Single-CTA GPU bucketing for T <= 1024 (T*8 <= 8192):
// Builds expert offsets, sorted_tk[slot], tk_to_slot[tk], and BM=32 tile descriptors!
__global__ void inkling2_moe_bucket_prep_kernel(
    const int32_t* __restrict__ top_idx,    // [T*8]
    int32_t*       __restrict__ sorted_tk,  // [T*8] -> original tk index
    int32_t*       __restrict__ tk_to_slot, // [T*8] -> sorted slot index
    MoeTileDesc*   __restrict__ tiles,      // [max_tiles]
    int32_t*       __restrict__ num_tiles,  // [1]
    int total_tk, int E, int max_tiles
) {
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_cur[128];

    const int tid = threadIdx.x; // 256 threads
    if (tid < E) s_cnt[tid] = 0;
    __syncthreads();

    for (int tk = tid; tk < total_tk; tk += blockDim.x) {
        int e = top_idx[tk];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        int nt  = 0;
        for (int e = 0; e < E; ++e) {
            s_cur[e] = sum;
            int c = s_cnt[e];
            for (int off = 0; off < c; off += 32) {
                int mc = (c - off > 32) ? 32 : (c - off);
                if (nt < max_tiles) {
                    tiles[nt++] = MoeTileDesc{e, sum + off, mc};
                }
            }
            sum += c;
        }
        *num_tiles = nt;
    }
    __syncthreads();

    for (int tk = tid; tk < total_tk; tk += blockDim.x) {
        int e = top_idx[tk];
        int slot = atomicAdd(&s_cur[e], 1);
        sorted_tk[slot] = tk;
        tk_to_slot[tk]  = slot;
    }
}

__global__ void inkling2_moe_gather_x_kernel(
    const __nv_bfloat16* __restrict__ x_in,      // [T, H]
    const int32_t*       __restrict__ sorted_tk, // [T*8]
    __nv_bfloat16*       __restrict__ x_sorted,  // [T*8, H]
    int H
) {
    const int slot = blockIdx.x;
    const int tok  = sorted_tk[slot] >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(x_in + static_cast<size_t>(tok) * H);
    uint4*       dst = reinterpret_cast<uint4*>(x_sorted + static_cast<size_t>(slot) * H);
    const int H8 = H >> 3;
    for (int i = threadIdx.x; i < H8; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// Grouped NVFP4 W13 + SiTU-GLU Native FP16 Tensor Core Prefill (BM=32, BN=32, BK=32!)
// 1-instruction `cvt.rn.f16x2.e2m1x2` + 1-instruction `cvt.rn.f16x2.e4m3x2` + `__hmul2` + 2x M-reuse!
__global__ void inkling2_moe_nvfp4_tc_w13_situ_kernel(
    const __nv_bfloat16* __restrict__ x_sorted, // [T*8, H]
    const MoeTileDesc*   __restrict__ tiles,
    const int32_t*       __restrict__ num_tiles,
    const uint8_t*       __restrict__ w13_q4,   // [E, 2I, H/2]
    const uint8_t*       __restrict__ w13_s1,   // [E, 2I, H/16]
    const float*         __restrict__ w13_s2,   // [E]
    __nv_bfloat16*       __restrict__ mid_sorted,// [T*8, I]
    int H, int I, float gate_beta, float up_beta
) {
    if (static_cast<int>(blockIdx.y) >= *num_tiles) return;
    const MoeTileDesc td = tiles[blockIdx.y];
    const int e       = td.expert;
    const int m_start = td.m_start;
    const int m_count = td.m_count;

    __shared__ __half s_X[32 * 32]; // 2 KiB

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2; // 0..7
    const int tid4 = lane & 3;  // 0..3

    const int row_i = blockIdx.x * 32 + wid * 8 + gid;
    const int K_half = H >> 1;
    const int K_blk  = H >> 4;
    const size_t e_q4 = static_cast<size_t>(e) * (2 * I) * K_half;
    const size_t e_s1 = static_cast<size_t>(e) * (2 * I) * K_blk;
    const uint8_t* g_q4 = w13_q4 + e_q4 + static_cast<size_t>(row_i) * K_half;
    const uint8_t* u_q4 = w13_q4 + e_q4 + static_cast<size_t>(row_i + I) * K_half;
    const uint8_t* g_s1 = w13_s1 + e_s1 + static_cast<size_t>(row_i) * K_blk;
    const uint8_t* u_s1 = w13_s1 + e_s1 + static_cast<size_t>(row_i + I) * K_blk;

    float acc_g0[4] = {0, 0, 0, 0}, acc_g1[4] = {0, 0, 0, 0};
    float acc_u0[4] = {0, 0, 0, 0}, acc_u1[4] = {0, 0, 0, 0};
    const bool has_m1 = (m_count > 16);

    for (int kb2 = 0; kb2 < K_blk; kb2 += 2) {
        // Load X[0..31, kb2*16..kb2*16+31] BF16 -> s_X __half (128 threads x 8 elems = 1024 elems)
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int xm = pass * 16 + (tid >> 3);
            const int xk = (tid & 7) * 4;
            if (xm < m_count) {
                uint2 xv = *reinterpret_cast<const uint2*>(
                    x_sorted + static_cast<size_t>(m_start + xm) * H + kb2 * 16 + xk);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                __half2 h0 = __floats2half2_rn(f0.x, f0.y);
                __half2 h1 = __floats2half2_rn(f1.x, f1.y);
                *reinterpret_cast<uint2*>(&s_X[xm * 32 + xk]) = make_uint2(h2_to_u32(h0), h2_to_u32(h1));
            } else {
                *reinterpret_cast<uint2*>(&s_X[xm * 32 + xk]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kb   = kb2 + sub;
            const int koff = sub * 16;

            // Load & dequantize weights ONCE in native FP16, reuse across BOTH M=0..15 and M=16..31!
            const __half2 sg = bcast_e4m3_h2(g_s1[kb]);
            const __half2 su = bcast_e4m3_h2(u_s1[kb]);
            uint32_t bg0 = h2_to_u32(__hmul2(cvt_e2m1x2_h2(g_q4[kb * 8 + tid4]),     sg));
            uint32_t bg1 = h2_to_u32(__hmul2(cvt_e2m1x2_h2(g_q4[kb * 8 + 4 + tid4]), sg));
            uint32_t bu0 = h2_to_u32(__hmul2(cvt_e2m1x2_h2(u_q4[kb * 8 + tid4]),     su));
            uint32_t bu1 = h2_to_u32(__hmul2(cvt_e2m1x2_h2(u_q4[kb * 8 + 4 + tid4]), su));

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[gid * 32 + koff + 2 * tid4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 8) * 32 + koff + 2 * tid4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[gid * 32 + koff + 8 + 2 * tid4]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 8) * 32 + koff + 8 + 2 * tid4]);
            inkling2_mma_m16n8k16_f16(acc_g0, a0, a1, a2, a3, bg0, bg1);
            inkling2_mma_m16n8k16_f16(acc_u0, a0, a1, a2, a3, bu0, bu1);

            if (has_m1) {
                uint32_t c0 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 16) * 32 + koff + 2 * tid4]);
                uint32_t c1 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 24) * 32 + koff + 2 * tid4]);
                uint32_t c2 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 16) * 32 + koff + 8 + 2 * tid4]);
                uint32_t c3 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 24) * 32 + koff + 8 + 2 * tid4]);
                inkling2_mma_m16n8k16_f16(acc_g1, c0, c1, c2, c3, bg0, bg1);
                inkling2_mma_m16n8k16_f16(acc_u1, c0, c1, c2, c3, bu0, bu1);
            }
        }
        __syncthreads();
    }

    const float s2 = w13_s2[e];
    const int col_base = blockIdx.x * 32 + wid * 8 + 2 * tid4;
    auto store_pair = [&](int mr, float g0, float u0, float g1, float u1) {
        if (mr < m_count) {
            mid_sorted[static_cast<size_t>(m_start + mr) * I + col_base + 0] =
                __float2bfloat16(situ_glu(g0 * s2, u0 * s2, gate_beta, up_beta));
            mid_sorted[static_cast<size_t>(m_start + mr) * I + col_base + 1] =
                __float2bfloat16(situ_glu(g1 * s2, u1 * s2, gate_beta, up_beta));
        }
    };
    store_pair(gid,      acc_g0[0], acc_u0[0], acc_g0[1], acc_u0[1]);
    store_pair(gid + 8,  acc_g0[2], acc_u0[2], acc_g0[3], acc_u0[3]);
    if (has_m1) {
        store_pair(gid + 16, acc_g1[0], acc_u1[0], acc_g1[1], acc_u1[1]);
        store_pair(gid + 24, acc_g1[2], acc_u1[2], acc_g1[3], acc_u1[3]);
    }
}

// Grouped NVFP4 W2 Native FP16 Tensor Core Prefill (BM=32, BN=32, BK=32!)
__global__ void inkling2_moe_nvfp4_tc_w2_kernel(
    const __nv_bfloat16* __restrict__ mid_sorted, // [T*8, I]
    const MoeTileDesc*   __restrict__ tiles,
    const int32_t*       __restrict__ num_tiles,
    const uint8_t*       __restrict__ w2_q4,      // [E, H, I/2]
    const uint8_t*       __restrict__ w2_s1,      // [E, H, I/16]
    const float*         __restrict__ w2_s2,      // [E]
    __nv_bfloat16*       __restrict__ out_sorted, // [T*8, H]
    int H, int I
) {
    if (static_cast<int>(blockIdx.y) >= *num_tiles) return;
    const MoeTileDesc td = tiles[blockIdx.y];
    const int e       = td.expert;
    const int m_start = td.m_start;
    const int m_count = td.m_count;

    __shared__ __half s_X[32 * 32];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int row_h  = blockIdx.x * 32 + wid * 8 + gid;
    const int K_half = I >> 1;
    const int K_blk  = I >> 4;
    const uint8_t* q4 = w2_q4 + (static_cast<size_t>(e) * H + row_h) * K_half;
    const uint8_t* s1 = w2_s1 + (static_cast<size_t>(e) * H + row_h) * K_blk;

    float acc0[4] = {0, 0, 0, 0}, acc1[4] = {0, 0, 0, 0};
    const bool has_m1 = (m_count > 16);

    for (int kb2 = 0; kb2 < K_blk; kb2 += 2) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int xm = pass * 16 + (tid >> 3);
            const int xk = (tid & 7) * 4;
            if (xm < m_count) {
                uint2 xv = *reinterpret_cast<const uint2*>(
                    mid_sorted + static_cast<size_t>(m_start + xm) * I + kb2 * 16 + xk);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                __half2 h0 = __floats2half2_rn(f0.x, f0.y);
                __half2 h1 = __floats2half2_rn(f1.x, f1.y);
                *reinterpret_cast<uint2*>(&s_X[xm * 32 + xk]) = make_uint2(h2_to_u32(h0), h2_to_u32(h1));
            } else {
                *reinterpret_cast<uint2*>(&s_X[xm * 32 + xk]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kb   = kb2 + sub;
            const int koff = sub * 16;
            const __half2 sc = bcast_e4m3_h2(s1[kb]);
            uint32_t b0 = h2_to_u32(__hmul2(cvt_e2m1x2_h2(q4[kb * 8 + tid4]),     sc));
            uint32_t b1 = h2_to_u32(__hmul2(cvt_e2m1x2_h2(q4[kb * 8 + 4 + tid4]), sc));

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[gid * 32 + koff + 2 * tid4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 8) * 32 + koff + 2 * tid4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[gid * 32 + koff + 8 + 2 * tid4]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 8) * 32 + koff + 8 + 2 * tid4]);
            inkling2_mma_m16n8k16_f16(acc0, a0, a1, a2, a3, b0, b1);

            if (has_m1) {
                uint32_t c0 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 16) * 32 + koff + 2 * tid4]);
                uint32_t c1 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 24) * 32 + koff + 2 * tid4]);
                uint32_t c2 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 16) * 32 + koff + 8 + 2 * tid4]);
                uint32_t c3 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 24) * 32 + koff + 8 + 2 * tid4]);
                inkling2_mma_m16n8k16_f16(acc1, c0, c1, c2, c3, b0, b1);
            }
        }
        __syncthreads();
    }

    const float s2 = w2_s2[e];
    const int col_base = blockIdx.x * 32 + wid * 8 + 2 * tid4;
    auto store_pair = [&](int mr, float v0, float v1) {
        if (mr < m_count) {
            out_sorted[static_cast<size_t>(m_start + mr) * H + col_base + 0] = __float2bfloat16(v0 * s2);
            out_sorted[static_cast<size_t>(m_start + mr) * H + col_base + 1] = __float2bfloat16(v1 * s2);
        }
    };
    store_pair(gid,      acc0[0], acc0[1]);
    store_pair(gid + 8,  acc0[2], acc0[3]);
    if (has_m1) {
        store_pair(gid + 16, acc1[0], acc1[1]);
        store_pair(gid + 24, acc1[2], acc1[3]);
    }
}

// Grouped MXFP8 W13 + SiTU-GLU Native FP16 Tensor Core Prefill (L20..23, BM=32, BN=32, BK=32)
__global__ void inkling2_moe_mxfp8_tc_w13_situ_kernel(
    const __nv_bfloat16* __restrict__ x_sorted,
    const MoeTileDesc*   __restrict__ tiles,
    const int32_t*       __restrict__ num_tiles,
    const uint8_t*       __restrict__ w13_fp8,  // [E, 2I, H]
    const uint8_t*       __restrict__ w13_sc,   // [E, 2I, H/32]
    __nv_bfloat16*       __restrict__ mid_sorted,
    int H, int I, float gate_beta, float up_beta
) {
    if (static_cast<int>(blockIdx.y) >= *num_tiles) return;
    const MoeTileDesc td = tiles[blockIdx.y];
    const int e       = td.expert;
    const int m_start = td.m_start;
    const int m_count = td.m_count;

    __shared__ __half s_X[32 * 32]; // 2 KiB

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int row_i = blockIdx.x * 32 + wid * 8 + gid;
    const int K_blk = H >> 5;
    const size_t e_w  = static_cast<size_t>(e) * (2 * I) * H;
    const size_t e_sc = static_cast<size_t>(e) * (2 * I) * K_blk;
    const uint8_t* gw = w13_fp8 + e_w  + static_cast<size_t>(row_i) * H;
    const uint8_t* uw = w13_fp8 + e_w  + static_cast<size_t>(row_i + I) * H;
    const uint8_t* gs = w13_sc  + e_sc + static_cast<size_t>(row_i) * K_blk;
    const uint8_t* us = w13_sc  + e_sc + static_cast<size_t>(row_i + I) * K_blk;

    float acc_g0[4] = {0, 0, 0, 0}, acc_g1[4] = {0, 0, 0, 0};
    float acc_u0[4] = {0, 0, 0, 0}, acc_u1[4] = {0, 0, 0, 0};
    const bool has_m1 = (m_count > 16);

    for (int kb = 0; kb < K_blk; ++kb) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int xm = pass * 16 + (tid >> 3);
            const int xk = (tid & 7) * 4;
            if (xm < m_count) {
                uint2 xv = *reinterpret_cast<const uint2*>(
                    x_sorted + static_cast<size_t>(m_start + xm) * H + kb * 32 + xk);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                __half2 h0 = __floats2half2_rn(f0.x, f0.y);
                __half2 h1 = __floats2half2_rn(f1.x, f1.y);
                *reinterpret_cast<uint2*>(&s_X[xm * 32 + xk]) = make_uint2(h2_to_u32(h0), h2_to_u32(h1));
            } else {
                *reinterpret_cast<uint2*>(&s_X[xm * 32 + xk]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const __half2 sg = __float2half2_rn(ue8m0_to_f32(gs[kb]));
        const __half2 su = __float2half2_rn(ue8m0_to_f32(us[kb]));
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int koff = sub * 16;
            const int wbase = kb * 32 + koff;
            uint16_t gp0 = *reinterpret_cast<const uint16_t*>(gw + wbase + 2 * tid4);
            uint16_t gp1 = *reinterpret_cast<const uint16_t*>(gw + wbase + 8 + 2 * tid4);
            uint16_t up0 = *reinterpret_cast<const uint16_t*>(uw + wbase + 2 * tid4);
            uint16_t up1 = *reinterpret_cast<const uint16_t*>(uw + wbase + 8 + 2 * tid4);

            uint32_t bg0 = h2_to_u32(__hmul2(cvt_e4m3x2_h2(gp0), sg));
            uint32_t bg1 = h2_to_u32(__hmul2(cvt_e4m3x2_h2(gp1), sg));
            uint32_t bu0 = h2_to_u32(__hmul2(cvt_e4m3x2_h2(up0), su));
            uint32_t bu1 = h2_to_u32(__hmul2(cvt_e4m3x2_h2(up1), su));

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[gid * 32 + koff + 2 * tid4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 8) * 32 + koff + 2 * tid4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[gid * 32 + koff + 8 + 2 * tid4]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 8) * 32 + koff + 8 + 2 * tid4]);
            inkling2_mma_m16n8k16_f16(acc_g0, a0, a1, a2, a3, bg0, bg1);
            inkling2_mma_m16n8k16_f16(acc_u0, a0, a1, a2, a3, bu0, bu1);

            if (has_m1) {
                uint32_t c0 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 16) * 32 + koff + 2 * tid4]);
                uint32_t c1 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 24) * 32 + koff + 2 * tid4]);
                uint32_t c2 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 16) * 32 + koff + 8 + 2 * tid4]);
                uint32_t c3 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 24) * 32 + koff + 8 + 2 * tid4]);
                inkling2_mma_m16n8k16_f16(acc_g1, c0, c1, c2, c3, bg0, bg1);
                inkling2_mma_m16n8k16_f16(acc_u1, c0, c1, c2, c3, bu0, bu1);
            }
        }
        __syncthreads();
    }

    const int col_base = blockIdx.x * 32 + wid * 8 + 2 * tid4;
    auto store_pair = [&](int mr, float g0, float u0, float g1, float u1) {
        if (mr < m_count) {
            mid_sorted[static_cast<size_t>(m_start + mr) * I + col_base + 0] =
                __float2bfloat16(situ_glu(g0, u0, gate_beta, up_beta));
            mid_sorted[static_cast<size_t>(m_start + mr) * I + col_base + 1] =
                __float2bfloat16(situ_glu(g1, u1, gate_beta, up_beta));
        }
    };
    store_pair(gid,      acc_g0[0], acc_u0[0], acc_g0[1], acc_u0[1]);
    store_pair(gid + 8,  acc_g0[2], acc_u0[2], acc_g0[3], acc_u0[3]);
    if (has_m1) {
        store_pair(gid + 16, acc_g1[0], acc_u1[0], acc_g1[1], acc_u1[1]);
        store_pair(gid + 24, acc_g1[2], acc_u1[2], acc_g1[3], acc_u1[3]);
    }
}

// Grouped MXFP8 W2 Native FP16 Tensor Core Prefill (L20..23, BM=32, BN=32, BK=32)
__global__ void inkling2_moe_mxfp8_tc_w2_kernel(
    const __nv_bfloat16* __restrict__ mid_sorted,
    const MoeTileDesc*   __restrict__ tiles,
    const int32_t*       __restrict__ num_tiles,
    const uint8_t*       __restrict__ w2_fp8,
    const uint8_t*       __restrict__ w2_sc,
    __nv_bfloat16*       __restrict__ out_sorted,
    int H, int I
) {
    if (static_cast<int>(blockIdx.y) >= *num_tiles) return;
    const MoeTileDesc td = tiles[blockIdx.y];
    const int e       = td.expert;
    const int m_start = td.m_start;
    const int m_count = td.m_count;

    __shared__ __half s_X[32 * 32];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int row_h = blockIdx.x * 32 + wid * 8 + gid;
    const int K_blk = I >> 5;
    const uint8_t* wp = w2_fp8 + (static_cast<size_t>(e) * H + row_h) * I;
    const uint8_t* sp = w2_sc  + (static_cast<size_t>(e) * H + row_h) * K_blk;

    float acc0[4] = {0, 0, 0, 0}, acc1[4] = {0, 0, 0, 0};
    const bool has_m1 = (m_count > 16);

    for (int kb = 0; kb < K_blk; ++kb) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int xm = pass * 16 + (tid >> 3);
            const int xk = (tid & 7) * 4;
            if (xm < m_count) {
                uint2 xv = *reinterpret_cast<const uint2*>(
                    mid_sorted + static_cast<size_t>(m_start + xm) * I + kb * 32 + xk);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                __half2 h0 = __floats2half2_rn(f0.x, f0.y);
                __half2 h1 = __floats2half2_rn(f1.x, f1.y);
                *reinterpret_cast<uint2*>(&s_X[xm * 32 + xk]) = make_uint2(h2_to_u32(h0), h2_to_u32(h1));
            } else {
                *reinterpret_cast<uint2*>(&s_X[xm * 32 + xk]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const __half2 sc = __float2half2_rn(ue8m0_to_f32(sp[kb]));
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int koff = sub * 16;
            const int wbase = kb * 32 + koff;
            uint16_t p0 = *reinterpret_cast<const uint16_t*>(wp + wbase + 2 * tid4);
            uint16_t p1 = *reinterpret_cast<const uint16_t*>(wp + wbase + 8 + 2 * tid4);
            uint32_t b0 = h2_to_u32(__hmul2(cvt_e4m3x2_h2(p0), sc));
            uint32_t b1 = h2_to_u32(__hmul2(cvt_e4m3x2_h2(p1), sc));

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_X[gid * 32 + koff + 2 * tid4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 8) * 32 + koff + 2 * tid4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_X[gid * 32 + koff + 8 + 2 * tid4]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 8) * 32 + koff + 8 + 2 * tid4]);
            inkling2_mma_m16n8k16_f16(acc0, a0, a1, a2, a3, b0, b1);

            if (has_m1) {
                uint32_t c0 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 16) * 32 + koff + 2 * tid4]);
                uint32_t c1 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 24) * 32 + koff + 2 * tid4]);
                uint32_t c2 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 16) * 32 + koff + 8 + 2 * tid4]);
                uint32_t c3 = *reinterpret_cast<const uint32_t*>(&s_X[(gid + 24) * 32 + koff + 8 + 2 * tid4]);
                inkling2_mma_m16n8k16_f16(acc1, c0, c1, c2, c3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int col_base = blockIdx.x * 32 + wid * 8 + 2 * tid4;
    auto store_pair = [&](int mr, float v0, float v1) {
        if (mr < m_count) {
            out_sorted[static_cast<size_t>(m_start + mr) * H + col_base + 0] = __float2bfloat16(v0);
            out_sorted[static_cast<size_t>(m_start + mr) * H + col_base + 1] = __float2bfloat16(v1);
        }
    };
    store_pair(gid,      acc0[0], acc0[1]);
    store_pair(gid + 8,  acc0[2], acc0[3]);
    if (has_m1) {
        store_pair(gid + 16, acc1[0], acc1[1]);
        store_pair(gid + 24, acc1[2], acc1[3]);
    }
}

// Scatter-reduce sorted expert outputs back to [T, H] weighted by top_w[T, 8]
__global__ void inkling2_moe_scatter_reduce_kernel(
    const __nv_bfloat16* __restrict__ out_sorted, // [T*8, H]
    const int32_t*       __restrict__ tk_to_slot, // [T*8]
    const float*         __restrict__ top_w,      // [T, 8]
    __nv_bfloat16*       __restrict__ out,        // [T, H]
    int H
) {
    const int t = blockIdx.x;
    int slots[8];
    float ws[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        slots[k] = tk_to_slot[t * 8 + k];
        ws[k]    = top_w[t * 8 + k];
    }
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc += ws[k] * __bfloat162float(out_sorted[static_cast<size_t>(slots[k]) * H + i]);
        }
        dst[i] = __float2bfloat16(acc);
    }
}

// ============================================================================
// 13. FLASHATTENTION-2 TENSOR CORE PREFILL (`B_Q = 64, B_K = 32, D = 128`)
//     4 warps x 16 Q rows share `s_KV[32][136]` (padded to eliminate 32-way V bank conflicts!):
//     64x fewer KV HBM reads vs scalar, 4x fewer than BQ=16, register-resident online softmax
//     (ZERO s_S / s_P SMEM traffic!), exact RelPosBias + SWA-1024/Full + per-token sink!
//     Static SMEM = 31.5 KiB, 0B stack, 0B spills!
// ============================================================================
template <bool USE_FP8_KV>
__global__ void inkling2_attn_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ Q,         // [T, 24, 128]
    const __nv_bfloat16* __restrict__ R,         // [T, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj,  // [16, 1024]
    const float*         __restrict__ sinks,     // [T, 24]
    const void*          __restrict__ K_cache,   // [cap, 8, 128]
    const float*         __restrict__ K_sc,      // [cap, 8]
    const void*          __restrict__ V_cache,   // [cap, 8, 128]
    const float*         __restrict__ V_sc,      // [cap, 8]
    __nv_bfloat16*       __restrict__ out,       // [T, 24, 128]
    int T, int pos_offset, int cap, int window_size, bool is_ring
) {
    constexpr int n_q      = 24;
    constexpr int n_kv     = 8;
    constexpr int D        = 128;
    constexpr int D_STRIDE = 136; // +8 BF16 padding -> zero 32-way bank conflicts on V column loads!
    constexpr int d_rel    = 16;
    constexpr int rel_ext  = 1024;
    constexpr int BQ       = 64;
    constexpr int BK       = 32;
    constexpr int REL_SPAN = 96;  // max dist span across BQ=64 + BK=32 is 95
    constexpr float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)

    __shared__ __nv_bfloat16 s_Q[BQ * D];           // 16.0 KiB
    __shared__ float         s_R[BQ * d_rel];       //  4.0 KiB
    __shared__ __nv_bfloat16 s_KV[BK * D_STRIDE];   //  8.5 KiB (K then V, bank-conflict free)
    __shared__ __nv_bfloat16 s_rel[d_rel * REL_SPAN]; // 3.0 KiB

    const int q_blk  = blockIdx.x;
    const int qh     = blockIdx.y;
    const int kvh    = qh / 3;
    const int t0     = q_blk * BQ;
    const int q_cnt  = min(BQ, T - t0);
    if (q_cnt <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3 (each warp owns 16 queries!)
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int tid4 = lane & 3;    // 0..3
    const int q_w  = wid * 16;
    const int r0   = q_w + gid;
    const int r1   = q_w + gid + 8;

    // 1) Load Q[t0..t0+63, qh, 0..127] and R[t0..t0+63, qh, 0..15] into SMEM once
    for (int idx = tid; idx < BQ * (D / 4); idx += 128) {
        const int r  = idx / (D / 4);
        const int d4 = (idx % (D / 4)) * 4;
        if (r < q_cnt) {
            *reinterpret_cast<uint2*>(&s_Q[r * D + d4]) =
                *reinterpret_cast<const uint2*>(Q + (static_cast<size_t>(t0 + r) * n_q + qh) * D + d4);
        } else {
            *reinterpret_cast<uint2*>(&s_Q[r * D + d4]) = make_uint2(0u, 0u);
        }
    }
    for (int idx = tid; idx < BQ * d_rel; idx += 128) {
        const int r = idx / d_rel;
        const int c = idx % d_rel;
        s_R[idx] = (r < q_cnt)
            ? __bfloat162float(R[(static_cast<size_t>(t0 + r) * n_q + qh) * d_rel + c])
            : 0.0f;
    }
    __syncthreads();

    // 2) Register-resident online softmax state + full D=128 output accumulators (16 x m16n8 = 64 floats)
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float O[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        O[j][0] = 0.0f; O[j][1] = 0.0f; O[j][2] = 0.0f; O[j][3] = 0.0f;
    }

    const int q_min_pos = pos_offset + t0;
    const int q_max_pos = pos_offset + t0 + q_cnt - 1;
    const int kv_start  = (window_size > 0 && q_min_pos >= window_size) ? (q_min_pos - window_size + 1) : 0;
    const int kv_end    = q_max_pos + 1;

    const __nv_bfloat16* K_bf = reinterpret_cast<const __nv_bfloat16*>(K_cache);
    const __nv_bfloat16* V_bf = reinterpret_cast<const __nv_bfloat16*>(V_cache);
    const uint8_t*       K_u8 = reinterpret_cast<const uint8_t*>(K_cache);
    const uint8_t*       V_u8 = reinterpret_cast<const uint8_t*>(V_cache);

    auto pack_bf16x2 = [](float a, float b) -> uint32_t {
        __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&v);
    };

    for (int kv0 = kv_start; kv0 < kv_end; kv0 += BK) {
        const int kv_cnt = min(BK, kv_end - kv0);

        // 2a) Load K[kv0..kv0+kv_cnt-1, kvh, 0..127] into s_KV[32][136] BF16
        for (int idx = tid; idx < BK * (D / 4); idx += 128) {
            const int k_i = idx / (D / 4);
            const int d4  = (idx % (D / 4)) * 4;
            if (k_i < kv_cnt) {
                const int kv_pos = kv0 + k_i;
                const int slot = is_ring ? (kv_pos % cap) : kv_pos;
                const size_t base = (static_cast<size_t>(slot) * n_kv + kvh) * D + d4;
                if constexpr (USE_FP8_KV) {
                    const float ks = K_sc[static_cast<size_t>(slot) * n_kv + kvh];
                    const uint32_t w4 = *reinterpret_cast<const uint32_t*>(K_u8 + base);
                    float2 f01 = cvt_e4m3x2_f32(static_cast<uint16_t>(w4 & 0xFFFFu));
                    float2 f23 = cvt_e4m3x2_f32(static_cast<uint16_t>(w4 >> 16));
                    uint2 packed;
                    packed.x = f2_to_bf16x2_u32(f01, ks);
                    packed.y = f2_to_bf16x2_u32(f23, ks);
                    *reinterpret_cast<uint2*>(&s_KV[k_i * D_STRIDE + d4]) = packed;
                } else {
                    *reinterpret_cast<uint2*>(&s_KV[k_i * D_STRIDE + d4]) =
                        *reinterpret_cast<const uint2*>(K_bf + base);
                }
            } else {
                *reinterpret_cast<uint2*>(&s_KV[k_i * D_STRIDE + d4]) = make_uint2(0u, 0u);
            }
        }

        // 2a-rel) Coalesced load of ONLY the <=95 active RelPos columns (skipped when dist >= 1024!)
        const int d_min_tile = max(0, q_min_pos - (kv0 + kv_cnt - 1));
        const int d_max_tile = min(rel_ext - 1, q_max_pos - kv0);
        const bool need_rel  = (d_min_tile <= d_max_tile);
        if (need_rel) {
            const int d_span = d_max_tile - d_min_tile + 1;
            for (int idx = tid; idx < d_rel * d_span; idx += 128) {
                const int r  = idx / d_span;
                const int dc = idx % d_span;
                s_rel[r * REL_SPAN + dc] = rel_proj[r * rel_ext + d_min_tile + dc];
            }
        }
        __syncthreads();

        // 2b) Each warp computes its own S[16, 32] = Q[q_w..q_w+15] @ K[0..31]^T in registers!
        float S0[4] = {0, 0, 0, 0};
        float S1[4] = {0, 0, 0, 0};
        float S2[4] = {0, 0, 0, 0};
        float S3[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int kd = 0; kd < D; kd += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[r0 * D + kd + 2 * tid4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[r1 * D + kd + 2 * tid4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[r0 * D + kd + 8 + 2 * tid4]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[r1 * D + kd + 8 + 2 * tid4]);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_KV[(0  + gid) * D_STRIDE + kd + 2 * tid4]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_KV[(0  + gid) * D_STRIDE + kd + 8 + 2 * tid4]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_KV[(8  + gid) * D_STRIDE + kd + 2 * tid4]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_KV[(8  + gid) * D_STRIDE + kd + 8 + 2 * tid4]);
            uint32_t b20 = *reinterpret_cast<const uint32_t*>(&s_KV[(16 + gid) * D_STRIDE + kd + 2 * tid4]);
            uint32_t b21 = *reinterpret_cast<const uint32_t*>(&s_KV[(16 + gid) * D_STRIDE + kd + 8 + 2 * tid4]);
            uint32_t b30 = *reinterpret_cast<const uint32_t*>(&s_KV[(24 + gid) * D_STRIDE + kd + 2 * tid4]);
            uint32_t b31 = *reinterpret_cast<const uint32_t*>(&s_KV[(24 + gid) * D_STRIDE + kd + 8 + 2 * tid4]);

            inkling2_mma_m16n8k16_bf16(S0, a0, a1, a2, a3, b00, b01);
            inkling2_mma_m16n8k16_bf16(S1, a0, a1, a2, a3, b10, b11);
            inkling2_mma_m16n8k16_bf16(S2, a0, a1, a2, a3, b20, b21);
            inkling2_mma_m16n8k16_bf16(S3, a0, a1, a2, a3, b30, b31);
        }

        // 2c) Scale + RelPosBias + Causal/SWA Mask + Warp-local Online Softmax (ZERO SMEM!)
        auto eval_score = [&](int qr, int kc, float val) -> float {
            const int q_pos  = pos_offset + t0 + qr;
            const int kv_pos = kv0 + kc;
            const int dist   = q_pos - kv_pos;
            if (qr >= q_cnt || kc >= kv_cnt || dist < 0 || (window_size > 0 && dist >= window_size)) {
                return -1e30f;
            }
            float sc = val * attn_scale;
            if (need_rel && dist < rel_ext) {
                const int dc = dist - d_min_tile;
                float rb = 0.0f;
                #pragma unroll
                for (int r = 0; r < d_rel; ++r) {
                    rb += s_R[qr * d_rel + r] * __bfloat162float(s_rel[r * REL_SPAN + dc]);
                }
                sc += rb;
            }
            return sc;
        };

        const int c0 = 2 * tid4;
        S0[0] = eval_score(r0, c0 +  0, S0[0]); S0[1] = eval_score(r0, c0 +  1, S0[1]);
        S0[2] = eval_score(r1, c0 +  0, S0[2]); S0[3] = eval_score(r1, c0 +  1, S0[3]);
        S1[0] = eval_score(r0, c0 +  8, S1[0]); S1[1] = eval_score(r0, c0 +  9, S1[1]);
        S1[2] = eval_score(r1, c0 +  8, S1[2]); S1[3] = eval_score(r1, c0 +  9, S1[3]);
        S2[0] = eval_score(r0, c0 + 16, S2[0]); S2[1] = eval_score(r0, c0 + 17, S2[1]);
        S2[2] = eval_score(r1, c0 + 16, S2[2]); S2[3] = eval_score(r1, c0 + 17, S2[3]);
        S3[0] = eval_score(r0, c0 + 24, S3[0]); S3[1] = eval_score(r0, c0 + 25, S3[1]);
        S3[2] = eval_score(r1, c0 + 24, S3[2]); S3[3] = eval_score(r1, c0 + 25, S3[3]);

        // 4-lane reduction across tid4 in {0..3} (same gid -> exact same Q row!)
        float mt0 = fmaxf(fmaxf(fmaxf(S0[0], S0[1]), fmaxf(S1[0], S1[1])),
                          fmaxf(fmaxf(S2[0], S2[1]), fmaxf(S3[0], S3[1])));
        float mt1 = fmaxf(fmaxf(fmaxf(S0[2], S0[3]), fmaxf(S1[2], S1[3])),
                          fmaxf(fmaxf(S2[2], S2[3]), fmaxf(S3[2], S3[3])));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

        const float mn0 = fmaxf(m0, mt0);
        const float mn1 = fmaxf(m1, mt1);
        const float al0 = (m0 > -1e29f) ? expf(m0 - mn0) : 0.0f;
        const float al1 = (m1 > -1e29f) ? expf(m1 - mn1) : 0.0f;

        auto exp_mask = [](float v, float m) -> float { return (v > -1e29f) ? expf(v - m) : 0.0f; };
        const float p00 = exp_mask(S0[0], mn0), p01 = exp_mask(S0[1], mn0);
        const float p02 = exp_mask(S0[2], mn1), p03 = exp_mask(S0[3], mn1);
        const float p10 = exp_mask(S1[0], mn0), p11 = exp_mask(S1[1], mn0);
        const float p12 = exp_mask(S1[2], mn1), p13 = exp_mask(S1[3], mn1);
        const float p20 = exp_mask(S2[0], mn0), p21 = exp_mask(S2[1], mn0);
        const float p22 = exp_mask(S2[2], mn1), p23 = exp_mask(S2[3], mn1);
        const float p30 = exp_mask(S3[0], mn0), p31 = exp_mask(S3[1], mn0);
        const float p32 = exp_mask(S3[2], mn1), p33 = exp_mask(S3[3], mn1);

        float ls0 = (p00 + p01) + (p10 + p11) + (p20 + p21) + (p30 + p31);
        float ls1 = (p02 + p03) + (p12 + p13) + (p22 + p23) + (p32 + p33);
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
        m0 = mn0; l0 = l0 * al0 + ls0;
        m1 = mn1; l1 = l1 * al1 + ls1;

        // Pack P directly into m16n8k16 A-fragments (1-to-1 match with S output layout!)
        const uint32_t pa0 = pack_bf16x2(p00, p01);
        const uint32_t pa1 = pack_bf16x2(p02, p03);
        const uint32_t pa2 = pack_bf16x2(p10, p11);
        const uint32_t pa3 = pack_bf16x2(p12, p13);
        const uint32_t pb0 = pack_bf16x2(p20, p21);
        const uint32_t pb1 = pack_bf16x2(p22, p23);
        const uint32_t pb2 = pack_bf16x2(p30, p31);
        const uint32_t pb3 = pack_bf16x2(p32, p33);

        // Wait for all warps to finish reading K from s_KV before overwriting with V
        __syncthreads();

        // 2d) Load V[kv0..kv0+kv_cnt-1, kvh, 0..127] into s_KV[32][136] BF16
        for (int idx = tid; idx < BK * (D / 4); idx += 128) {
            const int k_i = idx / (D / 4);
            const int d4  = (idx % (D / 4)) * 4;
            if (k_i < kv_cnt) {
                const int kv_pos = kv0 + k_i;
                const int slot = is_ring ? (kv_pos % cap) : kv_pos;
                const size_t base = (static_cast<size_t>(slot) * n_kv + kvh) * D + d4;
                if constexpr (USE_FP8_KV) {
                    const float vs = V_sc[static_cast<size_t>(slot) * n_kv + kvh];
                    const uint32_t w4 = *reinterpret_cast<const uint32_t*>(V_u8 + base);
                    float2 f01 = cvt_e4m3x2_f32(static_cast<uint16_t>(w4 & 0xFFFFu));
                    float2 f23 = cvt_e4m3x2_f32(static_cast<uint16_t>(w4 >> 16));
                    uint2 packed;
                    packed.x = f2_to_bf16x2_u32(f01, vs);
                    packed.y = f2_to_bf16x2_u32(f23, vs);
                    *reinterpret_cast<uint2*>(&s_KV[k_i * D_STRIDE + d4]) = packed;
                } else {
                    *reinterpret_cast<uint2*>(&s_KV[k_i * D_STRIDE + d4]) =
                        *reinterpret_cast<const uint2*>(V_bf + base);
                }
            } else {
                *reinterpret_cast<uint2*>(&s_KV[k_i * D_STRIDE + d4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // 2e) Rescale O and accumulate O[16, 128] += P[16, 32] @ V[32, 128] (ZERO bank conflicts!)
        auto pack_v2 = [&](int k_idx, int d_col) -> uint32_t {
            __nv_bfloat162 p;
            p.x = s_KV[k_idx * D_STRIDE + d_col];
            p.y = s_KV[(k_idx + 1) * D_STRIDE + d_col];
            return *reinterpret_cast<const uint32_t*>(&p);
        };
        const int k0 = 2 * tid4;
        const int k1 = k0 + 8;
        const int k2 = k0 + 16;
        const int k3 = k0 + 24;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            O[j][0] *= al0; O[j][1] *= al0;
            O[j][2] *= al1; O[j][3] *= al1;
            const int d_col = j * 8 + gid;
            inkling2_mma_m16n8k16_bf16(O[j], pa0, pa1, pa2, pa3, pack_v2(k0, d_col), pack_v2(k1, d_col));
            inkling2_mma_m16n8k16_bf16(O[j], pb0, pb1, pb2, pb3, pack_v2(k2, d_col), pack_v2(k3, d_col));
        }
        __syncthreads();
    }

    // 3) Incorporate per-token sink logit directly in registers & write final BF16 output
    if (r0 < q_cnt) {
        const float sink0 = sinks[static_cast<size_t>(t0 + r0) * n_q + qh];
        const float ma0   = fmaxf(m0, sink0);
        const float sc0   = (m0 > -1e29f) ? expf(m0 - ma0) : 0.0f;
        const float inv0  = sc0 / (l0 * sc0 + expf(sink0 - ma0));
        __nv_bfloat16* dst = out + (static_cast<size_t>(t0 + r0) * n_q + qh) * D;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            dst[j * 8 + 2 * tid4 + 0] = __float2bfloat16(O[j][0] * inv0);
            dst[j * 8 + 2 * tid4 + 1] = __float2bfloat16(O[j][1] * inv0);
        }
    }
    if (r1 < q_cnt) {
        const float sink1 = sinks[static_cast<size_t>(t0 + r1) * n_q + qh];
        const float ma1   = fmaxf(m1, sink1);
        const float sc1   = (m1 > -1e29f) ? expf(m1 - ma1) : 0.0f;
        const float inv1  = sc1 / (l1 * sc1 + expf(sink1 - ma1));
        __nv_bfloat16* dst = out + (static_cast<size_t>(t0 + r1) * n_q + qh) * D;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            dst[j * 8 + 2 * tid4 + 0] = __float2bfloat16(O[j][2] * inv1);
            dst[j * 8 + 2 * tid4 + 1] = __float2bfloat16(O[j][3] * inv1);
        }
    }
}

// ============================================================================
// 14. 2D PARALLEL SHORT-CONV PREFILL (`T > 16`, 500+ CTAs -> 33x faster!)
//     Zero recurrence: output[t, c] only depends on x[t-3..t, c] and conv_state[c, 0..2]!
// ============================================================================
__global__ void inkling2_static_sconv_prefill_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [T, C]
    const float*         __restrict__ conv_state, // [C, 3] (pre-chunk state)
    const float*         __restrict__ w,          // [C, 4]
    __nv_bfloat16*       __restrict__ x_out,      // [T, C]
    int T, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= C || t >= T) return;

    auto fetch = [&](int idx) -> float {
        if (idx < 0) return conv_state[c * 3 + (idx + 3)];
        return __bfloat162float(x_in[static_cast<size_t>(idx) * C + c]);
    };
    const float x0 = fetch(t - 3);
    const float x1 = fetch(t - 2);
    const float x2 = fetch(t - 1);
    const float x3 = fetch(t);
    const float y  = w[c * 4 + 0] * x0 + w[c * 4 + 1] * x1 + w[c * 4 + 2] * x2 + w[c * 4 + 3] * x3;
    x_out[static_cast<size_t>(t) * C + c] = __float2bfloat16((y + x3) * 0.4472135955f);
}

__global__ void inkling2_dynamic_sconv_prefill_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [T, C]
    const float*         __restrict__ conv_state, // [C, 3]
    const float*         __restrict__ static_w,   // [4, C]
    const float*         __restrict__ dyn_w,      // [T, n_heads, 4]
    __nv_bfloat16*       __restrict__ x_out,      // [T, C]
    int T, int C, int head_dim
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= C || t >= T) return;

    const int h = c / head_dim;
    const int n_heads = C / head_dim;
    const float* dw = dyn_w + (static_cast<size_t>(t) * n_heads + h) * 4;
    auto fetch = [&](int idx) -> float {
        if (idx < 0) return conv_state[c * 3 + (idx + 3)];
        return __bfloat162float(x_in[static_cast<size_t>(idx) * C + c]);
    };
    const float cur = fetch(t);
    const float xm1 = fetch(t - 1);
    const float xm2 = fetch(t - 2);
    const float xm3 = fetch(t - 3);
    const float y = (static_w[0 * C + c] + dw[0]) * cur
                  + (static_w[1 * C + c] + dw[1]) * xm1
                  + (static_w[2 * C + c] + dw[2]) * xm2
                  + (static_cast<float>(static_w[3 * C + c]) + dw[3]) * xm3;
    x_out[static_cast<size_t>(t) * C + c] = __float2bfloat16((y + cur) * 0.3333333433f);
}

__global__ void inkling2_sconv_update_state_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [T, C] (original pre-conv input)
    float*               __restrict__ conv_state, // [C, 3]
    int T, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];
    auto fetch = [&](int idx) -> float {
        if (idx == -3) return s0;
        if (idx == -2) return s1;
        if (idx == -1) return s2;
        return __bfloat162float(x_in[static_cast<size_t>(idx) * C + c]);
    };
    conv_state[c * 3 + 0] = fetch(T - 3);
    conv_state[c * 3 + 1] = fetch(T - 2);
    conv_state[c * 3 + 2] = fetch(T - 1);
}

} // namespace optc::inkling2
