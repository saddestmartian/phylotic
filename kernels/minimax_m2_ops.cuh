#pragma once
// Phylotic Runner #7 — MiniMax-M2 (`MiniMaxM2ForCausalLM`, e.g. MiniMax-M2.7 228.7B-A10B)
// Blackwell `sm_120a` Self-Contained CUDA Kernels (`kernels/minimax_m2_ops.cuh`)
//
// Exact parity with Hugging Face `MiniMaxAI/MiniMax-M2.7` (`modeling_minimax_m2.py`):
//   - Standard pre-norm decoder block (`input_layernorm`, `post_attention_layernorm`, `eps = 1e-6`)
//   - Full-projection per-layer QK-Norm (`q_norm[n_q*D = 6144]`, `k_norm[n_kv*D = 1024]`) BEFORE head reshape
//   - 50% partial neox RoPE (`rotary_dim = 64` of `head_dim = 128`, pass-through `[64..127]`, `rope_theta = 5e6`)
//   - Full causal GQA (`48 Q / 8 KV / D = 128`, `scale = 1/sqrt(128)`) with `K8v8` FP8-E4M3 or `BF16` KV cache
//   - Sigmoid Top-K router (`E <= 512`, `top_k <= 16`) with `e_score_correction_bias`, normalized weights (`+1e-20`)
//   - Deterministic `k = 0..top_k-1` routed MoE reduction + residual add (`0-ULP` across all M5 tiers)
//   - Hardware invariants: 0 B stack frame, 0 B spills, 0 SASS `[R+UR]` traps.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "shared_gqa_d128_ops.cuh"

namespace optc::minimax_m2 {

// ============================================================================
// Warp / Block Primitives & Fast FP8 E4M3 Conversion
// ============================================================================
__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* s_w) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_sum(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? s_w[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) s_w[0] = x;
    }
    __syncthreads();
    return s_w[0];
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f(v);
    return *reinterpret_cast<const uint8_t*>(&f);
}

__device__ __forceinline__ float2 cvt_e4m3x2_f32(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out_h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_h2) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&out_h2));
#else
    __nv_fp8_e4m3 a, b;
    uint8_t lo = static_cast<uint8_t>(packed & 0xFFu);
    uint8_t hi = static_cast<uint8_t>(packed >> 8);
    *reinterpret_cast<uint8_t*>(&a) = lo;
    *reinterpret_cast<uint8_t*>(&b) = hi;
    return make_float2(static_cast<float>(a), static_cast<float>(b));
#endif
}

// ============================================================================
// 1. Embedding Lookup (`embed_tokens[tok_id]`, BF16, zero scaling)
// ============================================================================
__global__ void minimax_embed_kernel(
    const int32_t*       __restrict__ tok_ids, // [T]
    const __nv_bfloat16* __restrict__ embed_w, // [V, H]
    __nv_bfloat16*       __restrict__ out,     // [T, H]
    int H
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t tok = tok_ids[t];
    const __nv_bfloat16* src = embed_w + static_cast<size_t>(tok) * H;
    __nv_bfloat16* dst       = out + static_cast<size_t>(t) * H;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const uint2* s4 = reinterpret_cast<const uint2*>(src);
        uint2*       d4 = reinterpret_cast<uint2*>(dst);
        for (int i = tid; i < H4; i += blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

// ============================================================================
// 2. Arbitrary-Width Standard RMSNorm (race-free in-place when `x == out`!)
//    Serves:
//      - `input_layernorm` / `post_attention_layernorm` / `final_norm` (`W = H = 3072`)
//      - Full-projection `q_norm` (`W = n_q * D = 6144`) in-place on `Q`
//      - Full-projection `k_norm` (`W = n_kv * D = 1024`) in-place on `K`
// ============================================================================
__global__ void minimax_rmsnorm_kernel(
    const __nv_bfloat16* x,                   // [T, W] (may alias out for in-place Q/K norm)
    const float*         __restrict__ norm_w, // [W]
    __nv_bfloat16*       out,                 // [T, W]
    int W, float eps
) {
    __shared__ float s_w[8];
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * W;
    __nv_bfloat16* dst      = out + static_cast<size_t>(t) * W;

    float ss = 0.0f;
    if ((W & 3) == 0) {
        const int W4 = W >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(xr);
        for (int i = tid; i < W4; i += blockDim.x) {
            const uint2 xv = x4[i];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
        const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(W) + eps);
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        uint2* d4        = reinterpret_cast<uint2*>(dst);
        for (int i = tid; i < W4; i += blockDim.x) {
            const uint2  xv = x4[i];
            const float4 wv = w4[i];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            __nv_bfloat162 o0 = __floats2bfloat162_rn(f0.x * inv * wv.x, f0.y * inv * wv.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(f1.x * inv * wv.z, f1.y * inv * wv.w);
            d4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&o0),
                               *reinterpret_cast<const uint32_t*>(&o1));
        }
    } else {
        for (int i = tid; i < W; i += blockDim.x) {
            float v = __bfloat162float(xr[i]);
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(W) + eps);
        for (int i = tid; i < W; i += blockDim.x) {
            dst[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * norm_w[i]);
        }
    }
}

// ============================================================================
// 3. Partial Neox RoPE (`rotary_dim` of `D = 128`, pass-through `[rotary_dim..127]`)
//    + Direct Linear KV Cache Store (`K8v8` FP8-E4M3 or `BF16`)
//    Invoked AFTER full-projection `minimax_rmsnorm_kernel` on `Q` and `K`!
//    Grid: (T, n_q + n_kv), Block: 64 (each thread owns exact bijective pair (i0, i1))
// ============================================================================
template <bool USE_FP8_KV>
__global__ void minimax_partial_rope_kv_store_kernel(
    __nv_bfloat16*       __restrict__ Q_io,    // [T, n_q, 128] (rotated in-place)
    const __nv_bfloat16* __restrict__ K_in,    // [T, n_kv, 128] (already full-proj k_normed)
    const __nv_bfloat16* __restrict__ V_in,    // [T, n_kv, 128]
    void*                __restrict__ K_cache, // [cap, n_kv, 128] (uint8 or bf16)
    float*               __restrict__ K_sc,    // [cap, n_kv] (FP8 only)
    void*                __restrict__ V_cache, // [cap, n_kv, 128] (uint8 or bf16)
    float*               __restrict__ V_sc,    // [cap, n_kv] (FP8 only)
    const int32_t*       __restrict__ d_pos,   // optional device pos ptr (nullptr => pos_offset)
    int pos_offset, int n_q, int n_kv,
    int rotary_dim, float rope_theta
) {
    constexpr int D = 128;
    __shared__ float s_kv[2];

    const int t        = blockIdx.x;
    const int h        = blockIdx.y; // 0..n_q-1 => Q, n_q..n_q+n_kv-1 => K/V
    const int tid      = threadIdx.x; // 0..63
    const int wid      = tid >> 5;
    const int pos      = (d_pos != nullptr ? d_pos[0] : pos_offset) + t;
    const int half_rot = rotary_dim >> 1;

    // Exact bijective partition of [0, 128) across 64 threads for ANY even rotary_dim in [0, 128]:
    //   tid < half_rot:  rotary pair (tid, tid + half_rot) covering [0, rotary_dim)
    //   tid >= half_rot: pass-through pair (rotary_dim + k, 64 + half_rot + k) covering [rotary_dim, 128)
    const bool do_rot = (tid < half_rot);
    const int  k_pass = tid - half_rot;
    const int  i0     = do_rot ? tid : (rotary_dim + k_pass);
    const int  i1     = do_rot ? (tid + half_rot) : (64 + half_rot + k_pass);

    const bool is_q = (h < n_q);
    const int  kh   = h - n_q;
    const __nv_bfloat16* src = is_q
        ? (Q_io + (static_cast<size_t>(t) * n_q + h) * D)
        : (K_in + (static_cast<size_t>(t) * n_kv + kh) * D);

    const float x0 = __bfloat162float(src[i0]);
    const float x1 = __bfloat162float(src[i1]);
    float o0 = x0;
    float o1 = x1;
    if (do_rot) {
        const float inv_freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(rotary_dim));
        const float angle    = static_cast<float>(pos) * inv_freq;
        float s, c;
        sincosf(angle, &s, &c); // Full-precision range reduction (accurate at 128K-200K context)
        // Match PyTorch MiniMaxM2RotaryEmbedding: cos/sin cast to bf16 before rotate_half
        const float cb = __bfloat162float(__float2bfloat16(c));
        const float sb = __bfloat162float(__float2bfloat16(s));
        o0 = x0 * cb - x1 * sb;
        o1 = x1 * cb + x0 * sb;
    }

    if (is_q) {
        __nv_bfloat16* qd = Q_io + (static_cast<size_t>(t) * n_q + h) * D;
        qd[i0] = __float2bfloat16(o0);
        qd[i1] = __float2bfloat16(o1);
    } else {
        const size_t base = (static_cast<size_t>(pos) * n_kv + kh) * D;
        const __nv_bfloat16* vr = V_in + (static_cast<size_t>(t) * n_kv + kh) * D;
        if constexpr (USE_FP8_KV) {
            const float k0 = __bfloat162float(__float2bfloat16(o0));
            const float k1 = __bfloat162float(__float2bfloat16(o1));
            const float v0 = __bfloat162float(vr[i0]);
            const float v1 = __bfloat162float(vr[i1]);

            const float km = warp_max(fmaxf(fabsf(k0), fabsf(k1)));
            if ((tid & 31) == 0) s_kv[wid] = km;
            __syncthreads();
            const float ksc = fmaxf(fmaxf(s_kv[0], s_kv[1]) / 448.0f, 1e-8f);

            __syncthreads();
            const float vm = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            if ((tid & 31) == 0) s_kv[wid] = vm;
            __syncthreads();
            const float vsc = fmaxf(fmaxf(s_kv[0], s_kv[1]) / 448.0f, 1e-8f);

            if (tid == 0) {
                K_sc[static_cast<size_t>(pos) * n_kv + kh] = ksc;
                V_sc[static_cast<size_t>(pos) * n_kv + kh] = vsc;
            }
            uint8_t* kd = reinterpret_cast<uint8_t*>(K_cache) + base;
            uint8_t* vd = reinterpret_cast<uint8_t*>(V_cache) + base;
            const float ik = 1.0f / ksc;
            const float iv = 1.0f / vsc;
            kd[i0] = f32_to_fp8_e4m3(k0 * ik);
            kd[i1] = f32_to_fp8_e4m3(k1 * ik);
            vd[i0] = f32_to_fp8_e4m3(v0 * iv);
            vd[i1] = f32_to_fp8_e4m3(v1 * iv);
        } else {
            __nv_bfloat16* kd = reinterpret_cast<__nv_bfloat16*>(K_cache) + base;
            __nv_bfloat16* vd = reinterpret_cast<__nv_bfloat16*>(V_cache) + base;
            kd[i0] = __float2bfloat16(o0);
            kd[i1] = __float2bfloat16(o1);
            vd[i0] = vr[i0];
            vd[i1] = vr[i1];
        }
    }
}

// ============================================================================
// 4. Full Causal GQA Attention (`D = 128`, `scale = 1/sqrt(128)`, K8V8 FP8 & BF16)
//    4a. FlashDecoding Split-KV T=1 (device-pointer pos, CUDA-Graph safe, 200K!)
// ============================================================================
template <bool USE_FP8_KV, int N_SPLITS>
__global__ void minimax_attn_split_t1_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [n_q, 128]
    const void*          __restrict__ K_cache, // [cap, n_kv, 128]
    const float*         __restrict__ K_sc,    // [cap, n_kv]
    const void*          __restrict__ V_cache, // [cap, n_kv, 128]
    const float*         __restrict__ V_sc,    // [cap, n_kv]
    float*               __restrict__ part_m,  // [n_q, N_SPLITS]
    float*               __restrict__ part_l,  // [n_q, N_SPLITS]
    float*               __restrict__ part_o,  // [n_q, N_SPLITS, 128]
    const int32_t*       __restrict__ d_pos,   // [1]
    int n_q, int n_kv
) {
    constexpr int D = 128;
    constexpr float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float kNegInf    = -3.402823466e+38f;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * D];

    const int sp   = blockIdx.x;
    const int qh   = blockIdx.y;
    const int gqa  = n_q / n_kv;
    const int kvh  = qh / gqa;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int kv_end   = d_pos[0] + 1;
    const int chunk    = (kv_end + N_SPLITS - 1) / N_SPLITS;
    const int my_start = sp * chunk;
    const int my_end   = min(kv_end, my_start + chunk);

    if (my_start >= my_end) {
        if (tid == 0) {
            part_m[qh * N_SPLITS + sp] = kNegInf;
            part_l[qh * N_SPLITS + sp] = 0.0f;
        }
        return;
    }

    const __nv_bfloat16* qrow = Q + static_cast<size_t>(qh) * D;
    const uint2 qv = *reinterpret_cast<const uint2*>(qrow + lane * 4);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
    const float q0 = q01.x, q1 = q01.y, q2 = q23.x, q3 = q23.y;

    float m_i = kNegInf, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const __nv_bfloat16* K_bf = reinterpret_cast<const __nv_bfloat16*>(K_cache);
    const __nv_bfloat16* V_bf = reinterpret_cast<const __nv_bfloat16*>(V_cache);
    const uint8_t*       K_u8 = reinterpret_cast<const uint8_t*>(K_cache);
    const uint8_t*       V_u8 = reinterpret_cast<const uint8_t*>(V_cache);

    for (int kv_pos = my_start + wid; kv_pos < my_end; kv_pos += 4) {
        const size_t base = (static_cast<size_t>(kv_pos) * n_kv + kvh) * D + lane * 4;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if constexpr (USE_FP8_KV) {
            const float ks = K_sc[static_cast<size_t>(kv_pos) * n_kv + kvh];
            const float vs = V_sc[static_cast<size_t>(kv_pos) * n_kv + kvh];
            const uint32_t kp = *reinterpret_cast<const uint32_t*>(K_u8 + base);
            const uint32_t vp = *reinterpret_cast<const uint32_t*>(V_u8 + base);
            float2 kf0 = cvt_e4m3x2_f32(static_cast<uint16_t>(kp & 0xFFFFu));
            float2 kf1 = cvt_e4m3x2_f32(static_cast<uint16_t>(kp >> 16));
            float2 vf0 = cvt_e4m3x2_f32(static_cast<uint16_t>(vp & 0xFFFFu));
            float2 vf1 = cvt_e4m3x2_f32(static_cast<uint16_t>(vp >> 16));
            k0 = kf0.x * ks; k1 = kf0.y * ks; k2 = kf1.x * ks; k3 = kf1.y * ks;
            v0 = vf0.x * vs; v1 = vf0.y * vs; v2 = vf1.x * vs; v3 = vf1.y * vs;
        } else {
            const uint2 kv2 = *reinterpret_cast<const uint2*>(K_bf + base);
            const uint2 vv2 = *reinterpret_cast<const uint2*>(V_bf + base);
            float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.x));
            float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.y));
            float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.x));
            float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.y));
            k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
            v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
        }

        const float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * attn_scale;
        const float m_new = fmaxf(m_i, dot);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p     = expf(dot - m_new);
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
    s_o[wid * D + lane * 4 + 0] = o0;
    s_o[wid * D + lane * 4 + 1] = o1;
    s_o[wid * D + lane * 4 + 2] = o2;
    s_o[wid * D + lane * 4 + 3] = o3;
    __syncthreads();

    if (wid == 0) {
        float m_sp = kNegInf;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) m_sp = fmaxf(m_sp, s_m[w]);
        }
        float l_sp = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - m_sp);
                l_sp += s_l[w] * sc;
                a0 += s_o[w * D + lane * 4 + 0] * sc;
                a1 += s_o[w * D + lane * 4 + 1] * sc;
                a2 += s_o[w * D + lane * 4 + 2] * sc;
                a3 += s_o[w * D + lane * 4 + 3] * sc;
            }
        }
        if (lane == 0) {
            part_m[qh * N_SPLITS + sp] = m_sp;
            part_l[qh * N_SPLITS + sp] = l_sp;
        }
        float* po = part_o + (static_cast<size_t>(qh) * N_SPLITS + sp) * D + lane * 4;
        *reinterpret_cast<float4*>(po) = make_float4(a0, a1, a2, a3);
    }
}

template <int N_SPLITS>
__global__ void minimax_attn_split_reduce_t1_kernel(
    const float*   __restrict__ part_m, // [n_q, N_SPLITS]
    const float*   __restrict__ part_l, // [n_q, N_SPLITS]
    const float*   __restrict__ part_o, // [n_q, N_SPLITS, 128]
    __nv_bfloat16* __restrict__ out     // [n_q, 128]
) {
    constexpr int D = 128;
    constexpr float kNegInf = -3.402823466e+38f;
    const int qh = blockIdx.x;
    const int d  = threadIdx.x;

    float m_all = kNegInf;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        if (part_l[qh * N_SPLITS + s] > 0.0f) {
            m_all = fmaxf(m_all, part_m[qh * N_SPLITS + s]);
        }
    }
    float l_all = 0.0f;
    float acc   = 0.0f;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        const float ls = part_l[qh * N_SPLITS + s];
        if (ls > 0.0f) {
            const float sc = expf(part_m[qh * N_SPLITS + s] - m_all);
            l_all += ls * sc;
            acc   += part_o[(static_cast<size_t>(qh) * N_SPLITS + s) * D + d] * sc;
        }
    }
    out[static_cast<size_t>(qh) * D + d] = __float2bfloat16((l_all > 0.0f) ? (acc / l_all) : 0.0f);
}

// 4b. General Causal Prefill GQA Attention: Grid = (T, n_q), Block = 128
template <bool USE_FP8_KV>
__global__ void minimax_attn_forward_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, n_q, 128]
    const void*          __restrict__ K_cache, // [cap, n_kv, 128]
    const float*         __restrict__ K_sc,    // [cap, n_kv]
    const void*          __restrict__ V_cache, // [cap, n_kv, 128]
    const float*         __restrict__ V_sc,    // [cap, n_kv]
    __nv_bfloat16*       __restrict__ out,     // [T, n_q, 128]
    int pos_offset, int n_q, int n_kv
) {
    constexpr int D = 128;
    constexpr float attn_scale = 0.08838834764831845f;
    constexpr float kNegInf    = -3.402823466e+38f;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * D];

    const int t    = blockIdx.x;
    const int qh   = blockIdx.y;
    const int gqa  = n_q / n_kv;
    const int kvh  = qh / gqa;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int kv_end = pos_offset + t + 1;

    const __nv_bfloat16* qrow = Q + (static_cast<size_t>(t) * n_q + qh) * D;
    const uint2 qv = *reinterpret_cast<const uint2*>(qrow + lane * 4);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
    const float q0 = q01.x, q1 = q01.y, q2 = q23.x, q3 = q23.y;

    float m_i = kNegInf, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const __nv_bfloat16* K_bf = reinterpret_cast<const __nv_bfloat16*>(K_cache);
    const __nv_bfloat16* V_bf = reinterpret_cast<const __nv_bfloat16*>(V_cache);
    const uint8_t*       K_u8 = reinterpret_cast<const uint8_t*>(K_cache);
    const uint8_t*       V_u8 = reinterpret_cast<const uint8_t*>(V_cache);

    for (int kv_pos = wid; kv_pos < kv_end; kv_pos += 4) {
        const size_t base = (static_cast<size_t>(kv_pos) * n_kv + kvh) * D + lane * 4;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if constexpr (USE_FP8_KV) {
            const float ks = K_sc[static_cast<size_t>(kv_pos) * n_kv + kvh];
            const float vs = V_sc[static_cast<size_t>(kv_pos) * n_kv + kvh];
            const uint32_t kp = *reinterpret_cast<const uint32_t*>(K_u8 + base);
            const uint32_t vp = *reinterpret_cast<const uint32_t*>(V_u8 + base);
            float2 kf0 = cvt_e4m3x2_f32(static_cast<uint16_t>(kp & 0xFFFFu));
            float2 kf1 = cvt_e4m3x2_f32(static_cast<uint16_t>(kp >> 16));
            float2 vf0 = cvt_e4m3x2_f32(static_cast<uint16_t>(vp & 0xFFFFu));
            float2 vf1 = cvt_e4m3x2_f32(static_cast<uint16_t>(vp >> 16));
            k0 = kf0.x * ks; k1 = kf0.y * ks; k2 = kf1.x * ks; k3 = kf1.y * ks;
            v0 = vf0.x * vs; v1 = vf0.y * vs; v2 = vf1.x * vs; v3 = vf1.y * vs;
        } else {
            const uint2 kv2 = *reinterpret_cast<const uint2*>(K_bf + base);
            const uint2 vv2 = *reinterpret_cast<const uint2*>(V_bf + base);
            float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.x));
            float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv2.y));
            float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.x));
            float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv2.y));
            k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
            v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
        }

        const float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * attn_scale;
        const float m_new = fmaxf(m_i, dot);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p     = expf(dot - m_new);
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
    s_o[wid * D + lane * 4 + 0] = o0;
    s_o[wid * D + lane * 4 + 1] = o1;
    s_o[wid * D + lane * 4 + 2] = o2;
    s_o[wid * D + lane * 4 + 3] = o3;
    __syncthreads();

    if (wid == 0) {
        float m_all = kNegInf;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - m_all);
                l_all += s_l[w] * sc;
                a0 += s_o[w * D + lane * 4 + 0] * sc;
                a1 += s_o[w * D + lane * 4 + 1] * sc;
                a2 += s_o[w * D + lane * 4 + 2] * sc;
                a3 += s_o[w * D + lane * 4 + 3] * sc;
            }
        }
        const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        __nv_bfloat16* orow = out + (static_cast<size_t>(t) * n_q + qh) * D + lane * 4;
        __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv, a1 * inv);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv, a3 * inv);
        *reinterpret_cast<uint2*>(orow) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1));
    }
}

// 4c. Wave M2-1 Switchable Dispatchers (GQA-Grouped FlashDecoding + 256T ldmatrix TC Prefill)
//     OPTC_GQA_GROUPED_DECODE=0 -> bit-exact rollback to legacy minimax_attn_split_t1_kernel<8>
//     OPTC_GQA_TC_PREFILL=0     -> bit-exact rollback to legacy minimax_attn_forward_kernel
template <bool USE_FP8_KV>
inline void launch_minimax_attn_decode_t1(
    const __nv_bfloat16* Q,
    const void* K_cache, const float* K_sc,
    const void* V_cache, const float* V_sc,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* out,
    const int32_t* d_pos, int pos_offset, int n_q, int n_kv, int cap,
    cudaStream_t stream = nullptr
) {
    if (optc::shared_gqa_d128::optc_gqa_grouped_decode_enabled()) {
        optc::shared_gqa_d128::launch_gqa_d128_decode_t1<USE_FP8_KV>(
            Q, K_cache, K_sc, V_cache, V_sc, part_m, part_l, part_o, out,
            d_pos, pos_offset, n_q, n_kv, cap, /*window_size=*/0, /*is_ring=*/false, stream);
    } else {
        constexpr int kLegacySplits = 8;
        minimax_attn_split_t1_kernel<USE_FP8_KV, kLegacySplits><<<dim3(kLegacySplits, n_q), 128, 0, stream>>>(
            Q, K_cache, K_sc, V_cache, V_sc, part_m, part_l, part_o, d_pos, n_q, n_kv);
        minimax_attn_split_reduce_t1_kernel<kLegacySplits><<<n_q, 128, 0, stream>>>(
            part_m, part_l, part_o, out);
    }
}

template <bool USE_FP8_KV>
inline void launch_minimax_attn_prefill(
    const __nv_bfloat16* Q,
    const void* K_cache, const float* K_sc,
    const void* V_cache, const float* V_sc,
    __nv_bfloat16* out,
    int T, int pos_offset, int n_q, int n_kv, int cap,
    cudaStream_t stream = nullptr
) {
    if (optc::shared_gqa_d128::optc_gqa_tc_prefill_enabled()) {
        optc::shared_gqa_d128::launch_gqa_d128_prefill_tc<USE_FP8_KV>(
            Q, K_cache, K_sc, V_cache, V_sc, out,
            T, pos_offset, n_q, n_kv, cap, /*window_size=*/0, /*is_ring=*/false, stream);
    } else {
        minimax_attn_forward_kernel<USE_FP8_KV><<<dim3(T, n_q), 128, 0, stream>>>(
            Q, K_cache, K_sc, V_cache, V_sc, out, pos_offset, n_q, n_kv);
    }
}

// Fast Multi-Token Verify Attention (`T in [2..16]`):
// Uses GQA-Grouped Split-KV Verify (`N_SPLITS=32`, up to 16 warps/CTA sharing 32-tok L1 KV tiles)
// when `S >= verify_split_min_ctx` (default 512) so `T=2..16` saturates all 170 SMs instead of
// starving on 8 CTAs in the `BQ=128` TC prefill kernel!
template <bool USE_FP8_KV>
inline void launch_minimax_attn_verify(
    const __nv_bfloat16* Q,
    const void* K_cache, const float* K_sc,
    const void* V_cache, const float* V_sc,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* out,
    int T, int pos_offset, int n_q, int n_kv, int cap,
    cudaStream_t stream = nullptr
) {
    if (T >= 2 && T <= optc::shared_gqa_d128::kGqaVerifyMaxTokens &&
        pos_offset >= optc::shared_gqa_d128::optc_gqa_verify_split_min_ctx() &&
        optc::shared_gqa_d128::optc_gqa_verify_split_enabled()) {
        optc::shared_gqa_d128::launch_gqa_d128_verify_split<USE_FP8_KV>(
            Q, K_cache, K_sc, V_cache, V_sc, part_m, part_l, part_o, out,
            T, pos_offset, n_q, n_kv, cap, /*window_size=*/0, /*is_ring=*/false, stream);
    } else {
        launch_minimax_attn_prefill<USE_FP8_KV>(
            Q, K_cache, K_sc, V_cache, V_sc, out, T, pos_offset, n_q, n_kv, cap, stream);
    }
}

// ============================================================================
// 5. BF16 Residual Add (`res[i] = bf16(res[i] + x[i])`)
// ============================================================================
__global__ void minimax_res_add_bf16_kernel(
    __nv_bfloat16*       __restrict__ res,
    const __nv_bfloat16* __restrict__ x,
    int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((N & 3) == 0) {
        const int N4 = N >> 2;
        if (idx >= N4) return;
        const uint2 rv = reinterpret_cast<const uint2*>(res)[idx];
        const uint2 xv = reinterpret_cast<const uint2*>(x)[idx];
        float2 fr0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
        float2 fr1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
        float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        __nv_bfloat162 o0 = __floats2bfloat162_rn(fr0.x + fx0.x, fr0.y + fx0.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(fr1.x + fx1.x, fr1.y + fx1.y);
        reinterpret_cast<uint2*>(res)[idx] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&o0),
            *reinterpret_cast<const uint32_t*>(&o1));
    } else if (idx < N) {
        res[idx] = __float2bfloat16(__bfloat162float(res[idx]) + __bfloat162float(x[idx]));
    }
}

// ============================================================================
// 6. Sigmoid Top-K Router with `e_score_correction_bias` (`E <= 512`, `top_k <= 16`)
//    Matches `MiniMaxM2SparseMoeBlock`:
//      routing_weights   = sigmoid(router_logits.float())
//      scores_for_choice = routing_weights + e_score_correction_bias
//      top_k_idx         = topk(scores_for_choice, top_k)
//      top_k_w           = routing_weights[top_k_idx] / (sum + 1e-20)
// ============================================================================
__global__ void minimax_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ in,
    float*               __restrict__ out,
    int N
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = __bfloat162float(in[i]);
}

__global__ void minimax_router_dot_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, H]
    const float*         __restrict__ router_w, // [E, H] FP32
    float*               __restrict__ logits,   // [T, E] FP32
    int T, int H, int E
) {
    __shared__ float s_w[4];
    const int e   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    if (e >= E || t >= T) return;

    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * H;
    const float* wr         = router_w + static_cast<size_t>(e) * H;
    float acc = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const uint2*  x4 = reinterpret_cast<const uint2*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        for (int i = tid; i < H4; i += blockDim.x) {
            const uint2  xv = x4[i];
            const float4 wv = w4[i];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            acc += f0.x * wv.x + f0.y * wv.y + f1.x * wv.z + f1.y * wv.w;
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            acc += __bfloat162float(xr[i]) * wr[i];
        }
    }
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    acc = warp_sum(acc);
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? s_w[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) logits[static_cast<size_t>(t) * E + e] = v;
    }
}

__global__ void minimax_router_topk_kernel(
    const float* __restrict__ logits,      // [T, E]
    const float* __restrict__ expert_bias, // [E] (optional; nullptr => 0)
    int32_t*     __restrict__ top_idx,     // [T, top_k]
    float*       __restrict__ top_w,       // [T, top_k]
    int E, int top_k
) {
    __shared__ float   s_sc[512];
    __shared__ float   s_ch[512];
    __shared__ uint8_t s_used[512];

    const int t    = blockIdx.x;
    const int lane = threadIdx.x; // 1 warp (32 threads)
    const float* lr = logits + static_cast<size_t>(t) * E;

    for (int e = lane; e < E; e += 32) {
        const float sc = 1.0f / (1.0f + expf(-lr[e]));
        s_sc[e]   = sc;
        s_ch[e]   = sc + (expert_bias ? expert_bias[e] : 0.0f);
        s_used[e] = 0u;
    }
    __syncwarp();

    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -3.402823466e+38f;
        int   best_e = -1;
        for (int e = lane; e < E; e += 32) {
            if (!s_used[e]) {
                const float v = s_ch[e];
                if (best_e < 0 || v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (oe >= 0 && (best_e < 0 || ov > best_v || (ov == best_v && oe < best_e))) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            if (best_e < 0) best_e = k % E;
            const float sc = s_sc[best_e];
            s_used[best_e] = 1u;
            top_idx[static_cast<size_t>(t) * top_k + k] = best_e;
            top_w[static_cast<size_t>(t) * top_k + k]   = sc;
            wsum += sc;
        }
        __syncwarp();
    }

    if (lane == 0) {
        const float inv = 1.0f / (wsum + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            top_w[static_cast<size_t>(t) * top_k + k] *= inv;
        }
    }
}

// ============================================================================
// 7. Deterministic Routed MoE Reduction + Residual Add (`k = 0..top_k-1`, 0-ULP!)
//    res[t, i] = bf16(res[t, i] + bf16(sum_{k=0}^{top_k-1} top_w[t, k] * routed_slots[t, k, i]))
// ============================================================================
__global__ void minimax_moe_reduce_add_res_bf16_kernel(
    const __nv_bfloat16* __restrict__ routed_slots, // [T, top_k, H]
    const float*         __restrict__ top_w,        // [T, top_k]
    __nv_bfloat16*       __restrict__ res,          // [T, H] updated in-place
    int H, int top_k
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* tw  = top_w + static_cast<size_t>(t) * top_k;
    __nv_bfloat16* r = res + static_cast<size_t>(t) * H;

    for (int i = tid; i < H; i += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const size_t s_idx = (static_cast<size_t>(t) * top_k + k) * H + i;
            acc = fmaf(tw[k], __bfloat162float(routed_slots[s_idx]), acc);
        }
        const float routed_bf = __bfloat162float(__float2bfloat16(acc));
        r[i] = __float2bfloat16(__bfloat162float(r[i]) + routed_bf);
    }
}

__global__ void minimax_moe_reduce_add_res_f32_kernel(
    const float*   __restrict__ routed_slots, // [T, top_k, H] FP32 (e.g. MXFP4 tiered output)
    const float*   __restrict__ top_w,        // [T, top_k] (optional; nullptr => unit weight 1.0f)
    __nv_bfloat16* __restrict__ res,          // [T, H] updated in-place
    int H, int top_k
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* tw  = top_w ? (top_w + static_cast<size_t>(t) * top_k) : nullptr;
    __nv_bfloat16* r = res + static_cast<size_t>(t) * H;

    for (int i = tid; i < H; i += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const size_t s_idx = (static_cast<size_t>(t) * top_k + k) * H + i;
            const float w = tw ? tw[k] : 1.0f;
            acc = fmaf(w, routed_slots[s_idx], acc);
        }
        const float routed_bf = __bfloat162float(__float2bfloat16(acc));
        r[i] = __float2bfloat16(__bfloat162float(r[i]) + routed_bf);
    }
}

// ============================================================================
// 8. LDG.128 FP8-E4M3 LM Head (for FP8-backbone packs)
// ============================================================================
__global__ void minimax_lm_head_fp8_kernel(
    const __nv_bfloat16* __restrict__ h_last, // [H]
    const uint8_t*       __restrict__ W_fp8,  // [V, H]
    const float*         __restrict__ W_sc,   // [V]
    float*               __restrict__ logits, // [V] FP32
    int V, int H
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v    = blockIdx.x * 4 + wid;
    if (v >= V) return;

    float acc = 0.0f;
    if ((H & 15) == 0) {
        const uint4* w16 = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(v) * H);
        const uint4* h8  = reinterpret_cast<const uint4*>(h_last);
        const int H16    = H >> 4;
        for (int i = lane; i < H16; i += 32) {
            const uint4 wv = w16[i];
            const uint4 ha = __ldg(h8 + (i << 1));
            const uint4 hb = __ldg(h8 + (i << 1) + 1);
            auto dot4 = [](uint32_t wp, uint32_t hx, uint32_t hy) -> float {
                float2 f01 = cvt_e4m3x2_f32(static_cast<uint16_t>(wp & 0xFFFFu));
                float2 f23 = cvt_e4m3x2_f32(static_cast<uint16_t>(wp >> 16));
                float2 h01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hx));
                float2 h23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hy));
                return f01.x * h01.x + f01.y * h01.y + f23.x * h23.x + f23.y * h23.y;
            };
            acc += dot4(wv.x, ha.x, ha.y) + dot4(wv.y, ha.z, ha.w)
                 + dot4(wv.z, hb.x, hb.y) + dot4(wv.w, hb.z, hb.w);
        }
    } else {
        const uint32_t* w4 = reinterpret_cast<const uint32_t*>(W_fp8 + static_cast<size_t>(v) * H);
        const int H4 = H >> 2;
        for (int i = lane; i < H4; i += 32) {
            const uint32_t packed = w4[i];
            float2 f01 = cvt_e4m3x2_f32(static_cast<uint16_t>(packed & 0xFFFFu));
            float2 f23 = cvt_e4m3x2_f32(static_cast<uint16_t>(packed >> 16));
            const int base = i << 2;
            acc += f01.x * __bfloat162float(h_last[base + 0])
                 + f01.y * __bfloat162float(h_last[base + 1])
                 + f23.x * __bfloat162float(h_last[base + 2])
                 + f23.y * __bfloat162float(h_last[base + 3]);
        }
    }
    const float val = warp_sum(acc) * W_sc[v];
    if (lane == 0) {
        logits[v] = val;
    }
}

// Batched LDG.128 FP8-E4M3 LM Head (`[T, H] -> [T, V]` FP32, Grid: dim3((V+3)/4, T), Block: 128, 0 B SMEM/spills)
__global__ void minimax_lm_head_fp8_batch_kernel(
    const __nv_bfloat16* __restrict__ h_in,   // [T, H]
    const uint8_t*       __restrict__ W_fp8,  // [V, H]
    const float*         __restrict__ W_sc,   // [V]
    float*               __restrict__ logits, // [T, V] FP32
    int V, int H
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v    = blockIdx.x * 4 + wid;
    const int t    = blockIdx.y;
    if (v >= V) return;

    const __nv_bfloat16* hr = h_in + static_cast<size_t>(t) * H;
    float acc = 0.0f;
    if ((H & 15) == 0) {
        const uint4* w16 = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(v) * H);
        const uint4* h8  = reinterpret_cast<const uint4*>(hr);
        const int H16    = H >> 4;
        for (int i = lane; i < H16; i += 32) {
            const uint4 wv = w16[i];
            const uint4 ha = __ldg(h8 + (i << 1));
            const uint4 hb = __ldg(h8 + (i << 1) + 1);
            auto dot4 = [](uint32_t wp, uint32_t hx, uint32_t hy) -> float {
                float2 f01 = cvt_e4m3x2_f32(static_cast<uint16_t>(wp & 0xFFFFu));
                float2 f23 = cvt_e4m3x2_f32(static_cast<uint16_t>(wp >> 16));
                float2 h01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hx));
                float2 h23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hy));
                return f01.x * h01.x + f01.y * h01.y + f23.x * h23.x + f23.y * h23.y;
            };
            acc += dot4(wv.x, ha.x, ha.y) + dot4(wv.y, ha.z, ha.w)
                 + dot4(wv.z, hb.x, hb.y) + dot4(wv.w, hb.z, hb.w);
        }
    } else {
        const uint32_t* w4 = reinterpret_cast<const uint32_t*>(W_fp8 + static_cast<size_t>(v) * H);
        const int H4 = H >> 2;
        for (int i = lane; i < H4; i += 32) {
            const uint32_t packed = w4[i];
            float2 f01 = cvt_e4m3x2_f32(static_cast<uint16_t>(packed & 0xFFFFu));
            float2 f23 = cvt_e4m3x2_f32(static_cast<uint16_t>(packed >> 16));
            const int base = i << 2;
            acc += f01.x * __bfloat162float(hr[base + 0])
                 + f01.y * __bfloat162float(hr[base + 1])
                 + f23.x * __bfloat162float(hr[base + 2])
                 + f23.y * __bfloat162float(hr[base + 3]);
        }
    }
    const float val = warp_sum(acc) * W_sc[v];
    if (lane == 0) {
        logits[static_cast<size_t>(t) * V + v] = val;
    }
}

} // namespace optc::minimax_m2
