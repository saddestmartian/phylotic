#pragma once
// Phylotic Runner #6 — Arcee AFMoE (`AfmoeForCausalLM`, e.g. Neo-Lite 206B-A4B / Trinity-Large)
// Blackwell `sm_120a` CUDA Kernels (`kernels/afmoe_ops.cuh`)
//
// Exact parity with `transformers/models/afmoe/modeling_afmoe.py`:
//   - muP embedding scaling (`embed * sqrt(H)` when `mup_enabled == true`)
//   - Dual-normalization decoder block (`input_layernorm`, `post_attention_layernorm`,
//     `pre_mlp_layernorm`, `post_mlp_layernorm`)
//   - Hybrid Attention: `sliding_attention` (Q/K RMSNorm + neox RoPE + SWA ring KV)
//     and `full_attention` (Q/K RMSNorm + pure NoPE + linear KV), sigmoid `gate_proj`
//   - Sigmoid Top-K router (`E <= 512`, `top_k <= 16`) with `expert_bias`, `route_norm`, `route_scale`
//   - Deterministic `k = 0..top_k-1` routed + shared MoE reduction (`0-ULP` across all M5 tiers)
//   - Hardware invariants: 0 B stack frame, 0 B spills, 0 SASS `[R+UR]` traps.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "shared_gqa_d128_ops.cuh"

namespace optc::afmoe {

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
    float out = 0.0f;
    if (wid == 0) {
        float x = (lane < 8) ? s_w[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) s_w[0] = x;
    }
    __syncthreads();
    out = s_w[0];
    return out;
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
// 1. Embedding Lookup + Optional muP Input Scaling (`embed * sqrt(H)`)
// ============================================================================
__global__ void afmoe_embed_mup_kernel(
    const int32_t*       __restrict__ tok_ids,     // [T]
    const __nv_bfloat16* __restrict__ embed_w,     // [V, H]
    __nv_bfloat16*       __restrict__ out,         // [T, H]
    int H, float embed_scale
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
            const uint2 sv = s4[i];
            if (embed_scale == 1.0f) {
                d4[i] = sv;
            } else {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
                __nv_bfloat162 o0 = __floats2bfloat162_rn(f0.x * embed_scale, f0.y * embed_scale);
                __nv_bfloat162 o1 = __floats2bfloat162_rn(f1.x * embed_scale, f1.y * embed_scale);
                d4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&o0),
                                   *reinterpret_cast<const uint32_t*>(&o1));
            }
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            dst[i] = __float2bfloat16(__bfloat162float(src[i]) * embed_scale);
        }
    }
}

// ============================================================================
// 2. Standard AFMoE RMSNorm (`(w * (x * rsqrt(mean(x^2) + eps))).to(bf16)`)
//    & Fused Post-Norm + Residual Add (`res += rmsnorm(x, w, eps)`)
// ============================================================================
__global__ void afmoe_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,      // [T, H]
    const float*         __restrict__ norm_w, // [H]
    __nv_bfloat16*       __restrict__ out,    // [T, H]
    int H, float eps
) {
    __shared__ float s_w[8];
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* dst      = out + static_cast<size_t>(t) * H;

    float ss = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(xr);
        for (int i = tid; i < H4; i += blockDim.x) {
            const uint2 xv = x4[i];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
        const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(H) + eps);
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        uint2* d4        = reinterpret_cast<uint2*>(dst);
        for (int i = tid; i < H4; i += blockDim.x) {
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
        for (int i = tid; i < H; i += blockDim.x) {
            float v = __bfloat162float(xr[i]);
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(H) + eps);
        for (int i = tid; i < H; i += blockDim.x) {
            dst[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * norm_w[i]);
        }
    }
}

__global__ void afmoe_post_norm_res_add_kernel(
    const __nv_bfloat16* __restrict__ x,      // [T, H] sublayer output
    const float*         __restrict__ norm_w, // [H] post_attention_layernorm / post_mlp_layernorm
    __nv_bfloat16*       __restrict__ res,    // [T, H] updated in-place: res += bf16(rmsnorm(x))
    int H, float eps
) {
    __shared__ float s_w[8];
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* rr       = res + static_cast<size_t>(t) * H;

    float ss = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(xr);
        for (int i = tid; i < H4; i += blockDim.x) {
            const uint2 xv = x4[i];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
        const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(H) + eps);
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        uint2* r4        = reinterpret_cast<uint2*>(rr);
        for (int i = tid; i < H4; i += blockDim.x) {
            const uint2  xv = x4[i];
            const uint2  rv = r4[i];
            const float4 wv = w4[i];
            float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            // Match PyTorch AfmoeRMSNorm BF16 rounding before residual add
            __nv_bfloat162 n0 = __floats2bfloat162_rn(fx0.x * inv * wv.x, fx0.y * inv * wv.y);
            __nv_bfloat162 n1 = __floats2bfloat162_rn(fx1.x * inv * wv.z, fx1.y * inv * wv.w);
            float2 fn0 = __bfloat1622float2(n0);
            float2 fn1 = __bfloat1622float2(n1);
            float2 fr0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
            float2 fr1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
            __nv_bfloat162 o0 = __floats2bfloat162_rn(fr0.x + fn0.x, fr0.y + fn0.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(fr1.x + fn1.x, fr1.y + fn1.y);
            r4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&o0),
                               *reinterpret_cast<const uint32_t*>(&o1));
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            float v = __bfloat162float(xr[i]);
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum_256(ss, s_w) / static_cast<float>(H) + eps);
        for (int i = tid; i < H; i += blockDim.x) {
            float n = __bfloat162float(__float2bfloat16(__bfloat162float(xr[i]) * inv * norm_w[i]));
            rr[i]   = __float2bfloat16(__bfloat162float(rr[i]) + n);
        }
    }
}

// ============================================================================
// 3. Per-Head Q/K RMSNorm + Conditional Neox RoPE (Local SWA only; NoPE on Full!)
//    + Direct KV Cache Store (K8V8 FP8 or BF16)
//    Grid: (T, n_q + n_kv), Block: 64 (for D=128: each thread owns pair (tid, tid+64))
// ============================================================================
template <bool USE_FP8_KV>
__global__ void afmoe_qk_norm_rope_store_kernel(
    __nv_bfloat16*       __restrict__ Q_io,    // [T, n_q, 128] (in-place)
    const __nv_bfloat16* __restrict__ K_in,    // [T, n_kv, 128]
    const __nv_bfloat16* __restrict__ V_in,    // [T, n_kv, 128]
    const float*         __restrict__ q_norm,  // [128]
    const float*         __restrict__ k_norm,  // [128]
    void*                __restrict__ K_cache, // [cap, n_kv, 128] (uint8 or bf16)
    float*               __restrict__ K_sc,    // [cap, n_kv] (FP8 only)
    void*                __restrict__ V_cache, // [cap, n_kv, 128] (uint8 or bf16)
    float*               __restrict__ V_sc,    // [cap, n_kv] (FP8 only)
    const int32_t*       __restrict__ d_pos,   // optional device pos ptr (nullptr => use pos_offset)
    int pos_offset, int n_q, int n_kv, int cap,
    bool is_ring, bool apply_rope, float rope_theta, float eps
) {
    constexpr int D    = 128;
    constexpr int HALF = 64;
    __shared__ float s_w[2];
    __shared__ float s_kv[2];

    const int t   = blockIdx.x;
    const int h   = blockIdx.y; // 0..n_q-1 => Q, n_q..n_q+n_kv-1 => K/V
    const int tid = threadIdx.x; // 0..63
    const int wid = tid >> 5;
    const int pos = (d_pos != nullptr ? d_pos[0] : pos_offset) + t;

    const bool is_q = (h < n_q);
    const int kh    = h - n_q;
    const __nv_bfloat16* src = is_q
        ? (Q_io + (static_cast<size_t>(t) * n_q + h) * D)
        : (K_in + (static_cast<size_t>(t) * n_kv + kh) * D);
    const float* nw = is_q ? q_norm : k_norm;

    float x0 = __bfloat162float(src[tid]);
    float x1 = __bfloat162float(src[tid + HALF]);
    float ss = warp_sum(x0 * x0 + x1 * x1);
    if ((tid & 31) == 0) s_w[wid] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(D) + eps);

    // Match PyTorch AfmoeRMSNorm BF16 rounding before RoPE
    float n0 = __bfloat162float(__float2bfloat16(x0 * inv * nw[tid]));
    float n1 = __bfloat162float(__float2bfloat16(x1 * inv * nw[tid + HALF]));

    float o0 = n0;
    float o1 = n1;
    if (apply_rope) {
        const float inv_freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(D));
        const float angle    = static_cast<float>(pos) * inv_freq;
        float s, c;
        __sincosf(angle, &s, &c);
        // Match transformers AfmoeRotaryEmbedding: cos/sin cast to bf16 before rotate_half
        const float cb = __bfloat162float(__float2bfloat16(c));
        const float sb = __bfloat162float(__float2bfloat16(s));
        o0 = n0 * cb - n1 * sb;
        o1 = n1 * cb + n0 * sb;
    }

    if (is_q) {
        __nv_bfloat16* qd = Q_io + (static_cast<size_t>(t) * n_q + h) * D;
        qd[tid]        = __float2bfloat16(o0);
        qd[tid + HALF] = __float2bfloat16(o1);
    } else {
        const int slot = is_ring ? (pos % cap) : pos;
        const size_t base = (static_cast<size_t>(slot) * n_kv + kh) * D;
        const __nv_bfloat16* vr = V_in + (static_cast<size_t>(t) * n_kv + kh) * D;
        if constexpr (USE_FP8_KV) {
            float k0 = __bfloat162float(__float2bfloat16(o0));
            float k1 = __bfloat162float(__float2bfloat16(o1));
            float v0 = __bfloat162float(vr[tid]);
            float v1 = __bfloat162float(vr[tid + HALF]);

            float km = warp_max(fmaxf(fabsf(k0), fabsf(k1)));
            if ((tid & 31) == 0) s_kv[wid] = km;
            __syncthreads();
            float ksc = fmaxf(fmaxf(s_kv[0], s_kv[1]) / 448.0f, 1e-8f);

            __syncthreads();
            float vm = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            if ((tid & 31) == 0) s_kv[wid] = vm;
            __syncthreads();
            float vsc = fmaxf(fmaxf(s_kv[0], s_kv[1]) / 448.0f, 1e-8f);

            if (tid == 0) {
                K_sc[static_cast<size_t>(slot) * n_kv + kh] = ksc;
                V_sc[static_cast<size_t>(slot) * n_kv + kh] = vsc;
            }
            uint8_t* kd = reinterpret_cast<uint8_t*>(K_cache) + base;
            uint8_t* vd = reinterpret_cast<uint8_t*>(V_cache) + base;
            const float ik = 1.0f / ksc;
            const float iv = 1.0f / vsc;
            kd[tid]        = f32_to_fp8_e4m3(k0 * ik);
            kd[tid + HALF] = f32_to_fp8_e4m3(k1 * ik);
            vd[tid]        = f32_to_fp8_e4m3(v0 * iv);
            vd[tid + HALF] = f32_to_fp8_e4m3(v1 * iv);
        } else {
            __nv_bfloat16* kd = reinterpret_cast<__nv_bfloat16*>(K_cache) + base;
            __nv_bfloat16* vd = reinterpret_cast<__nv_bfloat16*>(V_cache) + base;
            kd[tid]        = __float2bfloat16(o0);
            kd[tid + HALF] = __float2bfloat16(o1);
            vd[tid]        = vr[tid];
            vd[tid + HALF] = vr[tid + HALF];
        }
    }
}

// ============================================================================
// 4. Causal GQA Attention (SWA-128 Ring & Full Linear, K8V8 FP8 & BF16)
//    4a. FlashDecoding Split-KV T=1 (device-pointer pos, CUDA-Graph safe, 512K!)
// ============================================================================
template <bool USE_FP8_KV, int N_SPLITS>
__global__ void afmoe_attn_split_t1_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [n_q, 128]
    const void*          __restrict__ K_cache, // [cap, n_kv, 128]
    const float*         __restrict__ K_sc,    // [cap, n_kv]
    const void*          __restrict__ V_cache, // [cap, n_kv, 128]
    const float*         __restrict__ V_sc,    // [cap, n_kv]
    float*               __restrict__ part_m,  // [n_q, N_SPLITS]
    float*               __restrict__ part_l,  // [n_q, N_SPLITS]
    float*               __restrict__ part_o,  // [n_q, N_SPLITS, 128]
    const int32_t*       __restrict__ d_pos,   // [1]
    int n_q, int n_kv, int cap, int window_size, bool is_ring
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

    const int q_pos    = d_pos[0];
    const int kv_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int kv_end   = q_pos + 1;
    const int total_kv = kv_end - kv_start;
    const int chunk    = (total_kv + N_SPLITS - 1) / N_SPLITS;
    const int my_start = kv_start + sp * chunk;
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
        const int slot = is_ring ? (kv_pos % cap) : kv_pos;
        const size_t base = (static_cast<size_t>(slot) * n_kv + kvh) * D + lane * 4;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if constexpr (USE_FP8_KV) {
            const float ks = K_sc[static_cast<size_t>(slot) * n_kv + kvh];
            const float vs = V_sc[static_cast<size_t>(slot) * n_kv + kvh];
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
__global__ void afmoe_attn_split_reduce_t1_kernel(
    const float*   __restrict__ part_m, // [n_q, N_SPLITS]
    const float*   __restrict__ part_l, // [n_q, N_SPLITS]
    const float*   __restrict__ part_o, // [n_q, N_SPLITS, 128]
    __nv_bfloat16* __restrict__ out     // [n_q, 128]
) {
    constexpr int D = 128;
    constexpr float kNegInf = -3.402823466e+38f;
    const int qh = blockIdx.x;
    const int d  = threadIdx.x; // 0..127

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
__global__ void afmoe_attn_forward_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [T, n_q, 128]
    const void*          __restrict__ K_cache, // [cap, n_kv, 128]
    const float*         __restrict__ K_sc,    // [cap, n_kv]
    const void*          __restrict__ V_cache, // [cap, n_kv, 128]
    const float*         __restrict__ V_sc,    // [cap, n_kv]
    __nv_bfloat16*       __restrict__ out,     // [T, n_q, 128]
    int T, int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring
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

    const int q_pos    = pos_offset + t;
    const int kv_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int kv_end   = q_pos + 1;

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

    for (int kv_pos = kv_start + wid; kv_pos < kv_end; kv_pos += 4) {
        const int slot = is_ring ? (kv_pos % cap) : kv_pos;
        const size_t base = (static_cast<size_t>(slot) * n_kv + kvh) * D + lane * 4;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if constexpr (USE_FP8_KV) {
            const float ks = K_sc[static_cast<size_t>(slot) * n_kv + kvh];
            const float vs = V_sc[static_cast<size_t>(slot) * n_kv + kvh];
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
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        __nv_bfloat16* dst = out + (static_cast<size_t>(t) * n_q + qh) * D + lane * 4;
        __nv_bfloat162 r0 = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
        __nv_bfloat162 r1 = __floats2bfloat162_rn(a2 * inv_l, a3 * inv_l);
        *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<const uint32_t*>(&r0),
                                                    *reinterpret_cast<const uint32_t*>(&r1));
    }
}

// 4c. Wave M2-1 Switchable Dispatchers (GQA-Grouped FlashDecoding + 256T ldmatrix TC Prefill)
//     OPTC_GQA_GROUPED_DECODE=0 -> bit-exact rollback to legacy afmoe_attn_split_t1_kernel<8>
//     OPTC_GQA_TC_PREFILL=0     -> bit-exact rollback to legacy afmoe_attn_forward_kernel
template <bool USE_FP8_KV>
inline void launch_afmoe_attn_decode_t1(
    const __nv_bfloat16* Q,
    const void* K_cache, const float* K_sc,
    const void* V_cache, const float* V_sc,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* out,
    const int32_t* d_pos, int pos_offset,
    int n_q, int n_kv, int cap, int window_size, bool is_ring,
    cudaStream_t stream = nullptr
) {
    if (optc::shared_gqa_d128::optc_gqa_grouped_decode_enabled()) {
        optc::shared_gqa_d128::launch_gqa_d128_decode_t1<USE_FP8_KV>(
            Q, K_cache, K_sc, V_cache, V_sc, part_m, part_l, part_o, out,
            d_pos, pos_offset, n_q, n_kv, cap, window_size, is_ring, stream);
    } else {
        constexpr int kLegacySplits = 8;
        afmoe_attn_split_t1_kernel<USE_FP8_KV, kLegacySplits><<<dim3(kLegacySplits, n_q), 128, 0, stream>>>(
            Q, K_cache, K_sc, V_cache, V_sc, part_m, part_l, part_o,
            d_pos, n_q, n_kv, cap, window_size, is_ring);
        afmoe_attn_split_reduce_t1_kernel<kLegacySplits><<<n_q, 128, 0, stream>>>(
            part_m, part_l, part_o, out);
    }
}

template <bool USE_FP8_KV>
inline void launch_afmoe_attn_prefill(
    const __nv_bfloat16* Q,
    const void* K_cache, const float* K_sc,
    const void* V_cache, const float* V_sc,
    __nv_bfloat16* out,
    int T, int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring,
    cudaStream_t stream = nullptr
) {
    if (optc::shared_gqa_d128::optc_gqa_tc_prefill_enabled()) {
        optc::shared_gqa_d128::launch_gqa_d128_prefill_tc<USE_FP8_KV>(
            Q, K_cache, K_sc, V_cache, V_sc, out,
            T, pos_offset, n_q, n_kv, cap, window_size, is_ring, stream);
    } else {
        afmoe_attn_forward_kernel<USE_FP8_KV><<<dim3(T, n_q), 128, 0, stream>>>(
            Q, K_cache, K_sc, V_cache, V_sc, out,
            T, pos_offset, n_q, n_kv, cap, window_size, is_ring);
    }
}

template <bool USE_FP8_KV>
inline void launch_afmoe_attn_verify(
    const __nv_bfloat16* Q,
    const void* K_cache, const float* K_sc,
    const void* V_cache, const float* V_sc,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* out,
    int T, int pos_offset, int n_q, int n_kv, int cap, int window_size, bool is_ring,
    cudaStream_t stream = nullptr
) {
    const int eff_kv_len = (window_size > 0 && pos_offset >= window_size) ? window_size : pos_offset;
    if (T >= 2 && T <= optc::shared_gqa_d128::kGqaVerifyMaxTokens &&
        eff_kv_len >= optc::shared_gqa_d128::optc_gqa_verify_split_min_ctx() &&
        optc::shared_gqa_d128::optc_gqa_verify_split_enabled()) {
        optc::shared_gqa_d128::launch_gqa_d128_verify_split<USE_FP8_KV>(
            Q, K_cache, K_sc, V_cache, V_sc, part_m, part_l, part_o, out,
            T, pos_offset, n_q, n_kv, cap, window_size, is_ring, stream);
    } else {
        launch_afmoe_attn_prefill<USE_FP8_KV>(
            Q, K_cache, K_sc, V_cache, V_sc, out,
            T, pos_offset, n_q, n_kv, cap, window_size, is_ring, stream);
    }
}

// ============================================================================
// 5. Elementwise Helpers: Sigmoid Attn Gate, SwiGLU, BF16->FP32
// ============================================================================
__global__ void afmoe_sigmoid_gate_mul_kernel(
    __nv_bfloat16*       __restrict__ attn_out, // [N]
    const __nv_bfloat16* __restrict__ gate,     // [N]
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = __bfloat162float(gate[i]);
        const float s = 1.0f / (1.0f + expf(-g));
        attn_out[i]   = __float2bfloat16(__bfloat162float(attn_out[i]) * s);
    }
}

__global__ void afmoe_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate, // [N]
    const __nv_bfloat16* __restrict__ up,   // [N]
    __nv_bfloat16*       __restrict__ out,  // [N] (may alias gate)
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = __bfloat162float(gate[i]);
        const float u = __bfloat162float(up[i]);
        out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
    }
}

__global__ void afmoe_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ dst,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// ============================================================================
// 6. Sigmoid Top-K Router (E <= 512, top_k <= 16, expert_bias, route_norm, route_scale)
// ============================================================================
__global__ void afmoe_router_dot_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, H]
    const float*         __restrict__ router_w, // [E, H] FP32
    float*               __restrict__ logits,   // [T, E] FP32
    int T, int H, int E
) {
    // Grid = (E, T), Block = 128 (4 warps split H -> 512 CTAs for E=512, T=1!)
    __shared__ float s_w[4];
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int e    = blockIdx.x;
    const int t    = blockIdx.y;
    if (e >= E || t >= T) return;

    const float4* w4 = reinterpret_cast<const float4*>(router_w + static_cast<size_t>(e) * H);
    const uint2*  x4 = reinterpret_cast<const uint2*>(x + static_cast<size_t>(t) * H);
    const int H4 = H >> 2;
    float acc = 0.0f;
    for (int i = tid; i < H4; i += 128) {
        const float4 wv = __ldg(w4 + i);
        const uint2  xv = __ldg(x4 + i);
        float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        acc += wv.x * xf0.x + wv.y * xf0.y + wv.z * xf1.x + wv.w * xf1.y;
    }
    acc = warp_sum(acc);
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        logits[static_cast<size_t>(t) * E + e] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
}

__global__ void afmoe_router_topk_kernel(
    const float*   __restrict__ logits,      // [T, E]
    const float*   __restrict__ expert_bias, // [E]
    int32_t*       __restrict__ top_idx,     // [T, top_k]
    float*         __restrict__ top_w,       // [T, top_k]
    int E, int top_k, bool route_norm, float route_scale
) {
    // Grid = T, Block = 32 (1 warp per token; 0 B stack via 4.5 KiB SMEM!)
    constexpr int kMaxE = 512;
    constexpr float kNegInf = -3.402823466e+38f;
    if (E <= 0 || E > kMaxE || top_k <= 0 || top_k > E) return;
    __shared__ float   s_sc[kMaxE];
    __shared__ float   s_bi[kMaxE];
    __shared__ uint8_t s_used[kMaxE];

    const int t    = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const float* row = logits + static_cast<size_t>(t) * E;

    for (int e = lane; e < E; e += 32) {
        const float sc = 1.0f / (1.0f + expf(-row[e]));
        const float bi = sc + expert_bias[e];
        s_sc[e]   = isnan(sc) ? 0.0f : sc;
        s_bi[e]   = isnan(bi) ? kNegInf : bi;
        s_used[e] = 0u;
    }
    __syncwarp();

    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = kNegInf;
        int   best_e = -1;
        for (int e = lane; e < E; e += 32) {
            if (s_used[e]) continue;
            const float v = s_bi[e];
            if (best_e < 0 || v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        // Warp-wide deterministic argmax (lowest expert index breaks ties)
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
        const float mult = route_norm ? (route_scale / (wsum + 1e-20f)) : route_scale;
        for (int k = 0; k < top_k; ++k) {
            top_w[static_cast<size_t>(t) * top_k + k] *= mult;
        }
    }
}

// ============================================================================
// 7. Deterministic Routed + Shared MoE Reduction (`k = 0..top_k-1`, 0-ULP!)
//    Consumes `routed_slots[T * top_k, H]` (BF16 or FP32) + `shared_out[T, H]` (BF16)
// ============================================================================
__global__ void afmoe_moe_slot_reduce_bf16_kernel(
    const __nv_bfloat16* __restrict__ routed_slots, // [T, top_k, H]
    const float*         __restrict__ top_w,        // [T, top_k]
    const __nv_bfloat16* __restrict__ shared_out,   // [T, H] (optional; nullptr => 0)
    __nv_bfloat16*       __restrict__ out,          // [T, H]
    int H, int top_k
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* tw = top_w + static_cast<size_t>(t) * top_k;
    const __nv_bfloat16* sh = shared_out ? (shared_out + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * H;

    for (int i = tid; i < H; i += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const size_t s_idx = (static_cast<size_t>(t) * top_k + k) * H + i;
            acc = fmaf(tw[k], __bfloat162float(routed_slots[s_idx]), acc);
        }
        // Match PyTorch AfmoeSparseMoeBlock: routed_output (BF16) + shared_output (BF16)
        float routed_bf = __bfloat162float(__float2bfloat16(acc));
        float total     = sh ? (__bfloat162float(sh[i]) + routed_bf) : routed_bf;
        dst[i]          = __float2bfloat16(total);
    }
}

__global__ void afmoe_moe_slot_reduce_f32_kernel(
    const float*         __restrict__ routed_slots, // [T, top_k, H] FP32 (e.g. MXFP4 tiered output)
    const float*         __restrict__ top_w,        // [T, top_k] (optional; nullptr => unit weight 1.0f)
    const __nv_bfloat16* __restrict__ shared_out,   // [T, H] (optional)
    __nv_bfloat16*       __restrict__ out,          // [T, H]
    int H, int top_k
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* tw = top_w ? (top_w + static_cast<size_t>(t) * top_k) : nullptr;
    const __nv_bfloat16* sh = shared_out ? (shared_out + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * H;

    for (int i = tid; i < H; i += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const size_t s_idx = (static_cast<size_t>(t) * top_k + k) * H + i;
            const float w = tw ? tw[k] : 1.0f;
            acc = fmaf(w, routed_slots[s_idx], acc);
        }
        float routed_bf = __bfloat162float(__float2bfloat16(acc));
        float total     = sh ? (__bfloat162float(sh[i]) + routed_bf) : routed_bf;
        dst[i]          = __float2bfloat16(total);
    }
}

// ============================================================================
// 8. LDG.128 FP8-E4M3 LM Head (NO Softcap — exact AfmoeForCausalLM)
// ============================================================================
__global__ void afmoe_lm_head_fp8_kernel(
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

// Batched FP8-E4M3 LM Head (`[T, H] -> [T, V]` FP32, Grid: dim3((V+3)/4, T), Block: 128, 0 B SMEM/spills)
__global__ void afmoe_lm_head_fp8_batch_kernel(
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

} // namespace optc::afmoe
