#pragma once
// Option C Kernel #11 — Embedding->HC4 + GDN Causal Conv1d(k=4)+SiLU + GDN a/b Gate + L1 PLE INT4 (`ple_embed_conv.cuh`)
// Completes 100% of Qwen4-35B-A3B & Qwen4-Flash-Next-125B forward-pass operator coverage in pure C++20/CUDA!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include "ptx_cache_hints.cuh"

namespace optc::kernels {

#ifndef OPTC_W5B4_GDN_TOGGLE_DEFINED
#define OPTC_W5B4_GDN_TOGGLE_DEFINED
// Wave 5B4 GDN decode toggle (default true; set OPTC_USE_W5B4_GDN=0 for exact baseline A/B)
inline bool& optc_w5b4_gdn_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W5B4_GDN");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_w5b4_gdn() { return optc_w5b4_gdn_state(); }
inline void optc_set_w5b4_gdn_enabled(bool en) { optc_w5b4_gdn_state() = en; }
#endif

#ifndef OPTC_W8A1_T32_TOGGLE_DEFINED
#define OPTC_W8A1_T32_TOGGLE_DEFINED
// Wave 8A1 T=32 QSA + GDN toggle (default true; set OPTC_USE_W8A1_T32=0 for exact baseline A/B)
inline bool& optc_w8a1_t32_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W8A1_T32");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_w8a1_t32() { return optc_w8a1_t32_state(); }
inline void optc_set_w8a1_t32_enabled(bool en) { optc_w8a1_t32_state() = en; }
#endif

#ifndef OPTC_GDN_AB_FAST_TC_TOGGLE_DEFINED
#define OPTC_GDN_AB_FAST_TC_TOGGLE_DEFINED
// Wave E2 Fast Low-Footprint BF16 TC GDN a/b toggle (default OFF — Wave E VSM falsified +0.026 ms regression vs W5B4 SIMT; opt-in via OPTC_GDN_AB_FAST_TC=1)
inline bool& optc_gdn_ab_fast_tc_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_GDN_AB_FAST_TC");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_gdn_ab_fast_tc() { return optc_gdn_ab_fast_tc_state(); }
inline void optc_set_gdn_ab_fast_tc_enabled(bool en) { optc_gdn_ab_fast_tc_state() = en; }
#endif

#ifndef OPTC_GDN_AB_DEC_I2_TOGGLE_DEFINED
#define OPTC_GDN_AB_DEC_I2_TOGGLE_DEFINED
// Wave I2 Single-Pass Streaming GDN a/b Decode toggle (default true; set OPTC_GDN_AB_DEC_I2=0 for baseline A/B)
inline bool& optc_gdn_ab_dec_i2_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_GDN_AB_DEC_I2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_gdn_ab_dec_i2() { return optc_gdn_ab_dec_i2_state(); }
inline void optc_set_gdn_ab_dec_i2_enabled(bool en) { optc_gdn_ab_dec_i2_state() = en; }

// Optional 32-CTA fused-a+b variant toggle (default false -> 64-CTA split-a/b)
inline bool& optc_gdn_ab_dec_i2_32cta_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_GDN_AB_DEC_I2_32CTA");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_gdn_ab_dec_i2_32cta() { return optc_gdn_ab_dec_i2_32cta_state(); }
inline void optc_set_gdn_ab_dec_i2_32cta_enabled(bool en) { optc_gdn_ab_dec_i2_32cta_state() = en; }
#endif

#ifndef OPTC_GDN_QSA_DEC_Q2_TOGGLE_DEFINED
#define OPTC_GDN_QSA_DEC_Q2_TOGGLE_DEFINED
// Wave Q2 GDN+QSA Decode Optimization toggle (default true; set OPTC_GDN_QSA_DEC_Q2=0 for baseline A/B)
inline bool& optc_gdn_qsa_dec_q2_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_GDN_QSA_DEC_Q2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_gdn_qsa_dec_q2() { return optc_gdn_qsa_dec_q2_state(); }
inline void optc_set_gdn_qsa_dec_q2(bool en) { optc_gdn_qsa_dec_q2_state() = en; }
#endif

#ifndef OPTC_GDN_CONV_X1_TOGGLE_DEFINED
#define OPTC_GDN_CONV_X1_TOGGLE_DEFINED
// Wave X1 Vectorized Multi-CTA GDN Conv1D+SiLU+L2Norm & a/b T=1..16 toggle (default ON; set OPTC_GDN_CONV_X1=0 for Wave Q2 A/B)
inline bool& optc_gdn_conv_x1_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_GDN_CONV_X1");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_gdn_conv_x1() { return optc_gdn_conv_x1_state(); }
inline void optc_set_gdn_conv_x1(bool en) { optc_gdn_conv_x1_state() = en; }
#endif

#ifndef OPTC_GDN_AB_T1_Y1_TOGGLE_DEFINED
#define OPTC_GDN_AB_T1_Y1_TOGGLE_DEFINED
// Wave Z4a: Default OFF (`q2_t1` 64x128T L2::evict_first beats `y1_t1` 64x256T by -19.4 us/tok live on Plain T=1
// via 2x lower aux-stream warp contention & L2 eviction while mxf4_dense_gemv runs concurrently; set OPTC_GDN_AB_T1_Y1=1 for A/B)
inline bool& optc_gdn_ab_t1_y1_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_GDN_AB_T1_Y1");
        if (!v || !*v) return false;
        return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
    }();
    return enabled;
}
inline bool optc_use_gdn_ab_t1_y1() { return optc_gdn_ab_t1_y1_state(); }
inline void optc_set_gdn_ab_t1_y1(bool en) { optc_gdn_ab_t1_y1_state() = en; }
#endif

// 1) Token embedding lookup [T] -> 4-stream BF16 HC residual X[T, 4, H] in ONE launch!
__global__ void embed_tokens_to_hc4_kernel(
    const int32_t* __restrict__ token_ids,     // [T]
    const __nv_bfloat16* __restrict__ embed_w, // [V, H] BF16
    __nv_bfloat16* __restrict__ X_hc4,         // [T, 4, H] BF16
    int T,
    int H
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tok = token_ids[t];
    const __nv_bfloat16* src = embed_w + static_cast<size_t>(tok) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        __nv_bfloat16 v = src[i];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            X_hc4[(static_cast<size_t>(t) * 4 + s) * H + i] = v;
        }
    }
}

// 2) Exact Depthwise Causal Conv1d (kernel_size=4) + SiLU + Rolling State Update for GatedDeltaNet!
//    Supports decode (T=1..12) AND prefill (T=4096+) with ZERO Python fallback!
//    qkv_in:     [T, C] BF16 (C = 2*Hk*128 + Hv*128 = 8192 for 35B, 12288 for Flash-Next!)
//    conv_state: [C, 3] BF16 rolling history of last 3 tokens (updated in-place!)
//    conv_w:     [C, 4] BF16 depthwise weights
//    conv_b:     [C]    BF16 optional bias (nullptr if no bias)
//    qkv_out:    [T, C] BF16 SiLU-activated conv output
__global__ void gdn_causal_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_b,
    __nv_bfloat16* __restrict__ qkv_out,
    int T,
    int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);
    float b  = (conv_b != nullptr) ? __bfloat162float(conv_b[c]) : 0.0f;

    float s0 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 0]);
    float s1 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 1]);
    float s2 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 2]);

    for (int t = 0; t < T; ++t) {
        float x = __bfloat162float(qkv_in[static_cast<size_t>(t) * C + c]);
        float y = b + w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        float silu_y = y / (1.0f + __expf(-y));
        qkv_out[static_cast<size_t>(t) * C + c] = __float2bfloat16(silu_y);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    conv_state[static_cast<size_t>(c) * 3 + 0] = __float2bfloat16(s0);
    conv_state[static_cast<size_t>(c) * 3 + 1] = __float2bfloat16(s1);
    conv_state[static_cast<size_t>(c) * 3 + 2] = __float2bfloat16(s2);
}

// 2b) Fused QKVZ Split + Causal Conv1d(k=4)+SiLU + Rolling State Update!
//     Reads packed qkvz [T, C_qkv + C_v] ONCE, copies Z [T, C_v] AND runs conv1d+SiLU on QKV [T, C_qkv]
//     in ONE launch -> eliminates separate gdn_split_qkv_z launch + [T, 8192] HBM round-trip!
//     When WRITE_STATE=false (Zero-Replay speculative verify), leaves conv_state untouched and records raw QKV input into `conv_in_save`!
template <bool WRITE_STATE = true>
__global__ void gdn_split_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T, C_qkv + C_v]
    __nv_bfloat16* __restrict__ conv_state,       // [C_qkv, 3]
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ qkv_out,          // [T, C_qkv]
    __nv_bfloat16* __restrict__ z_out,            // [T, C_v]
    int T, int C_qkv, int C_v,
    __nv_bfloat16* __restrict__ conv_in_save = nullptr // [T, C_qkv] (only when WRITE_STATE=false)
) {
    const int tot = C_qkv + C_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= tot) return;
    if (c >= C_qkv) {
        const int zc = c - C_qkv;
        for (int t = 0; t < T; ++t) {
            z_out[static_cast<size_t>(t) * C_v + zc] = qkvz_in[static_cast<size_t>(t) * tot + c];
        }
        return;
    }

    float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    float s0 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 0]);
    float s1 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 1]);
    float s2 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 2]);

    for (int t = 0; t < T; ++t) {
        __nv_bfloat16 x_bf = qkvz_in[static_cast<size_t>(t) * tot + c];
        if constexpr (!WRITE_STATE) {
            if (conv_in_save != nullptr) conv_in_save[static_cast<size_t>(t) * C_qkv + c] = x_bf;
        }
        float x = __bfloat162float(x_bf);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[static_cast<size_t>(t) * C_qkv + c] = __float2bfloat16(y / (1.0f + __expf(-y)));
        s0 = s1; s1 = s2; s2 = x;
    }
    if constexpr (WRITE_STATE) {
        conv_state[static_cast<size_t>(c) * 3 + 0] = __float2bfloat16(s0);
        conv_state[static_cast<size_t>(c) * 3 + 1] = __float2bfloat16(s1);
        conv_state[static_cast<size_t>(c) * 3 + 2] = __float2bfloat16(s2);
    }
}

// 2b-fused-baseline) Original Bucket B Strike 4 decode kernel retained for exact A/B parity & benchmarking.
template <bool WRITE_STATE = true>
__global__ void gdn_split_conv1d_silu_l2norm_decode_baseline_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T, C_qkv + C_v]
    __nv_bfloat16* __restrict__ conv_state,       // [C_qkv, 3]
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ Q,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ K,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ V,                // [T, Hv, 128]
    __nv_bfloat16* __restrict__ Z,                // [T, Hv, 128]
    int T, int Hk, int Hv,
    __nv_bfloat16* __restrict__ conv_in_save = nullptr, // [T, C_qkv] (only when WRITE_STATE=false)
    float eps = 1e-6f
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const int tot   = C_qkv + C_v;

    if (h >= 2 * Hk + Hv) {
        const int hv = h - (2 * Hk + Hv);
        const int zc = hv * 128 + d;
        for (int t = 0; t < T; ++t) {
            Z[static_cast<size_t>(t) * C_v + zc] = qkvz_in[static_cast<size_t>(t) * tot + C_qkv + zc];
        }
        return;
    }

    const int c = h * 128 + d;
    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    float s0 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 0]);
    float s1 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 1]);
    float s2 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 2]);

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        for (int t = 0; t < T; ++t) {
            const __nv_bfloat16 x_bf = qkvz_in[static_cast<size_t>(t) * tot + c];
            if constexpr (!WRITE_STATE) {
                if (conv_in_save != nullptr) conv_in_save[static_cast<size_t>(t) * C_qkv + c] = x_bf;
            }
            const float x = __bfloat162float(x_bf);
            const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            V[(static_cast<size_t>(t) * Hv + hv) * 128 + d] = __float2bfloat16(y / (1.0f + __expf(-y)));
            s0 = s1; s1 = s2; s2 = x;
        }
        if constexpr (WRITE_STATE) {
            conv_state[static_cast<size_t>(c) * 3 + 0] = __float2bfloat16(s0);
            conv_state[static_cast<size_t>(c) * 3 + 1] = __float2bfloat16(s1);
            conv_state[static_cast<size_t>(c) * 3 + 2] = __float2bfloat16(s2);
        }
        return;
    }

    const bool is_q = (h < Hk);
    const int hk = is_q ? h : (h - Hk);
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
    __nv_bfloat16* dst_base = is_q ? Q : K;
    __shared__ float sm[4];

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16 x_bf = qkvz_in[static_cast<size_t>(t) * tot + c];
        if constexpr (!WRITE_STATE) {
            if (conv_in_save != nullptr) conv_in_save[static_cast<size_t>(t) * C_qkv + c] = x_bf;
        }
        const float x = __bfloat162float(x_bf);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1; s1 = s2; s2 = x;
        const float v_bf = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
        float ss = v_bf * v_bf;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((d & 31) == 0) sm[d >> 5] = ss;
        __syncthreads();
        if (d < 32) {
            float sv = (d < 4) ? sm[d] : 0.0f;
            sv += __shfl_down_sync(0xffffffffu, sv, 2);
            sv += __shfl_down_sync(0xffffffffu, sv, 1);
            if (d == 0) sm[0] = rsqrtf(sv + eps) * q_mul;
        }
        __syncthreads();
        const float inv = sm[0];
        __syncthreads();
        dst_base[(static_cast<size_t>(t) * Hk + hk) * 128 + d] = __float2bfloat16(v_bf * inv);
    }
    if constexpr (WRITE_STATE) {
        conv_state[static_cast<size_t>(c) * 3 + 0] = __float2bfloat16(s0);
        conv_state[static_cast<size_t>(c) * 3 + 1] = __float2bfloat16(s1);
        conv_state[static_cast<size_t>(c) * 3 + 2] = __float2bfloat16(s2);
    }
}

// 2b-fused-w5b4) Exact Wave 5B4 baseline kept for clean A/B parity & Cold-L2 regression gating.
template <bool WRITE_STATE = true>
__global__ void __launch_bounds__(128, 6) gdn_split_conv1d_silu_l2norm_decode_w5b4_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T, C_qkv + C_v]
    __nv_bfloat16* __restrict__ conv_state,       // [C_qkv, 3]
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ Q,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ K,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ V,                // [T, Hv, 128]
    __nv_bfloat16* __restrict__ Z,                // [T, Hv, 128]
    int T, int Hk, int Hv,
    __nv_bfloat16* __restrict__ conv_in_save = nullptr, // [T, C_qkv] (only when WRITE_STATE=false)
    float eps = 1e-6f
) {
    const int h = blockIdx.x;  // 0..Hk-1: Q | Hk..2*Hk-1: K | 2*Hk..2*Hk+Hv-1: V | 2*Hk+Hv..: Z
    const int d = threadIdx.x; // 0..127
    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const int tot   = C_qkv + C_v;

    if (h >= 2 * Hk + Hv) {
        const int hv = h - (2 * Hk + Hv);
        const int z_head_off = hv * 128;
        const int total_u4 = T * 16; // 16 uint4s (128 BF16s) per token per head
        for (int i = d; i < total_u4; i += 128) {
            const int t  = i >> 4;
            const int c8 = (i & 15) * 8;
            *reinterpret_cast<uint4*>(Z + static_cast<size_t>(t) * C_v + z_head_off + c8) =
                *reinterpret_cast<const uint4*>(qkvz_in + static_cast<size_t>(t) * tot + C_qkv + z_head_off + c8);
        }
        return;
    }

    const int c = h * 128 + d;
    const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

    __nv_bfloat16* cs_ptr = conv_state + static_cast<size_t>(c) * 3;
    float s0 = __bfloat162float(__ldg(cs_ptr + 0));
    float s1 = __bfloat162float(__ldg(cs_ptr + 1));
    float s2 = __bfloat162float(__ldg(cs_ptr + 2));

    const __nv_bfloat16* src_ptr = qkvz_in + c;
    __nv_bfloat16* save_ptr = (!WRITE_STATE && conv_in_save != nullptr) ? (conv_in_save + c) : nullptr;

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        __nv_bfloat16* v_ptr = V + static_cast<size_t>(hv) * 128 + d;
        int t = 0;
        for (; t + 3 < T; t += 4) {
            const __nv_bfloat16 x0_bf = __ldg(src_ptr + static_cast<size_t>(0) * tot);
            const __nv_bfloat16 x1_bf = __ldg(src_ptr + static_cast<size_t>(1) * tot);
            const __nv_bfloat16 x2_bf = __ldg(src_ptr + static_cast<size_t>(2) * tot);
            const __nv_bfloat16 x3_bf = __ldg(src_ptr + static_cast<size_t>(3) * tot);
            src_ptr += static_cast<size_t>(4) * tot;
            if constexpr (!WRITE_STATE) {
                if (save_ptr != nullptr) {
                    save_ptr[static_cast<size_t>(0) * C_qkv] = x0_bf;
                    save_ptr[static_cast<size_t>(1) * C_qkv] = x1_bf;
                    save_ptr[static_cast<size_t>(2) * C_qkv] = x2_bf;
                    save_ptr[static_cast<size_t>(3) * C_qkv] = x3_bf;
                    save_ptr += static_cast<size_t>(4) * C_qkv;
                }
            }
            const float x0 = __bfloat162float(x0_bf);
            const float x1 = __bfloat162float(x1_bf);
            const float x2 = __bfloat162float(x2_bf);
            const float x3 = __bfloat162float(x3_bf);

            const float y0 = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x0;
            const float y1 = w0 * s1 + w1 * s2 + w2 * x0 + w3 * x1;
            const float y2 = w0 * s2 + w1 * x0 + w2 * x1 + w3 * x2;
            const float y3 = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
            s0 = x1; s1 = x2; s2 = x3;

            v_ptr[static_cast<size_t>(0) * C_v] = __float2bfloat16(y0 / (1.0f + __expf(-y0)));
            v_ptr[static_cast<size_t>(1) * C_v] = __float2bfloat16(y1 / (1.0f + __expf(-y1)));
            v_ptr[static_cast<size_t>(2) * C_v] = __float2bfloat16(y2 / (1.0f + __expf(-y2)));
            v_ptr[static_cast<size_t>(3) * C_v] = __float2bfloat16(y3 / (1.0f + __expf(-y3)));
            v_ptr += static_cast<size_t>(4) * C_v;
        }
        for (; t < T; ++t) {
            const __nv_bfloat16 x_bf = __ldg(src_ptr);
            src_ptr += tot;
            if constexpr (!WRITE_STATE) {
                if (save_ptr != nullptr) {
                    *save_ptr = x_bf;
                    save_ptr += C_qkv;
                }
            }
            const float x = __bfloat162float(x_bf);
            const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            *v_ptr = __float2bfloat16(y / (1.0f + __expf(-y)));
            v_ptr += C_v;
            s0 = s1; s1 = s2; s2 = x;
        }
        if constexpr (WRITE_STATE) {
            cs_ptr[0] = __float2bfloat16(s0);
            cs_ptr[1] = __float2bfloat16(s1);
            cs_ptr[2] = __float2bfloat16(s2);
        }
        return;
    }

    const bool is_q = (h < Hk);
    const int hk = is_q ? h : (h - Hk);
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
    __nv_bfloat16* dst_ptr = (is_q ? Q : K) + static_cast<size_t>(hk) * 128 + d;
    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ alignas(16) float sm[2][8][4];

    if (T == 1) {
        const __nv_bfloat16 x_bf = __ldg(src_ptr);
        if constexpr (!WRITE_STATE) {
            if (save_ptr != nullptr) *save_ptr = x_bf;
        }
        const float x = __bfloat162float(x_bf);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        const float v_bf = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
        float ss = v_bf * v_bf;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sm[0][0][warp] = ss;
        __syncthreads();
        const float4 w4 = *reinterpret_cast<const float4*>(&sm[0][0][0]);
        const float sv = (w4.x + w4.z) + (w4.y + w4.w);
        const float inv = rsqrtf(sv + eps) * q_mul;
        *dst_ptr = __float2bfloat16(v_bf * inv);
        if constexpr (WRITE_STATE) {
            cs_ptr[0] = __float2bfloat16(s1);
            cs_ptr[1] = __float2bfloat16(s2);
            cs_ptr[2] = __float2bfloat16(x);
        }
        return;
    }

    int batch_id = 0;
    for (int tb = 0; tb < T; tb += 8, ++batch_id) {
        const int buf = batch_id & 1;
        const int nb  = (tb + 8 <= T) ? 8 : (T - tb);

        __nv_bfloat16 x_bf[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            x_bf[k] = (k < nb) ? __ldg(src_ptr + static_cast<size_t>(k) * tot) : __float2bfloat16(0.0f);
        }
        src_ptr += static_cast<size_t>(nb) * tot;

        if constexpr (!WRITE_STATE) {
            if (save_ptr != nullptr) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < nb) save_ptr[static_cast<size_t>(k) * C_qkv] = x_bf[k];
                }
                save_ptr += static_cast<size_t>(nb) * C_qkv;
            }
        }

        float v_bf[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nb) {
                const float x = __bfloat162float(x_bf[k]);
                const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                s0 = s1; s1 = s2; s2 = x;
                const float vb = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
                v_bf[k] = vb;
                float ss = vb * vb;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
                if (lane == 0) sm[buf][k][warp] = ss;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nb) {
                const float4 w4 = *reinterpret_cast<const float4*>(&sm[buf][k][0]);
                const float sv = (w4.x + w4.z) + (w4.y + w4.w);
                const float inv = rsqrtf(sv + eps) * q_mul;
                dst_ptr[static_cast<size_t>(k) * C_k] = __float2bfloat16(v_bf[k] * inv);
            }
        }
        dst_ptr += static_cast<size_t>(nb) * C_k;
    }

    if constexpr (WRITE_STATE) {
        cs_ptr[0] = __float2bfloat16(s0);
        cs_ptr[1] = __float2bfloat16(s1);
        cs_ptr[2] = __float2bfloat16(s2);
    }
}

// 2b-fused-q2) Wave Q2 baseline retained for exact A/B parity & Cold-L2 regression gating (`OPTC_GDN_CONV_X1=0`).
template <bool WRITE_STATE = true>
__global__ void __launch_bounds__(128, 6) gdn_split_conv1d_silu_l2norm_decode_q2_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T, C_qkv + C_v]
    __nv_bfloat16* __restrict__ conv_state,       // [C_qkv, 3]
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ Q,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ K,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ V,                // [T, Hv, 128]
    __nv_bfloat16* __restrict__ Z,                // [T, Hv, 128]
    int T, int Hk, int Hv,
    __nv_bfloat16* __restrict__ conv_in_save = nullptr, // [T, C_qkv] (only when WRITE_STATE=false)
    float eps = 1e-6f
) {
    const int h = blockIdx.x;  // 0..Hk-1: Q | Hk..2*Hk-1: K | 2*Hk..2*Hk+Hv-1: V | 2*Hk+Hv..: Z
    const int d = threadIdx.x; // 0..127
    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const int tot   = C_qkv + C_v;

    if (h >= 2 * Hk + Hv) {
        const int hv = h - (2 * Hk + Hv);
        const int z_head_off = hv * 128;
        const int total_u4 = T * 16; // 16 uint4s (128 BF16s) per token per head
        for (int i = d; i < total_u4; i += 128) {
            const int t  = i >> 4;
            const int c8 = (i & 15) * 8;
            *reinterpret_cast<uint4*>(Z + static_cast<size_t>(t) * C_v + z_head_off + c8) =
                __ldg(reinterpret_cast<const uint4*>(qkvz_in + static_cast<size_t>(t) * tot + C_qkv + z_head_off + c8));
        }
        return;
    }

    const int lane = d & 31;
    const int warp = d >> 5;
    const int c = h * 128 + d;
    const uint64_t wpol = optc_l2_evict_first_policy();

    const uint2 wraw = ldg_stream_u2(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4), wpol);
    const float w0 = __uint_as_float(wraw.x << 16);
    const float w1 = __uint_as_float(wraw.x & 0xFFFF0000u);
    const float w2 = __uint_as_float(wraw.y << 16);
    const float w3 = __uint_as_float(wraw.y & 0xFFFF0000u);

    __nv_bfloat16* cs_ptr = conv_state + static_cast<size_t>(c) * 3;
    float s0 = __bfloat162float(__ldg(cs_ptr + 0));
    float s1 = __bfloat162float(__ldg(cs_ptr + 1));
    float s2 = __bfloat162float(__ldg(cs_ptr + 2));

    const __nv_bfloat16* src_ptr = qkvz_in + c;
    __nv_bfloat16* save_ptr = (!WRITE_STATE && conv_in_save != nullptr) ? (conv_in_save + c) : nullptr;

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        __nv_bfloat16* v_ptr = V + static_cast<size_t>(hv) * 128 + d;
        int t = 0;
        for (; t + 3 < T; t += 4) {
            const __nv_bfloat16 x0_bf = __ldg(src_ptr + static_cast<size_t>(0) * tot);
            const __nv_bfloat16 x1_bf = __ldg(src_ptr + static_cast<size_t>(1) * tot);
            const __nv_bfloat16 x2_bf = __ldg(src_ptr + static_cast<size_t>(2) * tot);
            const __nv_bfloat16 x3_bf = __ldg(src_ptr + static_cast<size_t>(3) * tot);
            src_ptr += static_cast<size_t>(4) * tot;
            if constexpr (!WRITE_STATE) {
                if (save_ptr != nullptr) {
                    save_ptr[static_cast<size_t>(0) * C_qkv] = x0_bf;
                    save_ptr[static_cast<size_t>(1) * C_qkv] = x1_bf;
                    save_ptr[static_cast<size_t>(2) * C_qkv] = x2_bf;
                    save_ptr[static_cast<size_t>(3) * C_qkv] = x3_bf;
                    save_ptr += static_cast<size_t>(4) * C_qkv;
                }
            }
            const float x0 = __bfloat162float(x0_bf);
            const float x1 = __bfloat162float(x1_bf);
            const float x2 = __bfloat162float(x2_bf);
            const float x3 = __bfloat162float(x3_bf);

            const float y0 = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x0;
            const float y1 = w0 * s1 + w1 * s2 + w2 * x0 + w3 * x1;
            const float y2 = w0 * s2 + w1 * x0 + w2 * x1 + w3 * x2;
            const float y3 = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
            s0 = x1; s1 = x2; s2 = x3;

            v_ptr[static_cast<size_t>(0) * C_v] = __float2bfloat16(y0 / (1.0f + __expf(-y0)));
            v_ptr[static_cast<size_t>(1) * C_v] = __float2bfloat16(y1 / (1.0f + __expf(-y1)));
            v_ptr[static_cast<size_t>(2) * C_v] = __float2bfloat16(y2 / (1.0f + __expf(-y2)));
            v_ptr[static_cast<size_t>(3) * C_v] = __float2bfloat16(y3 / (1.0f + __expf(-y3)));
            v_ptr += static_cast<size_t>(4) * C_v;
        }
        for (; t < T; ++t) {
            const __nv_bfloat16 x_bf = __ldg(src_ptr);
            src_ptr += tot;
            if constexpr (!WRITE_STATE) {
                if (save_ptr != nullptr) {
                    *save_ptr = x_bf;
                    save_ptr += C_qkv;
                }
            }
            const float x = __bfloat162float(x_bf);
            const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            *v_ptr = __float2bfloat16(y / (1.0f + __expf(-y)));
            v_ptr += C_v;
            s0 = s1; s1 = s2; s2 = x;
        }
        if constexpr (WRITE_STATE) {
            cs_ptr[0] = __float2bfloat16(s0);
            cs_ptr[1] = __float2bfloat16(s1);
            cs_ptr[2] = __float2bfloat16(s2);
        }
        return;
    }

    const bool is_q = (h < Hk);
    const int hk = is_q ? h : (h - Hk);
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
    __nv_bfloat16* dst_ptr = (is_q ? Q : K) + static_cast<size_t>(hk) * 128 + d;
    __shared__ alignas(16) float sm[2][8][4];

    if (T == 1) {
        const __nv_bfloat16 x_bf = __ldg(src_ptr);
        if constexpr (!WRITE_STATE) {
            if (save_ptr != nullptr) *save_ptr = x_bf;
        }
        const float x = __bfloat162float(x_bf);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        const float v_bf = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
        float ss = v_bf * v_bf;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sm[0][0][warp] = ss;
        __syncthreads();
        const float4 w4 = *reinterpret_cast<const float4*>(&sm[0][0][0]);
        const float sv = (w4.x + w4.z) + (w4.y + w4.w);
        const float inv = rsqrtf(sv + eps) * q_mul;
        *dst_ptr = __float2bfloat16(v_bf * inv);
        if constexpr (WRITE_STATE) {
            cs_ptr[0] = __float2bfloat16(s1);
            cs_ptr[1] = __float2bfloat16(s2);
            cs_ptr[2] = __float2bfloat16(x);
        }
        return;
    }

    if (T <= 4) {
        __nv_bfloat16 x_bf[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            x_bf[k] = (k < T) ? __ldg(src_ptr + static_cast<size_t>(k) * tot) : __float2bfloat16(0.0f);
        }
        if constexpr (!WRITE_STATE) {
            if (save_ptr != nullptr) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < T) save_ptr[static_cast<size_t>(k) * C_qkv] = x_bf[k];
                }
            }
        }
        float v_bf[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < T) {
                const float x = __bfloat162float(x_bf[k]);
                const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                s0 = s1; s1 = s2; s2 = x;
                const float vb = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
                v_bf[k] = vb;
                float ss = vb * vb;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
                if (lane == 0) sm[0][k][warp] = ss;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < T) {
                const float4 w4 = *reinterpret_cast<const float4*>(&sm[0][k][0]);
                const float sv = (w4.x + w4.z) + (w4.y + w4.w);
                const float inv = rsqrtf(sv + eps) * q_mul;
                dst_ptr[static_cast<size_t>(k) * C_k] = __float2bfloat16(v_bf[k] * inv);
            }
        }
        if constexpr (WRITE_STATE) {
            cs_ptr[0] = __float2bfloat16(s0);
            cs_ptr[1] = __float2bfloat16(s1);
            cs_ptr[2] = __float2bfloat16(s2);
        }
        return;
    }

    int batch_id = 0;
    for (int tb = 0; tb < T; tb += 8, ++batch_id) {
        const int buf = batch_id & 1;
        const int nb  = (tb + 8 <= T) ? 8 : (T - tb);

        __nv_bfloat16 x_bf[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            x_bf[k] = (k < nb) ? __ldg(src_ptr + static_cast<size_t>(k) * tot) : __float2bfloat16(0.0f);
        }
        src_ptr += static_cast<size_t>(nb) * tot;

        if constexpr (!WRITE_STATE) {
            if (save_ptr != nullptr) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < nb) save_ptr[static_cast<size_t>(k) * C_qkv] = x_bf[k];
                }
                save_ptr += static_cast<size_t>(nb) * C_qkv;
            }
        }

        float v_bf[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nb) {
                const float x = __bfloat162float(x_bf[k]);
                const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                s0 = s1; s1 = s2; s2 = x;
                const float vb = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
                v_bf[k] = vb;
                float ss = vb * vb;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
                if (lane == 0) sm[buf][k][warp] = ss;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nb) {
                const float4 w4 = *reinterpret_cast<const float4*>(&sm[buf][k][0]);
                const float sv = (w4.x + w4.z) + (w4.y + w4.w);
                const float inv = rsqrtf(sv + eps) * q_mul;
                dst_ptr[static_cast<size_t>(k) * C_k] = __float2bfloat16(v_bf[k] * inv);
            }
        }
        dst_ptr += static_cast<size_t>(nb) * C_k;
    }

    if constexpr (WRITE_STATE) {
        cs_ptr[0] = __float2bfloat16(s0);
        cs_ptr[1] = __float2bfloat16(s1);
        cs_ptr[2] = __float2bfloat16(s2);
    }
}

// ============================================================================
// 2b-x1) Wave X1 Vectorized Multi-CTA GDN Split + Causal Conv1D(k=4) + SiLU + Q/K L2-Norm (T=1..31)
//        - Eliminates scalar 16-bit conv_state/qkvz_in/QKV loads & stores and 96-CTA SM underutilization!
//        - `gdn_split_conv1d_silu_l2norm_x1_t1_kernel` (T==1): 128-thread parallel LDG.128 (64 conv_w + 48 conv_state + 16 qkvz_in)
//          with zero warp divergence -> 25-26 regs, 0B spills!
//        - `gdn_split_conv1d_silu_l2norm_x1_4w128_kernel` (T>=2): 4 warps/CTA (1 warp = 128-dim head x 1 token,
//          uint2 coalesced + in-register PRMT conv_state transpose + 0-barrier warp-shuffle L2Norm),
//          grid = (2*Hk+Hv)*ceil(T/4) + Hv*ceil(T/8) CTAs (160..320 CTAs @ T=8..16 on 170 SMs!).
//          100% race-free for WRITE_STATE=true: ONLY t_tile==0 touches conv_state (1 CTA barrier, 0 atomics!).
//        - `gdn_split_conv1d_silu_l2norm_decode_kernel`: signature-compatible `<<<2*Hk+2*Hv, 128>>>` drop-in
//          upgraded with T==1 parallel LDG.128, T=2..4 4-warp zero-SMEM, and T>=5 SMEM-staged uint4 8-half-warp!
// ============================================================================
__device__ __forceinline__ uint4 gdn_conv_x1_ldg128_evict(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void gdn_conv_x1_unpack_cs3_u2(
    const uint2 u0, const uint2 u1, const uint2 u2,
    uint2& s0, uint2& s1, uint2& s2
) {
    s0.x = __byte_perm(u0.x, u0.y, 0x7610u);
    s1.x = __byte_perm(u0.x, u1.x, 0x5432u);
    s2.x = __byte_perm(u0.y, u1.x, 0x7610u);
    s0.y = __byte_perm(u1.y, u2.x, 0x7610u);
    s1.y = __byte_perm(u1.y, u2.y, 0x5432u);
    s2.y = __byte_perm(u2.x, u2.y, 0x7610u);
}

__device__ __forceinline__ void gdn_conv_x1_pack_cs3_u2(
    const uint2 s0, const uint2 s1, const uint2 s2,
    uint2& u0, uint2& u1, uint2& u2
) {
    u0.x = __byte_perm(s0.x, s1.x, 0x5410u);
    u0.y = __byte_perm(s2.x, s0.x, 0x7610u);
    u1.x = __byte_perm(s1.x, s2.x, 0x7632u);
    u1.y = __byte_perm(s0.y, s1.y, 0x5410u);
    u2.x = __byte_perm(s2.y, s0.y, 0x7610u);
    u2.y = __byte_perm(s1.y, s2.y, 0x7632u);
}

__device__ __forceinline__ void gdn_conv_x1_unpack_cs3_u4(
    const uint4 u0, const uint4 u1, const uint4 u2,
    uint4& s0, uint4& s1, uint4& s2
) {
    s0.x = __byte_perm(u0.x, u0.y, 0x7610u);
    s1.x = __byte_perm(u0.x, u0.z, 0x5432u);
    s2.x = __byte_perm(u0.y, u0.z, 0x7610u);
    s0.y = __byte_perm(u0.w, u1.x, 0x7610u);
    s1.y = __byte_perm(u0.w, u1.y, 0x5432u);
    s2.y = __byte_perm(u1.x, u1.y, 0x7610u);
    s0.z = __byte_perm(u1.z, u1.w, 0x7610u);
    s1.z = __byte_perm(u1.z, u2.x, 0x5432u);
    s2.z = __byte_perm(u1.w, u2.x, 0x7610u);
    s0.w = __byte_perm(u2.y, u2.z, 0x7610u);
    s1.w = __byte_perm(u2.y, u2.w, 0x5432u);
    s2.w = __byte_perm(u2.z, u2.w, 0x7610u);
}

__device__ __forceinline__ void gdn_conv_x1_pack_cs3_u4(
    const uint4 s0, const uint4 s1, const uint4 s2,
    uint4& u0, uint4& u1, uint4& u2
) {
    u0.x = __byte_perm(s0.x, s1.x, 0x5410u);
    u0.y = __byte_perm(s2.x, s0.x, 0x7610u);
    u0.z = __byte_perm(s1.x, s2.x, 0x7632u);
    u0.w = __byte_perm(s0.y, s1.y, 0x5410u);
    u1.x = __byte_perm(s2.y, s0.y, 0x7610u);
    u1.y = __byte_perm(s1.y, s2.y, 0x7632u);
    u1.z = __byte_perm(s0.z, s1.z, 0x5410u);
    u1.w = __byte_perm(s2.z, s0.z, 0x7610u);
    u2.x = __byte_perm(s1.z, s2.z, 0x7632u);
    u2.y = __byte_perm(s0.w, s1.w, 0x5410u);
    u2.z = __byte_perm(s2.w, s0.w, 0x7610u);
    u2.w = __byte_perm(s1.w, s2.w, 0x7632u);
}

__device__ __forceinline__ float2 gdn_conv_x1_pair_exact(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    uint32_t wp00, uint32_t wp01, uint32_t wp10, uint32_t wp11
) {
    const float y0 = fmaf(__uint_as_float(wp01 & 0xFFFF0000u), __uint_as_float(d << 16),
                     fmaf(__uint_as_float(wp01 << 16),         __uint_as_float(c << 16),
                     fmaf(__uint_as_float(wp00 & 0xFFFF0000u), __uint_as_float(b << 16),
                          __uint_as_float(wp00 << 16) *        __uint_as_float(a << 16))));
    const float y1 = fmaf(__uint_as_float(wp11 & 0xFFFF0000u), __uint_as_float(d & 0xFFFF0000u),
                     fmaf(__uint_as_float(wp11 << 16),         __uint_as_float(c & 0xFFFF0000u),
                     fmaf(__uint_as_float(wp10 & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u),
                          __uint_as_float(wp10 << 16) *        __uint_as_float(a & 0xFFFF0000u))));
    return make_float2(y0 / (1.0f + __expf(-y0)), y1 / (1.0f + __expf(-y1)));
}

__device__ __forceinline__ void gdn_conv_x1_emit_tok_warp32(
    uint2 s0, uint2 s1, uint2 s2, uint2 r0,
    uint4 wu0, uint4 wu1,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
    int h, int tk, int Hk, int Hv, int lane, float eps
) {
    const float2 p0 = gdn_conv_x1_pair_exact(s0.x, s1.x, s2.x, r0.x, wu0.x, wu0.y, wu0.z, wu0.w);
    const float2 p1 = gdn_conv_x1_pair_exact(s0.y, s1.y, s2.y, r0.y, wu1.x, wu1.y, wu1.z, wu1.w);
    uint2 out_u2;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    ob[0] = __floats2bfloat162_rn(p0.x, p0.y);
    ob[1] = __floats2bfloat162_rn(p1.x, p1.y);
    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        *reinterpret_cast<uint2*>(V + (static_cast<size_t>(tk) * Hv + hv) * 128 + lane * 4) = out_u2;
    } else {
        const bool is_q = (h < Hk);
        const int  hk   = is_q ? h : (h - Hk);
        const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
        const float2 v0 = __bfloat1622float2(ob[0]);
        const float2 v1 = __bfloat1622float2(ob[1]);
        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, v1.y * v1.y)));
        ss += __shfl_xor_sync(0xffffffffu, ss, 16);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        const float inv = rsqrtf(ss + eps) * q_mul;
        ob[0] = __floats2bfloat162_rn(v0.x * inv, v0.y * inv);
        ob[1] = __floats2bfloat162_rn(v1.x * inv, v1.y * inv);
        *reinterpret_cast<uint2*>((is_q ? Q : K) + (static_cast<size_t>(tk) * Hk + hk) * 128 + lane * 4) = out_u2;
    }
}

template <bool WRITE_STATE = true>
__global__ void __launch_bounds__(128, 8) gdn_split_conv1d_silu_l2norm_x1_t1_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [1, C_qkv + C_v]
    __nv_bfloat16* __restrict__ conv_state,       // [C_qkv, 3]
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ Q,                // [1, Hk, 128]
    __nv_bfloat16* __restrict__ K,                // [1, Hk, 128]
    __nv_bfloat16* __restrict__ V,                // [1, Hv, 128]
    __nv_bfloat16* __restrict__ Z,                // [1, Hv, 128]
    int Hk, int Hv,
    __nv_bfloat16* __restrict__ conv_in_save = nullptr,
    float eps = 1e-6f
) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    if (h >= 2 * Hk + Hv) {
        if (tid < 16) {
            const int hv = h - (2 * Hk + Hv);
            const int zc = hv * 128 + tid * 8;
            *reinterpret_cast<uint4*>(Z + zc) = gdn_conv_x1_ldg128_evict(qkvz_in + C_qkv + zc, l2_pol);
        }
        return;
    }

    __shared__ alignas(16) uint4 sm_w[64];
    __shared__ alignas(16) uint4 sm_cs[48];
    __shared__ alignas(16) uint4 sm_x[16];
    __shared__ alignas(16) uint4 sm_cs_out[48];
    __shared__ float sm_red[4];

    const uint4* w_ptr  = reinterpret_cast<const uint4*>(conv_w + static_cast<size_t>(h) * 512);
    uint4*       cs_ptr = reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(h) * 384);
    const int head_c = h * 128;

    // All 128 threads issue one coalesced LDG.128 in parallel (predicated in Warp 3 -> 1 HBM round-trip!)
    if (tid < 64) {
        sm_w[tid] = gdn_conv_x1_ldg128_evict(w_ptr + tid, l2_pol);
    } else if (tid < 112) {
        sm_cs[tid - 64] = __ldg(cs_ptr + (tid - 64));
    } else {
        sm_x[tid - 112] = gdn_conv_x1_ldg128_evict(qkvz_in + head_c + (tid - 112) * 8, l2_pol);
    }
    __syncthreads();

    if constexpr (!WRITE_STATE) {
        if (conv_in_save != nullptr && tid < 16) {
            *reinterpret_cast<uint4*>(conv_in_save + head_c + tid * 8) = sm_x[tid];
        }
    }

    const uint2 wr = reinterpret_cast<const uint2*>(sm_w)[tid];
    const auto* cs_bf = reinterpret_cast<const __nv_bfloat16*>(sm_cs);
    const auto* x_bf  = reinterpret_cast<const __nv_bfloat16*>(sm_x);

    const __nv_bfloat16 b0 = cs_bf[tid * 3 + 0];
    const __nv_bfloat16 b1 = cs_bf[tid * 3 + 1];
    const __nv_bfloat16 b2 = cs_bf[tid * 3 + 2];
    const __nv_bfloat16 bx = x_bf[tid];
    const float y = fmaf(__uint_as_float(wr.y & 0xFFFF0000u), __bfloat162float(bx),
                    fmaf(__uint_as_float(wr.y << 16),         __bfloat162float(b2),
                    fmaf(__uint_as_float(wr.x & 0xFFFF0000u), __bfloat162float(b1),
                         __uint_as_float(wr.x << 16) *        __bfloat162float(b0))));
    const __nv_bfloat16 sy_bf = __float2bfloat16(y / (1.0f + __expf(-y)));

    if constexpr (WRITE_STATE) {
        auto* cs_out = reinterpret_cast<__nv_bfloat16*>(sm_cs_out);
        cs_out[tid * 3 + 0] = b1;
        cs_out[tid * 3 + 1] = b2;
        cs_out[tid * 3 + 2] = bx;
    }

    if (h >= 2 * Hk) {
        V[static_cast<size_t>(h - 2 * Hk) * 128 + tid] = sy_bf;
        if constexpr (WRITE_STATE) {
            __syncthreads();
            if (tid < 48) cs_ptr[tid] = sm_cs_out[tid];
        }
    } else {
        const bool is_q = (h < Hk);
        const int  hk   = is_q ? h : (h - Hk);
        const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
        const float v_bf = __bfloat162float(sy_bf);
        float ss = v_bf * v_bf;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((tid & 31) == 0) sm_red[tid >> 5] = ss;
        __syncthreads();
        if constexpr (WRITE_STATE) {
            if (tid < 48) cs_ptr[tid] = sm_cs_out[tid];
        }
        const float4 w4 = *reinterpret_cast<const float4*>(sm_red);
        const float inv = rsqrtf((w4.x + w4.z) + (w4.y + w4.w) + eps) * q_mul;
        (is_q ? Q : K)[static_cast<size_t>(hk) * 128 + tid] = __float2bfloat16(v_bf * inv);
    }
}

template <bool WRITE_STATE = true>
__global__ void __launch_bounds__(128, 4) gdn_split_conv1d_silu_l2norm_x1_4w128_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T, C_qkv + C_v]
    __nv_bfloat16* __restrict__ conv_state,       // [C_qkv, 3]
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ Q,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ K,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ V,                // [T, Hv, 128]
    __nv_bfloat16* __restrict__ Z,                // [T, Hv, 128]
    int T, int Hk, int Hv,
    __nv_bfloat16* __restrict__ conv_in_save,
    float eps,
    int n_t_tiles
) {
    const int bid = blockIdx.x;
    const int n_qkv_heads = 2 * Hk + Hv;
    const int n_qkv_ctas  = n_qkv_heads * n_t_tiles;
    const int C_v   = Hv * 128;
    const int C_qkv = n_qkv_heads * 128;
    const int tot   = C_qkv + C_v;
    const int tid   = threadIdx.x;

    if (bid >= n_qkv_ctas) {
        const int zb = bid - n_qkv_ctas;
        const int hv = zb % Hv;
        const int tz = zb / Hv;
        const int tk = tz * 8 + (tid >> 4);
        if (tk < T) {
            const int c8 = (tid & 15) * 8;
            const int zc = hv * 128 + c8;
            const uint64_t l2_pol = optc_l2_evict_first_policy();
            *reinterpret_cast<uint4*>(Z + static_cast<size_t>(tk) * C_v + zc) =
                gdn_conv_x1_ldg128_evict(qkvz_in + static_cast<size_t>(tk) * tot + C_qkv + zc, l2_pol);
        }
        return;
    }

    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int h      = bid % n_qkv_heads;
    const int t_tile = bid / n_qkv_heads;
    const int tk     = t_tile * 4 + warp;
    const int c0     = h * 128 + lane * 4;

    uint2 cs_s0{}, cs_s1{}, cs_s2{};
    if (tk < T) {
        const uint4* wp = reinterpret_cast<const uint4*>(conv_w + static_cast<size_t>(c0) * 4);
        const uint4 wu0 = __ldg(wp + 0);
        const uint4 wu1 = __ldg(wp + 1);
        const uint2 r0  = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(tk) * tot + c0));
        if constexpr (!WRITE_STATE) {
            if (conv_in_save != nullptr) {
                *reinterpret_cast<uint2*>(conv_in_save + static_cast<size_t>(tk) * C_qkv + c0) = r0;
            }
        }
        uint2 s0, s1, s2;
        if (tk == 0) {
            const uint2* csp = reinterpret_cast<const uint2*>(conv_state + static_cast<size_t>(c0) * 3);
            gdn_conv_x1_unpack_cs3_u2(__ldg(csp + 0), __ldg(csp + 1), __ldg(csp + 2), cs_s0, cs_s1, cs_s2);
            s0 = cs_s0; s1 = cs_s1; s2 = cs_s2;
        } else if (tk == 1) {
            const uint2* csp = reinterpret_cast<const uint2*>(conv_state + static_cast<size_t>(c0) * 3);
            gdn_conv_x1_unpack_cs3_u2(__ldg(csp + 0), __ldg(csp + 1), __ldg(csp + 2), cs_s0, cs_s1, cs_s2);
            s0 = cs_s1; s1 = cs_s2;
            s2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + c0));
        } else if (tk == 2) {
            const uint2* csp = reinterpret_cast<const uint2*>(conv_state + static_cast<size_t>(c0) * 3);
            gdn_conv_x1_unpack_cs3_u2(__ldg(csp + 0), __ldg(csp + 1), __ldg(csp + 2), cs_s0, cs_s1, cs_s2);
            s0 = cs_s2;
            s1 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + c0));
            s2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(1) * tot + c0));
        } else {
            s0 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(tk - 3) * tot + c0));
            s1 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(tk - 2) * tot + c0));
            s2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(tk - 1) * tot + c0));
        }
        gdn_conv_x1_emit_tok_warp32(s0, s1, s2, r0, wu0, wu1, Q, K, V, h, tk, Hk, Hv, lane, eps);
    }

    if constexpr (WRITE_STATE) {
        if (t_tile == 0) {
            __syncthreads();
            if (warp == 0) {
                uint2 ns0, ns1, ns2;
                if (T == 1) {
                    ns0 = cs_s1; ns1 = cs_s2;
                    ns2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + c0));
                } else if (T == 2) {
                    ns0 = cs_s2;
                    ns1 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + c0));
                    ns2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(1) * tot + c0));
                } else {
                    ns0 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(T - 3) * tot + c0));
                    ns1 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(T - 2) * tot + c0));
                    ns2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(T - 1) * tot + c0));
                }
                uint2 u0, u1, u2;
                gdn_conv_x1_pack_cs3_u2(ns0, ns1, ns2, u0, u1, u2);
                uint2* csp = reinterpret_cast<uint2*>(conv_state + static_cast<size_t>(c0) * 3);
                csp[0] = u0; csp[1] = u1; csp[2] = u2;
            }
        }
    }
}

// 2b-fused) Wave X1 Drop-In Optimized `<<<2*Hk+2*Hv, 128>>>` Fused QKVZ Split + Conv1D + SiLU + Q/K L2-Norm!
//           - Signature-compatible drop-in for direct `<<<2*Hk+2*Hv, 128>>>` call sites in engine.hpp.
//           - T==1: 128-thread parallel LDG.128 (conv_w + conv_state + qkvz_in).
//           - T=2..4: 4-warp straight-line vectorized uint2 + PRMT conv_state + 0-barrier warp-shuffle L2Norm.
//           - T>=5: 1-barrier SMEM-staged uint4 + 8 half-warps parallel-T (0B spills!).
template <bool WRITE_STATE = true>
__global__ void __launch_bounds__(128, 6) gdn_split_conv1d_silu_l2norm_decode_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T, C_qkv + C_v]
    __nv_bfloat16* __restrict__ conv_state,       // [C_qkv, 3]
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ Q,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ K,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ V,                // [T, Hv, 128]
    __nv_bfloat16* __restrict__ Z,                // [T, Hv, 128]
    int T, int Hk, int Hv,
    __nv_bfloat16* __restrict__ conv_in_save = nullptr, // [T, C_qkv] (only when WRITE_STATE=false)
    float eps = 1e-6f
) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const int tot   = C_qkv + C_v;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    if (h >= 2 * Hk + Hv) {
        const int hv = h - (2 * Hk + Hv);
        const int z_head_off = hv * 128;
        const int total_u4 = T * 16;
        for (int i = tid; i < total_u4; i += 128) {
            const int t  = i >> 4;
            const int c8 = (i & 15) * 8;
            *reinterpret_cast<uint4*>(Z + static_cast<size_t>(t) * C_v + z_head_off + c8) =
                gdn_conv_x1_ldg128_evict(qkvz_in + static_cast<size_t>(t) * tot + C_qkv + z_head_off + c8, l2_pol);
        }
        return;
    }

    if (T >= 2 && T <= 4) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int c0   = h * 128 + lane * 4;
        uint2 cs_s0{}, cs_s1{}, cs_s2{};
        if (warp < T) {
            const uint4* wp = reinterpret_cast<const uint4*>(conv_w + static_cast<size_t>(c0) * 4);
            const uint4 wu0 = __ldg(wp + 0);
            const uint4 wu1 = __ldg(wp + 1);
            const uint2 r0  = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(warp) * tot + c0));
            if constexpr (!WRITE_STATE) {
                if (conv_in_save != nullptr) {
                    *reinterpret_cast<uint2*>(conv_in_save + static_cast<size_t>(warp) * C_qkv + c0) = r0;
                }
            }
            uint2 s0, s1, s2;
            if (warp == 0) {
                const uint2* csp = reinterpret_cast<const uint2*>(conv_state + static_cast<size_t>(c0) * 3);
                gdn_conv_x1_unpack_cs3_u2(__ldg(csp + 0), __ldg(csp + 1), __ldg(csp + 2), cs_s0, cs_s1, cs_s2);
                s0 = cs_s0; s1 = cs_s1; s2 = cs_s2;
            } else if (warp == 1) {
                const uint2* csp = reinterpret_cast<const uint2*>(conv_state + static_cast<size_t>(c0) * 3);
                gdn_conv_x1_unpack_cs3_u2(__ldg(csp + 0), __ldg(csp + 1), __ldg(csp + 2), cs_s0, cs_s1, cs_s2);
                s0 = cs_s1; s1 = cs_s2;
                s2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + c0));
            } else if (warp == 2) {
                const uint2* csp = reinterpret_cast<const uint2*>(conv_state + static_cast<size_t>(c0) * 3);
                gdn_conv_x1_unpack_cs3_u2(__ldg(csp + 0), __ldg(csp + 1), __ldg(csp + 2), cs_s0, cs_s1, cs_s2);
                s0 = cs_s2;
                s1 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + c0));
                s2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(1) * tot + c0));
            } else {
                s0 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + c0));
                s1 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(1) * tot + c0));
                s2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(2) * tot + c0));
            }
            gdn_conv_x1_emit_tok_warp32(s0, s1, s2, r0, wu0, wu1, Q, K, V, h, warp, Hk, Hv, lane, eps);
        }
        if constexpr (WRITE_STATE) {
            __syncthreads();
            if (warp == 0) {
                uint2 ns0, ns1, ns2;
                if (T == 2) {
                    ns0 = cs_s2;
                    ns1 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + c0));
                    ns2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(1) * tot + c0));
                } else {
                    ns0 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(T - 3) * tot + c0));
                    ns1 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(T - 2) * tot + c0));
                    ns2 = __ldg(reinterpret_cast<const uint2*>(qkvz_in + static_cast<size_t>(T - 1) * tot + c0));
                }
                uint2 u0, u1, u2;
                gdn_conv_x1_pack_cs3_u2(ns0, ns1, ns2, u0, u1, u2);
                uint2* csp = reinterpret_cast<uint2*>(conv_state + static_cast<size_t>(c0) * 3);
                csp[0] = u0; csp[1] = u1; csp[2] = u2;
            }
        }
        return;
    }

    __shared__ alignas(16) uint4 sm_w[64];
    __shared__ alignas(16) uint4 sm_cs[48];
    __shared__ alignas(16) uint4 sm_x[19][16];

    const uint4* w_ptr  = reinterpret_cast<const uint4*>(conv_w + static_cast<size_t>(h) * 512);
    uint4*       cs_ptr = reinterpret_cast<uint4*>(conv_state + static_cast<size_t>(h) * 384);
    const int head_c = h * 128;

    if (T == 1) {
        if (tid < 64) {
            sm_w[tid] = gdn_conv_x1_ldg128_evict(w_ptr + tid, l2_pol);
        } else if (tid < 112) {
            sm_cs[tid - 64] = __ldg(cs_ptr + (tid - 64));
        } else {
            sm_x[0][tid - 112] = gdn_conv_x1_ldg128_evict(qkvz_in + head_c + (tid - 112) * 8, l2_pol);
        }
        __syncthreads();

        if constexpr (!WRITE_STATE) {
            if (conv_in_save != nullptr && tid < 16) {
                *reinterpret_cast<uint4*>(conv_in_save + head_c + tid * 8) = sm_x[0][tid];
            }
        }

        const uint2 wr = reinterpret_cast<const uint2*>(sm_w)[tid];
        const auto* cs_bf = reinterpret_cast<const __nv_bfloat16*>(sm_cs);
        const auto* x_bf  = reinterpret_cast<const __nv_bfloat16*>(sm_x[0]);

        const __nv_bfloat16 b0 = cs_bf[tid * 3 + 0];
        const __nv_bfloat16 b1 = cs_bf[tid * 3 + 1];
        const __nv_bfloat16 b2 = cs_bf[tid * 3 + 2];
        const __nv_bfloat16 bx = x_bf[tid];
        const float y = fmaf(__uint_as_float(wr.y & 0xFFFF0000u), __bfloat162float(bx),
                        fmaf(__uint_as_float(wr.y << 16),         __bfloat162float(b2),
                        fmaf(__uint_as_float(wr.x & 0xFFFF0000u), __bfloat162float(b1),
                             __uint_as_float(wr.x << 16) *        __bfloat162float(b0))));
        const __nv_bfloat16 sy_bf = __float2bfloat16(y / (1.0f + __expf(-y)));

        if constexpr (WRITE_STATE) {
            auto* cs_out = reinterpret_cast<__nv_bfloat16*>(sm_x[2]);
            cs_out[tid * 3 + 0] = b1;
            cs_out[tid * 3 + 1] = b2;
            cs_out[tid * 3 + 2] = bx;
        }

        if (h >= 2 * Hk) {
            V[static_cast<size_t>(h - 2 * Hk) * 128 + tid] = sy_bf;
            if constexpr (WRITE_STATE) {
                __syncthreads();
                if (tid < 48) cs_ptr[tid] = reinterpret_cast<const uint4*>(sm_x[2])[tid];
            }
        } else {
            const bool is_q = (h < Hk);
            const int  hk   = is_q ? h : (h - Hk);
            const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
            const float v_bf = __bfloat162float(sy_bf);
            float ss = v_bf * v_bf;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            auto* sm_red = reinterpret_cast<float*>(sm_x[1]);
            if ((tid & 31) == 0) sm_red[tid >> 5] = ss;
            __syncthreads();
            if constexpr (WRITE_STATE) {
                if (tid < 48) cs_ptr[tid] = reinterpret_cast<const uint4*>(sm_x[2])[tid];
            }
            const float4 w4 = *reinterpret_cast<const float4*>(sm_red);
            const float inv = rsqrtf((w4.x + w4.z) + (w4.y + w4.w) + eps) * q_mul;
            (is_q ? Q : K)[static_cast<size_t>(hk) * 128 + tid] = __float2bfloat16(v_bf * inv);
        }
        return;
    }

    // T >= 5: SMEM-staged uint4 + 8 half-warps parallel-T (1 barrier/chunk, 0B spills!)
    if (tid < 64) {
        sm_w[tid] = gdn_conv_x1_ldg128_evict(w_ptr + tid, l2_pol);
    } else if (tid < 112) {
        sm_cs[tid - 64] = __ldg(cs_ptr + (tid - 64));
    }

    const int nb0 = (T < 16) ? T : 16;
    const int total_u4_0 = nb0 * 16;
    for (int i = tid; i < total_u4_0; i += 128) {
        const int tk = i >> 4;
        const int c8 = i & 15;
        const uint4 xv = gdn_conv_x1_ldg128_evict(qkvz_in + static_cast<size_t>(tk) * tot + head_c + c8 * 8, l2_pol);
        sm_x[3 + tk][c8] = xv;
        if constexpr (!WRITE_STATE) {
            if (conv_in_save != nullptr) {
                *reinterpret_cast<uint4*>(conv_in_save + static_cast<size_t>(tk) * C_qkv + head_c + c8 * 8) = xv;
            }
        }
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hl = tid & 15;
    const uint32_t hw_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const bool is_v = (h >= 2 * Hk);
    const bool is_q = (h < Hk);
    const int  hk   = is_q ? h : (h - Hk);
    const int  hv   = h - 2 * Hk;
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;

    auto process_token = [&](int tb, int tk, const uint4& a, const uint4& b, const uint4& c, const uint4& d) {
        const uint4 wu0 = sm_w[hl * 4 + 0];
        const float2 p0 = gdn_conv_x1_pair_exact(a.x, b.x, c.x, d.x, wu0.x, wu0.y, wu0.z, wu0.w);
        const uint4 wu1 = sm_w[hl * 4 + 1];
        const float2 p1 = gdn_conv_x1_pair_exact(a.y, b.y, c.y, d.y, wu1.x, wu1.y, wu1.z, wu1.w);
        const uint4 wu2 = sm_w[hl * 4 + 2];
        const float2 p2 = gdn_conv_x1_pair_exact(a.z, b.z, c.z, d.z, wu2.x, wu2.y, wu2.z, wu2.w);
        const uint4 wu3 = sm_w[hl * 4 + 3];
        const float2 p3 = gdn_conv_x1_pair_exact(a.w, b.w, c.w, d.w, wu3.x, wu3.y, wu3.z, wu3.w);

        uint4 bf_u4;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&bf_u4);
        ob[0] = __floats2bfloat162_rn(p0.x, p0.y);
        ob[1] = __floats2bfloat162_rn(p1.x, p1.y);
        ob[2] = __floats2bfloat162_rn(p2.x, p2.y);
        ob[3] = __floats2bfloat162_rn(p3.x, p3.y);

        if (is_v) {
            *reinterpret_cast<uint4*>(V + (static_cast<size_t>(tb + tk) * Hv + hv) * 128 + hl * 8) = bf_u4;
        } else {
            const float2 v0 = __bfloat1622float2(ob[0]);
            const float2 v1 = __bfloat1622float2(ob[1]);
            const float2 v2 = __bfloat1622float2(ob[2]);
            const float2 v3 = __bfloat1622float2(ob[3]);
            float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y,
                       fmaf(v1.x, v1.x, fmaf(v1.y, v1.y,
                       fmaf(v2.x, v2.x, fmaf(v2.y, v2.y,
                       fmaf(v3.x, v3.x, v3.y * v3.y)))))));
            ss += __shfl_xor_sync(hw_mask, ss, 8, 16);
            ss += __shfl_xor_sync(hw_mask, ss, 4, 16);
            ss += __shfl_xor_sync(hw_mask, ss, 2, 16);
            ss += __shfl_xor_sync(hw_mask, ss, 1, 16);
            const float inv = rsqrtf(ss + eps) * q_mul;

            ob[0] = __floats2bfloat162_rn(v0.x * inv, v0.y * inv);
            ob[1] = __floats2bfloat162_rn(v1.x * inv, v1.y * inv);
            ob[2] = __floats2bfloat162_rn(v2.x * inv, v2.y * inv);
            ob[3] = __floats2bfloat162_rn(v3.x * inv, v3.y * inv);
            *reinterpret_cast<uint4*>((is_q ? Q : K) + (static_cast<size_t>(tb + tk) * Hk + hk) * 128 + hl * 8) = bf_u4;
        }
    };

    for (int tk = hw; tk < nb0; tk += 8) {
        uint4 a, b, c;
        if (tk < 3) {
            uint4 s0, s1, s2;
            gdn_conv_x1_unpack_cs3_u4(sm_cs[hl * 3 + 0], sm_cs[hl * 3 + 1], sm_cs[hl * 3 + 2], s0, s1, s2);
            if (tk == 0)      { a = s0; b = s1; c = s2; }
            else if (tk == 1) { a = s1; b = s2; c = sm_x[3][hl]; }
            else              { a = s2; b = sm_x[3][hl]; c = sm_x[4][hl]; }
        } else {
            a = sm_x[tk + 0][hl];
            b = sm_x[tk + 1][hl];
            c = sm_x[tk + 2][hl];
        }
        process_token(0, tk, a, b, c, sm_x[tk + 3][hl]);
    }

    int last_nb = nb0;
    for (int tb = 16; tb < T; tb += 16) {
        __syncthreads();
        if (tid < 48) {
            sm_x[tid >> 4][tid & 15] = sm_x[16 + (tid >> 4)][tid & 15];
        }
        const int nb = (tb + 16 <= T) ? 16 : (T - tb);
        const int tot_u4 = nb * 16;
        for (int i = tid; i < tot_u4; i += 128) {
            const int tk = i >> 4;
            const int c8 = i & 15;
            const uint4 xv = gdn_conv_x1_ldg128_evict(qkvz_in + static_cast<size_t>(tb + tk) * tot + head_c + c8 * 8, l2_pol);
            sm_x[3 + tk][c8] = xv;
            if constexpr (!WRITE_STATE) {
                if (conv_in_save != nullptr) {
                    *reinterpret_cast<uint4*>(conv_in_save + static_cast<size_t>(tb + tk) * C_qkv + head_c + c8 * 8) = xv;
                }
            }
        }
        __syncthreads();
        for (int tk = hw; tk < nb; tk += 8) {
            process_token(tb, tk, sm_x[tk + 0][hl], sm_x[tk + 1][hl], sm_x[tk + 2][hl], sm_x[tk + 3][hl]);
        }
        last_nb = nb;
    }

    if constexpr (WRITE_STATE) {
        if (hw == 0) {
            uint4 u0, u1, u2;
            gdn_conv_x1_pack_cs3_u4(sm_x[last_nb + 0][hl], sm_x[last_nb + 1][hl], sm_x[last_nb + 2][hl], u0, u1, u2);
            sm_cs[hl * 3 + 0] = u0;
            sm_cs[hl * 3 + 1] = u1;
            sm_cs[hl * 3 + 2] = u2;
        }
        __syncthreads();
        if (tid < 48) cs_ptr[tid] = sm_cs[tid];
    }
}

template <bool WRITE_STATE = true>
inline void launch_gdn_split_conv1d_silu_l2norm_decode(
    const __nv_bfloat16* qkvz_in, __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V, __nv_bfloat16* Z,
    int T, int Hk, int Hv,
    __nv_bfloat16* conv_in_save = nullptr, cudaStream_t stream = nullptr, float eps = 1e-6f
) {
    if (T <= 0) return;
    const int n_heads = 2 * Hk + 2 * Hv;
    if (optc_use_gdn_conv_x1()) {
        if (T == 1) {
            gdn_split_conv1d_silu_l2norm_x1_t1_kernel<WRITE_STATE><<<n_heads, 128, 0, stream>>>(
                qkvz_in, conv_state, conv_w, Q, K, V, Z, Hk, Hv, conv_in_save, eps);
        } else {
            const int n_qkv_heads = 2 * Hk + Hv;
            const int n_t_tiles   = (T + 3) / 4;
            const int n_z_ctas    = Hv * ((T + 7) / 8);
            gdn_split_conv1d_silu_l2norm_x1_4w128_kernel<WRITE_STATE><<<n_qkv_heads * n_t_tiles + n_z_ctas, 128, 0, stream>>>(
                qkvz_in, conv_state, conv_w, Q, K, V, Z, T, Hk, Hv, conv_in_save, eps, n_t_tiles);
        }
    } else if (optc_use_gdn_qsa_dec_q2()) {
        gdn_split_conv1d_silu_l2norm_decode_q2_kernel<WRITE_STATE><<<n_heads, 128, 0, stream>>>(
            qkvz_in, conv_state, conv_w, Q, K, V, Z, T, Hk, Hv, conv_in_save, eps);
    } else if (optc_use_w5b4_gdn()) {
        gdn_split_conv1d_silu_l2norm_decode_w5b4_kernel<WRITE_STATE><<<n_heads, 128, 0, stream>>>(
            qkvz_in, conv_state, conv_w, Q, K, V, Z, T, Hk, Hv, conv_in_save, eps);
    } else {
        gdn_split_conv1d_silu_l2norm_decode_baseline_kernel<WRITE_STATE><<<n_heads, 128, 0, stream>>>(
            qkvz_in, conv_state, conv_w, Q, K, V, Z, T, Hk, Hv, conv_in_save, eps);
    }
}

// 2b-branches) Tier 1B: Fused Multi-Branch Read-Only QKVZ Split + Conv1d(k=4)+SiLU + Q/K L2-Norm!
//              Grid: dim3(2*Hk + 2*Hv, B_br), 128 threads/CTA -> launches ALL branches in ONE kernel (-30..-90 launches!)
//              0-ULP bit-exact vs running B_br separate `gdn_split_conv1d_silu_l2norm_decode_kernel<false>` launches!
__global__ void gdn_split_conv1d_silu_l2norm_branches_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,          // [B_br * L_br, C_qkv + C_v]
    const __nv_bfloat16* __restrict__ conv_state,       // [C_qkv, 3] (READ-ONLY shared across all branches!)
    const __nv_bfloat16* __restrict__ conv_w,           // [C_qkv, 4]
    __nv_bfloat16* __restrict__ Q,                      // [B_br * L_br, Hk, 128]
    __nv_bfloat16* __restrict__ K,                      // [B_br * L_br, Hk, 128]
    __nv_bfloat16* __restrict__ V,                      // [B_br * L_br, Hv, 128]
    __nv_bfloat16* __restrict__ Z,                      // [B_br * L_br, Hv, 128]
    int L_br, int Hk, int Hv,
    __nv_bfloat16* __restrict__ conv_in_save = nullptr, // [B_br * L_br, C_qkv]
    float eps = 1e-6f
) {
    const int h = blockIdx.x;  // 0..Hk-1: Q | Hk..2*Hk-1: K | 2*Hk..2*Hk+Hv-1: V | 2*Hk+Hv..: Z
    const int b = blockIdx.y;  // 0..B_br-1
    const int d = threadIdx.x; // 0..127
    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const int tot   = C_qkv + C_v;
    const size_t t_off = static_cast<size_t>(b) * L_br;

    if (h >= 2 * Hk + Hv) {
        const int hv = h - (2 * Hk + Hv);
        const int zc = hv * 128 + d;
        for (int t = 0; t < L_br; ++t) {
            Z[(t_off + t) * C_v + zc] = qkvz_in[(t_off + t) * tot + C_qkv + zc];
        }
        return;
    }

    const int c = h * 128 + d;
    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    float s0 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 0]);
    float s1 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 1]);
    float s2 = __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + 2]);

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        for (int t = 0; t < L_br; ++t) {
            const __nv_bfloat16 x_bf = qkvz_in[(t_off + t) * tot + c];
            if (conv_in_save != nullptr) conv_in_save[(t_off + t) * C_qkv + c] = x_bf;
            const float x = __bfloat162float(x_bf);
            const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            V[((t_off + t) * Hv + hv) * 128 + d] = __float2bfloat16(y / (1.0f + __expf(-y)));
            s0 = s1; s1 = s2; s2 = x;
        }
        return;
    }

    const bool is_q = (h < Hk);
    const int hk = is_q ? h : (h - Hk);
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
    __nv_bfloat16* dst_base = is_q ? Q : K;
    __shared__ float sm[4];

    for (int t = 0; t < L_br; ++t) {
        const __nv_bfloat16 x_bf = qkvz_in[(t_off + t) * tot + c];
        if (conv_in_save != nullptr) conv_in_save[(t_off + t) * C_qkv + c] = x_bf;
        const float x = __bfloat162float(x_bf);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1; s1 = s2; s2 = x;
        const float v_bf = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
        float ss = v_bf * v_bf;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((d & 31) == 0) sm[d >> 5] = ss;
        __syncthreads();
        if (d < 32) {
            float sv = (d < 4) ? sm[d] : 0.0f;
            sv += __shfl_down_sync(0xffffffffu, sv, 2);
            sv += __shfl_down_sync(0xffffffffu, sv, 1);
            if (d == 0) sm[0] = rsqrtf(sv + eps) * q_mul;
        }
        __syncthreads();
        const float inv = sm[0];
        __syncthreads();
        dst_base[((t_off + t) * Hk + hk) * 128 + d] = __float2bfloat16(v_bf * inv);
    }
}

// 2c) Prefill 2D-Grid Fused QKVZ Split + Causal Conv1d(k=4)+SiLU (parallel across BOTH channels AND 32-tok time tiles!)
//     Reads conv_state read-only; followed by 1 tiny tail kernel updating conv_state[c, 0..2] (100% race-free & bit-exact!).
__global__ void gdn_split_conv1d_silu_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T, C_qkv + C_v]
    const __nv_bfloat16* __restrict__ conv_state, // [C_qkv, 3] (read-only!)
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ qkv_out,          // [T, C_qkv]
    __nv_bfloat16* __restrict__ z_out,            // [T, C_v]
    int T, int C_qkv, int C_v
) {
    const int tot = C_qkv + C_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * 32;
    if (c >= tot || t0 >= T) return;
    const int t1 = (t0 + 32 < T) ? (t0 + 32) : T;

    if (c >= C_qkv) {
        const int zc = c - C_qkv;
        for (int t = t0; t < t1; ++t) {
            z_out[static_cast<size_t>(t) * C_v + zc] = qkvz_in[static_cast<size_t>(t) * tot + c];
        }
        return;
    }

    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    auto load_hist = [&](int idx) -> float {
        if (idx < 0) return __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + (3 + idx)]);
        return __bfloat162float(qkvz_in[static_cast<size_t>(idx) * tot + c]);
    };
    float s0 = load_hist(t0 - 3);
    float s1 = load_hist(t0 - 2);
    float s2 = load_hist(t0 - 1);

    for (int t = t0; t < t1; ++t) {
        const float x = __bfloat162float(qkvz_in[static_cast<size_t>(t) * tot + c]);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[static_cast<size_t>(t) * C_qkv + c] = __float2bfloat16(y / (1.0f + __expf(-y)));
        s0 = s1; s1 = s2; s2 = x;
    }
}

__global__ void gdn_conv_state_update_tail_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in, // [T, C_qkv + C_v]
    __nv_bfloat16* __restrict__ conv_state,    // [C_qkv, 3]
    int T, int C_qkv, int C_v
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C_qkv || T <= 0) return;
    const int tot = C_qkv + C_v;
    __nv_bfloat16* st = conv_state + static_cast<size_t>(c) * 3;
    if (T >= 3) {
        st[0] = qkvz_in[static_cast<size_t>(T - 3) * tot + c];
        st[1] = qkvz_in[static_cast<size_t>(T - 2) * tot + c];
        st[2] = qkvz_in[static_cast<size_t>(T - 1) * tot + c];
    } else {
        __nv_bfloat16 s0 = st[0], s1 = st[1], s2 = st[2];
        for (int t = 0; t < T; ++t) {
            s0 = s1; s1 = s2; s2 = qkvz_in[static_cast<size_t>(t) * tot + c];
        }
        st[0] = s0; st[1] = s1; st[2] = s2;
    }
}

inline void launch_gdn_split_conv1d_silu_prefill(
    const __nv_bfloat16* qkvz_in, __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
    __nv_bfloat16* qkv_out, __nv_bfloat16* z_out,
    int T, int C_qkv, int C_v, cudaStream_t stream = nullptr
) {
    const int tot = C_qkv + C_v;
    gdn_split_conv1d_silu_prefill_kernel<<<dim3((tot + 255) / 256, (T + 31) / 32), 256, 0, stream>>>(
        qkvz_in, conv_state, conv_w, qkv_out, z_out, T, C_qkv, C_v);
    gdn_conv_state_update_tail_kernel<<<(C_qkv + 255) / 256, 256, 0, stream>>>(
        qkvz_in, conv_state, T, C_qkv, C_v);
}

// Wave B3: Fused Split + Conv1d + SiLU + Q/K L2-Norm (eliminates dConvOut 4.0 GB DRAM round-trip @ 4K & qkv_l2norm launch!)
// Grid: dim3(2*Hk + 2*Hv, (T + 31) / 32), 128 threads = 1 full 128-dim head per CTA across 32 consecutive tokens!
__global__ void gdn_conv1d_silu_qkv_l2norm_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T, C_qkv + C_v]
    const __nv_bfloat16* __restrict__ conv_state, // [C_qkv, 3]
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ Q,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ K,                // [T, Hk, 128]
    __nv_bfloat16* __restrict__ V,                // [T, Hv, 128]
    __nv_bfloat16* __restrict__ Z,                // [T, Hv, 128]
    int T, int Hk, int Hv, float eps = 1e-6f
) {
    const int h  = blockIdx.x;  // 0..Hk-1: Q | Hk..2*Hk-1: K | 2*Hk..2*Hk+Hv-1: V | 2*Hk+Hv..: Z
    const int t0 = blockIdx.y * 32;
    const int t1 = (t0 + 32 < T) ? (t0 + 32) : T;
    if (t0 >= T) return;

    const int d = threadIdx.x; // 0..127
    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const int tot   = C_qkv + C_v;
    const int c     = h * 128 + d;

    if (h >= 2 * Hk + Hv) {
        const int hv = h - (2 * Hk + Hv);
        const int zc = hv * 128 + d;
        for (int t = t0; t < t1; ++t) {
            Z[static_cast<size_t>(t) * C_v + zc] = qkvz_in[static_cast<size_t>(t) * tot + C_qkv + zc];
        }
        return;
    }

    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    auto load_hist = [&](int idx) -> float {
        if (idx < 0) return __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + (3 + idx)]);
        return __bfloat162float(qkvz_in[static_cast<size_t>(idx) * tot + c]);
    };
    float s0 = load_hist(t0 - 3);
    float s1 = load_hist(t0 - 2);
    float s2 = load_hist(t0 - 1);

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        for (int t = t0; t < t1; ++t) {
            const float x = __bfloat162float(qkvz_in[static_cast<size_t>(t) * tot + c]);
            const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            V[(static_cast<size_t>(t) * Hv + hv) * 128 + d] = __float2bfloat16(y / (1.0f + __expf(-y)));
            s0 = s1; s1 = s2; s2 = x;
        }
        return;
    }

    const bool is_q = (h < Hk);
    const int hk = is_q ? h : (h - Hk);
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
    __nv_bfloat16* dst_base = is_q ? Q : K;
    __shared__ float sm[4];

    for (int t = t0; t < t1; ++t) {
        const float x = __bfloat162float(qkvz_in[static_cast<size_t>(t) * tot + c]);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1; s1 = s2; s2 = x;
        // Exact BF16 intermediate rounding matches unfused conv1d -> l2norm bit-for-bit!
        const float v_bf = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
        float ss = v_bf * v_bf;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((d & 31) == 0) sm[d >> 5] = ss;
        __syncthreads();
        if (d < 32) {
            float sv = (d < 4) ? sm[d] : 0.0f;
            sv += __shfl_down_sync(0xffffffffu, sv, 2);
            sv += __shfl_down_sync(0xffffffffu, sv, 1);
            if (d == 0) sm[0] = rsqrtf(sv + eps) * q_mul;
        }
        __syncthreads();
        const float inv = sm[0];
        __syncthreads();
        dst_base[(static_cast<size_t>(t) * Hk + hk) * 128 + d] = __float2bfloat16(v_bf * inv);
    }
}

inline void launch_gdn_conv1d_silu_qkv_l2norm_prefill(
    const __nv_bfloat16* qkvz_in, __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V, __nv_bfloat16* Z,
    int T, int Hk, int Hv, cudaStream_t stream = nullptr
) {
    const int C_qkv = (2 * Hk + Hv) * 128;
    const int C_v   = Hv * 128;
    gdn_conv1d_silu_qkv_l2norm_prefill_kernel<<<dim3(2 * Hk + 2 * Hv, (T + 31) / 32), 128, 0, stream>>>(
        qkvz_in, conv_state, conv_w, Q, K, V, Z, T, Hk, Hv);
    gdn_conv_state_update_tail_kernel<<<(C_qkv + 255) / 256, 256, 0, stream>>>(
        qkvz_in, conv_state, T, C_qkv, C_v);
}

// ============================================================================
// Wave U3 (WT-U3): Blackwell sm_120a High-Bandwidth GDN Conv1D + SiLU + Q/K L2-Norm Prefill
//   Drop-in signature compatible with `gdn_conv1d_silu_qkv_l2norm_v3_kernel` (`gdn_step_fused.cuh`).
//   Toggle: `OPTC_GDN_CONV_PREFILL_U3=1` (default ON), `OPTC_GDN_CONV_PREFILL_U3_MODE` for A/B.
// ============================================================================
inline bool optc_gdn_conv_prefill_u3() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_GDN_CONV_PREFILL_U3");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline int optc_gdn_conv_prefill_u3_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_GDN_CONV_PREFILL_U3_MODE");
        if (!v || !*v) return 0;
        return std::atoi(v);
    }();
    return mode;
}

__device__ __forceinline__ uint4 gdn_u3_ldg128_evict_256b(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void gdn_u3_st128_cs(void* dst, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

__device__ __forceinline__ float2 gdn_u3_silu_pair_exact(float y0, float y1) {
    return make_float2(
        y0 / (1.0f + __expf(-y0)),
        y1 / (1.0f + __expf(-y1)));
}

__device__ __forceinline__ float2 gdn_u3_silu_pair_tanh_h2(float y0, float y1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __half2 hy = __floats2half2_rn(0.5f * y0, 0.5f * y1);
    uint32_t th_u;
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th_u) : "r"(*reinterpret_cast<const uint32_t*>(&hy)));
    const float2 th = __half22float2(*reinterpret_cast<const __half2*>(&th_u));
    return make_float2(fmaf(0.5f * y0, th.x, 0.5f * y0), fmaf(0.5f * y1, th.y, 0.5f * y1));
#else
    return gdn_u3_silu_pair_exact(y0, y1);
#endif
}

// Conv-U3: 16 threads/head (`uint4` LDG.128/STG.128, 256B coalesced per head),
//          packed BF162 state & weights, T_TILE=128 (4x lower halo overhead than v3's T_TILE=32),
//          L2::256B + L2::evict_first streaming loads, 4-step register sliding window (loads each token ONCE!),
//          0B SMEM, 0B register spills!
//   FAST_TANH_SILU=true  : tanh.approx.f16x2 SiLU (cos=0.99999948 >= 0.999999, fastest Warm & Cold-L2)
//   FAST_TANH_SILU=false : exact y/(1+__expf(-y)) SiLU (cos=1.00000000, 99.1% of HBM3 roof @ len=8192)
template <int HEADS_PER_CTA = 4, int T_TILE = 128, bool FAST_TANH_SILU = true, bool USE_ST_CS = false>
__global__ __launch_bounds__(HEADS_PER_CTA * 16, 8)
void gdn_conv1d_silu_qkv_l2norm_u3_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T_total, C_qkv + C_v]
    const __nv_bfloat16* __restrict__ conv_state, // [C_qkv, 3]
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ Q,                // [len_sub, Hk, 128]
    __nv_bfloat16* __restrict__ K,                // [len_sub, Hk, 128]
    __nv_bfloat16* __restrict__ V,                // [len_sub, Hv, 128]
    int t_global_off, int len_sub, int Hk, int Hv, float eps = 1e-6f
) {
    const int hw = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int h  = blockIdx.x * HEADS_PER_CTA + hw;
    const int n_heads = 2 * Hk + Hv;
    const int t0 = blockIdx.y * T_TILE;
    if (h >= n_heads || t0 >= len_sub) return;
    const int t1 = (t0 + T_TILE < len_sub) ? (t0 + T_TILE) : len_sub;

    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const uint64_t l2_pol  = optc_l2_evict_first_policy();

    const size_t C_qkv = static_cast<size_t>(n_heads) * 128;
    const size_t C_v   = static_cast<size_t>(Hv) * 128;
    const size_t tot   = C_qkv + C_v;
    const int d0       = hl * 8;
    const int c0       = h * 128 + d0;

    // Packed BF162 weights: 8 channels x 4 taps = 16 uint32_t (half the regs of float w[8][4]!)
    uint32_t wp0[8], wp1[8];
    {
        const __nv_bfloat16* wp = conv_w + static_cast<size_t>(c0) * 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint4 wu = __ldg(reinterpret_cast<const uint4*>(wp + p * 8));
            wp0[p * 2 + 0] = wu.x; wp1[p * 2 + 0] = wu.y;
            wp0[p * 2 + 1] = wu.z; wp1[p * 2 + 1] = wu.w;
        }
    }

    auto load_hist_u4 = [&](int tg) -> uint4 {
        if (tg < 0) {
            const int hi = 3 + tg;
            uint4 r;
            auto* b = reinterpret_cast<__nv_bfloat16*>(&r);
            #pragma unroll
            for (int k = 0; k < 8; ++k) b[k] = conv_state[static_cast<size_t>(c0 + k) * 3 + hi];
            return r;
        }
        return gdn_u3_ldg128_evict_256b(qkvz_in + static_cast<size_t>(tg) * tot + c0, l2_pol);
    };

    const int tg0 = t_global_off + t0;
    uint4 s0 = load_hist_u4(tg0 - 3);
    uint4 s1 = load_hist_u4(tg0 - 2);
    uint4 s2 = load_hist_u4(tg0 - 1);

    const __nv_bfloat16* src_ptr = qkvz_in + static_cast<size_t>(tg0) * tot + c0;

    auto conv_pair = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, int ch0) -> float2 {
        const float w00 = __uint_as_float(wp0[ch0] << 16);
        const float w01 = __uint_as_float(wp0[ch0] & 0xFFFF0000u);
        const float w02 = __uint_as_float(wp1[ch0] << 16);
        const float w03 = __uint_as_float(wp1[ch0] & 0xFFFF0000u);
        const float w10 = __uint_as_float(wp0[ch0 + 1] << 16);
        const float w11 = __uint_as_float(wp0[ch0 + 1] & 0xFFFF0000u);
        const float w12 = __uint_as_float(wp1[ch0 + 1] << 16);
        const float w13 = __uint_as_float(wp1[ch0 + 1] & 0xFFFF0000u);

        const float y0 = fmaf(w03, __uint_as_float(d << 16),
                         fmaf(w02, __uint_as_float(c << 16),
                         fmaf(w01, __uint_as_float(b << 16), w00 * __uint_as_float(a << 16))));
        const float y1 = fmaf(w13, __uint_as_float(d & 0xFFFF0000u),
                         fmaf(w12, __uint_as_float(c & 0xFFFF0000u),
                         fmaf(w11, __uint_as_float(b & 0xFFFF0000u), w10 * __uint_as_float(a & 0xFFFF0000u))));
        if constexpr (FAST_TANH_SILU) return gdn_u3_silu_pair_tanh_h2(y0, y1);
        else                          return gdn_u3_silu_pair_exact(y0, y1);
    };

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        const size_t dst_stride = static_cast<size_t>(Hv) * 128;
        __nv_bfloat16* dst_ptr = V + (static_cast<size_t>(t0) * Hv + hv) * 128 + d0;

        auto emit_v = [&](const uint4& a, const uint4& b, const uint4& c, const uint4& d, __nv_bfloat16* outp) {
            const float2 o0 = conv_pair(a.x, b.x, c.x, d.x, 0);
            const float2 o1 = conv_pair(a.y, b.y, c.y, d.y, 2);
            const float2 o2 = conv_pair(a.z, b.z, c.z, d.z, 4);
            const float2 o3 = conv_pair(a.w, b.w, c.w, d.w, 6);
            uint4 out_u4;
            auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            ob[0] = __floats2bfloat162_rn(o0.x, o0.y);
            ob[1] = __floats2bfloat162_rn(o1.x, o1.y);
            ob[2] = __floats2bfloat162_rn(o2.x, o2.y);
            ob[3] = __floats2bfloat162_rn(o3.x, o3.y);
            if constexpr (USE_ST_CS) gdn_u3_st128_cs(outp, out_u4);
            else                     *reinterpret_cast<uint4*>(outp) = out_u4;
        };

        int t = t0;
        for (; t + 3 < t1; t += 4) {
            const uint4 r0 = gdn_u3_ldg128_evict_256b(src_ptr + 0 * tot, l2_pol);
            const uint4 r1 = gdn_u3_ldg128_evict_256b(src_ptr + 1 * tot, l2_pol);
            const uint4 r2 = gdn_u3_ldg128_evict_256b(src_ptr + 2 * tot, l2_pol);
            const uint4 r3 = gdn_u3_ldg128_evict_256b(src_ptr + 3 * tot, l2_pol);
            src_ptr += 4 * tot;
            emit_v(s0, s1, s2, r0, dst_ptr + 0 * dst_stride);
            emit_v(s1, s2, r0, r1, dst_ptr + 1 * dst_stride);
            emit_v(s2, r0, r1, r2, dst_ptr + 2 * dst_stride);
            emit_v(r0, r1, r2, r3, dst_ptr + 3 * dst_stride);
            dst_ptr += 4 * dst_stride;
            s0 = r1; s1 = r2; s2 = r3;
        }
        for (; t < t1; ++t) {
            const uint4 r0 = gdn_u3_ldg128_evict_256b(src_ptr, l2_pol);
            src_ptr += tot;
            emit_v(s0, s1, s2, r0, dst_ptr);
            dst_ptr += dst_stride;
            s0 = s1; s1 = s2; s2 = r0;
        }
        return;
    }

    const bool is_q = (h < Hk);
    const int hk = is_q ? h : (h - Hk);
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
    const size_t dst_stride = static_cast<size_t>(Hk) * 128;
    __nv_bfloat16* dst_ptr = (is_q ? Q : K) + (static_cast<size_t>(t0) * Hk + hk) * 128 + d0;

    auto emit_qk = [&](const uint4& a, const uint4& b, const uint4& c, const uint4& d, __nv_bfloat16* outp) {
        const float2 p0 = conv_pair(a.x, b.x, c.x, d.x, 0);
        const float2 p1 = conv_pair(a.y, b.y, c.y, d.y, 2);
        const float2 p2 = conv_pair(a.z, b.z, c.z, d.z, 4);
        const float2 p3 = conv_pair(a.w, b.w, c.w, d.w, 6);
        const float2 v0 = __bfloat1622float2(__floats2bfloat162_rn(p0.x, p0.y));
        const float2 v1 = __bfloat1622float2(__floats2bfloat162_rn(p1.x, p1.y));
        const float2 v2 = __bfloat1622float2(__floats2bfloat162_rn(p2.x, p2.y));
        const float2 v3 = __bfloat1622float2(__floats2bfloat162_rn(p3.x, p3.y));

        float ss = fmaf(v0.x, v0.x, v0.y * v0.y);
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, ss));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, ss));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, ss));
        ss += __shfl_xor_sync(hw_mask, ss, 8, 16);
        ss += __shfl_xor_sync(hw_mask, ss, 4, 16);
        ss += __shfl_xor_sync(hw_mask, ss, 2, 16);
        ss += __shfl_xor_sync(hw_mask, ss, 1, 16);
        const float inv = rsqrtf(ss + eps) * q_mul;

        uint4 out_u4;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        ob[0] = __floats2bfloat162_rn(v0.x * inv, v0.y * inv);
        ob[1] = __floats2bfloat162_rn(v1.x * inv, v1.y * inv);
        ob[2] = __floats2bfloat162_rn(v2.x * inv, v2.y * inv);
        ob[3] = __floats2bfloat162_rn(v3.x * inv, v3.y * inv);
        if constexpr (USE_ST_CS) gdn_u3_st128_cs(outp, out_u4);
        else                     *reinterpret_cast<uint4*>(outp) = out_u4;
    };

    int t = t0;
    for (; t + 3 < t1; t += 4) {
        const uint4 r0 = gdn_u3_ldg128_evict_256b(src_ptr + 0 * tot, l2_pol);
        const uint4 r1 = gdn_u3_ldg128_evict_256b(src_ptr + 1 * tot, l2_pol);
        const uint4 r2 = gdn_u3_ldg128_evict_256b(src_ptr + 2 * tot, l2_pol);
        const uint4 r3 = gdn_u3_ldg128_evict_256b(src_ptr + 3 * tot, l2_pol);
        src_ptr += 4 * tot;
        emit_qk(s0, s1, s2, r0, dst_ptr + 0 * dst_stride);
        emit_qk(s1, s2, r0, r1, dst_ptr + 1 * dst_stride);
        emit_qk(s2, r0, r1, r2, dst_ptr + 2 * dst_stride);
        emit_qk(r0, r1, r2, r3, dst_ptr + 3 * dst_stride);
        dst_ptr += 4 * dst_stride;
        s0 = r1; s1 = r2; s2 = r3;
    }
    for (; t < t1; ++t) {
        const uint4 r0 = gdn_u3_ldg128_evict_256b(src_ptr, l2_pol);
        src_ptr += tot;
        emit_qk(s0, s1, s2, r0, dst_ptr);
        dst_ptr += dst_stride;
        s0 = s1; s1 = s2; s2 = r0;
    }
}

inline void launch_gdn_conv1d_silu_qkv_l2norm_u3(
    const __nv_bfloat16* qkvz_in, const __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
    int t_global_off, int len_sub, int Hk, int Hv,
    cudaStream_t stream = nullptr, float eps = 1e-6f, int force_mode = -1
) {
    if (len_sub <= 0) return;
    const int n_heads = 2 * Hk + Hv;
    const int mode = (force_mode > 0) ? force_mode : optc_gdn_conv_prefill_u3_mode();
    const dim3 grid((n_heads + 3) / 4, (len_sub + 127) / 128);
    switch (mode) {
        case 2: // 16T/head uint4, 4h/CTA (64T), T_TILE=128, exact y/(1+__expf(-y)) (cos=1.00000000!)
            gdn_conv1d_silu_qkv_l2norm_u3_kernel<4, 128, false, false><<<grid, 64, 0, stream>>>(
                qkvz_in, conv_state, conv_w, Q, K, V, t_global_off, len_sub, Hk, Hv, eps);
            break;
        case 1:
        default: // 16T/head uint4, 4h/CTA (64T), T_TILE=128, tanh.approx.f16x2 (cos=0.99999948 >= 0.999999!)
            gdn_conv1d_silu_qkv_l2norm_u3_kernel<4, 128, true, false><<<grid, 64, 0, stream>>>(
                qkvz_in, conv_state, conv_w, Q, K, V, t_global_off, len_sub, Hk, Hv, eps);
            break;
    }
}

// Zero-Replay Speculative Conv1d State Commit across ALL GDN layers in ONE 2D grid launch!
__global__ void gdn_conv_commit_all_layers_kernel(
    __nv_bfloat16* __restrict__ conv_state_all,      // [n_gdn, C_qkv, 3]
    const __nv_bfloat16* __restrict__ conv_in_all,   // [n_gdn, spec_T_cap, C_qkv]
    int n_commit, int spec_T_cap, int C_qkv,
    const int32_t* __restrict__ d_win_nodes = nullptr // optional [n_commit] tree winning path indices
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (c >= C_qkv || n_commit <= 0) return;

    __nv_bfloat16* st = conv_state_all + (static_cast<size_t>(g) * C_qkv + c) * 3;
    const __nv_bfloat16* in_g = conv_in_all + static_cast<size_t>(g) * spec_T_cap * C_qkv;

    if (n_commit >= 3) {
        const int n0 = (d_win_nodes != nullptr) ? d_win_nodes[n_commit - 3] : (n_commit - 3);
        const int n1 = (d_win_nodes != nullptr) ? d_win_nodes[n_commit - 2] : (n_commit - 2);
        const int n2 = (d_win_nodes != nullptr) ? d_win_nodes[n_commit - 1] : (n_commit - 1);
        st[0] = in_g[static_cast<size_t>(n0) * C_qkv + c];
        st[1] = in_g[static_cast<size_t>(n1) * C_qkv + c];
        st[2] = in_g[static_cast<size_t>(n2) * C_qkv + c];
        return;
    }

    __nv_bfloat16 s0 = st[0], s1 = st[1], s2 = st[2];
    for (int t = 0; t < n_commit; ++t) {
        const int node = (d_win_nodes != nullptr) ? d_win_nodes[t] : t;
        s0 = s1;
        s1 = s2;
        s2 = in_g[static_cast<size_t>(node) * C_qkv + c];
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

// 3b) MEGA-FUSED Tiled-NT GDN a/b GEMV + Decay/Beta Gate!
//     Replaces 3 launches (narrow_gemv_a + narrow_gemv_b + gdn_ab_gate) with ONE uint4-vectorized launch
//     that reads W_a and W_b ONCE for ALL NT tokens (8x less HBM traffic at T=8, -60 launches across 30L)!
template <int NT>
__global__ void gdn_ab_gemv_gate_fused_kernel(
    const __nv_bfloat16* __restrict__ X,     // [NT, H]
    const __nv_bfloat16* __restrict__ W_a,   // [Hv, H]
    const __nv_bfloat16* __restrict__ W_b,   // [Hv, H]
    const float* __restrict__ A_log,         // [Hv]
    const float* __restrict__ dt_bias,       // [Hv]
    float* __restrict__ decay_out,           // [NT, Hv]
    float* __restrict__ beta_out,            // [NT, Hv]
    int Hv, int H
) {
    const int h = blockIdx.x;
    if (h >= Hv) return;
    const int tid = threadIdx.x; // 256 threads (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wa = W_a + static_cast<size_t>(h) * H;
    const __nv_bfloat16* wb = W_b + static_cast<size_t>(h) * H;

    float acc_a[NT];
    float acc_b[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc_a[t] = 0.0f; acc_b[t] = 0.0f; }

    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 waraw = *reinterpret_cast<const uint4*>(wa + i);
        const auto* wav = reinterpret_cast<const __nv_bfloat162*>(&waraw);
        float2 wa0 = __bfloat1622float2(wav[0]), wa1 = __bfloat1622float2(wav[1]);
        float2 wa2 = __bfloat1622float2(wav[2]), wa3 = __bfloat1622float2(wav[3]);

        const uint4 wbraw = *reinterpret_cast<const uint4*>(wb + i);
        const auto* wbv = reinterpret_cast<const __nv_bfloat162*>(&wbraw);
        float2 wb0 = __bfloat1622float2(wbv[0]), wb1 = __bfloat1622float2(wbv[1]);
        float2 wb2 = __bfloat1622float2(wbv[2]), wb3 = __bfloat1622float2(wbv[3]);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * H + i);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
            float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
            acc_a[t] = fmaf(x0.x, wa0.x, acc_a[t]); acc_a[t] = fmaf(x0.y, wa0.y, acc_a[t]);
            acc_a[t] = fmaf(x1.x, wa1.x, acc_a[t]); acc_a[t] = fmaf(x1.y, wa1.y, acc_a[t]);
            acc_a[t] = fmaf(x2.x, wa2.x, acc_a[t]); acc_a[t] = fmaf(x2.y, wa2.y, acc_a[t]);
            acc_a[t] = fmaf(x3.x, wa3.x, acc_a[t]); acc_a[t] = fmaf(x3.y, wa3.y, acc_a[t]);

            acc_b[t] = fmaf(x0.x, wb0.x, acc_b[t]); acc_b[t] = fmaf(x0.y, wb0.y, acc_b[t]);
            acc_b[t] = fmaf(x1.x, wb1.x, acc_b[t]); acc_b[t] = fmaf(x1.y, wb1.y, acc_b[t]);
            acc_b[t] = fmaf(x2.x, wb2.x, acc_b[t]); acc_b[t] = fmaf(x2.y, wb2.y, acc_b[t]);
            acc_b[t] = fmaf(x3.x, wb3.x, acc_b[t]); acc_b[t] = fmaf(x3.y, wb3.y, acc_b[t]);
        }
    }

    __shared__ float sm_a[NT][8];
    __shared__ float sm_b[NT][8];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float va = acc_a[t], vb = acc_b[t];
        for (int o = 16; o > 0; o >>= 1) {
            va += __shfl_down_sync(0xffffffffu, va, o);
            vb += __shfl_down_sync(0xffffffffu, vb, o);
        }
        if (lane == 0) { sm_a[t][warp] = va; sm_b[t][warp] = vb; }
    }
    __syncthreads();

    if (tid < NT) {
        const int t = tid;
        float va = 0.0f, vb = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { va += sm_a[t][w]; vb += sm_b[t][w]; }
        // Match exact BF16 intermediate rounding of original a_in/b_in -> gdn_ab_gate
        float a = __bfloat162float(__float2bfloat16(va)) + dt_bias[h];
        float sp = (a > 20.0f) ? a : log1pf(__expf(a));
        decay_out[static_cast<size_t>(t) * Hv + h] = -__expf(A_log[h]) * sp;
        float b = __bfloat162float(__float2bfloat16(vb));
        beta_out[static_cast<size_t>(t) * Hv + h] = 1.0f / (1.0f + __expf(-b));
    }
}

// 3c) 2D-Grid Wide-T GDN a/b GEMV + Decay/Beta Gate: 1 single launch for arbitrary T (eliminates 3,840 WDDM launches at T=1024!)
__global__ void gdn_ab_gemv_gate_prefill_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const __nv_bfloat16* __restrict__ W_a,   // [Hv, H]
    const __nv_bfloat16* __restrict__ W_b,   // [Hv, H]
    const float* __restrict__ A_log,         // [Hv]
    const float* __restrict__ dt_bias,       // [Hv]
    float* __restrict__ decay_out,           // [T, Hv]
    float* __restrict__ beta_out,            // [T, Hv]
    int T, int Hv, int H
) {
    const int h  = blockIdx.x;
    const int t0 = blockIdx.y * 8;
    if (h >= Hv || t0 >= T) return;
    const int nt = (t0 + 8 <= T) ? 8 : (T - t0);

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wa = W_a + static_cast<size_t>(h) * H;
    const __nv_bfloat16* wb = W_b + static_cast<size_t>(h) * H;

    float acc_a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_b[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 waraw = *reinterpret_cast<const uint4*>(wa + i);
        const auto* wav = reinterpret_cast<const __nv_bfloat162*>(&waraw);
        float2 wa0 = __bfloat1622float2(wav[0]), wa1 = __bfloat1622float2(wav[1]);
        float2 wa2 = __bfloat1622float2(wav[2]), wa3 = __bfloat1622float2(wav[3]);

        const uint4 wbraw = *reinterpret_cast<const uint4*>(wb + i);
        const auto* wbv = reinterpret_cast<const __nv_bfloat162*>(&wbraw);
        float2 wb0 = __bfloat1622float2(wbv[0]), wb1 = __bfloat1622float2(wbv[1]);
        float2 wb2 = __bfloat1622float2(wbv[2]), wb3 = __bfloat1622float2(wbv[3]);

        for (int t = 0; t < nt; ++t) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(t0 + t) * H + i);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
            float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
            acc_a[t] = fmaf(x0.x, wa0.x, acc_a[t]); acc_a[t] = fmaf(x0.y, wa0.y, acc_a[t]);
            acc_a[t] = fmaf(x1.x, wa1.x, acc_a[t]); acc_a[t] = fmaf(x1.y, wa1.y, acc_a[t]);
            acc_a[t] = fmaf(x2.x, wa2.x, acc_a[t]); acc_a[t] = fmaf(x2.y, wa2.y, acc_a[t]);
            acc_a[t] = fmaf(x3.x, wa3.x, acc_a[t]); acc_a[t] = fmaf(x3.y, wa3.y, acc_a[t]);

            acc_b[t] = fmaf(x0.x, wb0.x, acc_b[t]); acc_b[t] = fmaf(x0.y, wb0.y, acc_b[t]);
            acc_b[t] = fmaf(x1.x, wb1.x, acc_b[t]); acc_b[t] = fmaf(x1.y, wb1.y, acc_b[t]);
            acc_b[t] = fmaf(x2.x, wb2.x, acc_b[t]); acc_b[t] = fmaf(x2.y, wb2.y, acc_b[t]);
            acc_b[t] = fmaf(x3.x, wb3.x, acc_b[t]); acc_b[t] = fmaf(x3.y, wb3.y, acc_b[t]);
        }
    }

    __shared__ float sm_a[8][8];
    __shared__ float sm_b[8][8];
    for (int t = 0; t < nt; ++t) {
        float va = acc_a[t], vb = acc_b[t];
        for (int o = 16; o > 0; o >>= 1) {
            va += __shfl_down_sync(0xffffffffu, va, o);
            vb += __shfl_down_sync(0xffffffffu, vb, o);
        }
        if (lane == 0) { sm_a[t][warp] = va; sm_b[t][warp] = vb; }
    }
    __syncthreads();

    if (tid < nt) {
        const int t = tid;
        float va = 0.0f, vb = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { va += sm_a[t][w]; vb += sm_b[t][w]; }
        float a = __bfloat162float(__float2bfloat16(va)) + dt_bias[h];
        float sp = (a > 20.0f) ? a : log1pf(__expf(a));
        decay_out[static_cast<size_t>(t0 + t) * Hv + h] = -__expf(A_log[h]) * sp;
        float b = __bfloat162float(__float2bfloat16(vb));
        beta_out[static_cast<size_t>(t0 + t) * Hv + h] = 1.0f / (1.0f + __expf(-b));
    }
}

// 3d) Wide-T BF16 Tensor-Core GDN a/b Projection + Fused Decay/Beta Gate (BM=64 x BN=32 x BK=64)!
//     Reads X ONCE for BOTH W_a and W_b -> ~0.35ms across all 30 GDN layers at T=1024 (down from 5.80ms!).
__global__ void gdn_ab_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const __nv_bfloat16* __restrict__ W_a,   // [Hv, H]
    const __nv_bfloat16* __restrict__ W_b,   // [Hv, H]
    const float* __restrict__ A_log,         // [Hv]
    const float* __restrict__ dt_bias,       // [Hv]
    float* __restrict__ decay_out,           // [T, Hv]
    float* __restrict__ beta_out,            // [T, Hv]
    int T, int Hv, int H
) {
    const int h_base   = blockIdx.x * 32;
    const int tok_base = blockIdx.y * 64;
    if (h_base >= Hv || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 H-warps x 4 T-warps)
    const int warp = tid >> 5;
    const int wh   = warp >> 2;
    const int wt   = warp & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __nv_bfloat16 sh_wa[32][72]; // padded +8 -> zero bank conflicts
    __shared__ __nv_bfloat16 sh_wb[32][72];
    __shared__ __nv_bfloat16 sh_x[64][72];

    float da0[4] = {0, 0, 0, 0}, da1[4] = {0, 0, 0, 0};
    float db0[4] = {0, 0, 0, 0}, db1[4] = {0, 0, 0, 0};

    const int w_r = tid >> 3;
    const int w_c = (tid & 7) * 8;

    for (int k0 = 0; k0 < H; k0 += 64) {
        *reinterpret_cast<uint4*>(&sh_wa[w_r][w_c]) =
            *reinterpret_cast<const uint4*>(W_a + static_cast<size_t>(h_base + w_r) * H + k0 + w_c);
        *reinterpret_cast<uint4*>(&sh_wb[w_r][w_c]) =
            *reinterpret_cast<const uint4*>(W_b + static_cast<size_t>(h_base + w_r) * H + k0 + w_c);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tr = w_r + p * 32;
            const int tg = tok_base + tr;
            if (tg < T) {
                *reinterpret_cast<uint4*>(&sh_x[tr][w_c]) =
                    *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg) * H + k0 + w_c);
            } else {
                *reinterpret_cast<uint4*>(&sh_x[tr][w_c]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int wr0 = wh * 16 + g, wr1 = wr0 + 8;
        const int xt0 = wt * 16 + g, xt1 = xt0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[xt0][ks + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[xt0][ks + 8 + t * 2]);
            uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sh_x[xt1][ks + t * 2]);
            uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sh_x[xt1][ks + 8 + t * 2]);

            uint32_t aa0 = *reinterpret_cast<const uint32_t*>(&sh_wa[wr0][ks + t * 2]);
            uint32_t aa1 = *reinterpret_cast<const uint32_t*>(&sh_wa[wr1][ks + t * 2]);
            uint32_t aa2 = *reinterpret_cast<const uint32_t*>(&sh_wa[wr0][ks + 8 + t * 2]);
            uint32_t aa3 = *reinterpret_cast<const uint32_t*>(&sh_wa[wr1][ks + 8 + t * 2]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(da0[0]), "+f"(da0[1]), "+f"(da0[2]), "+f"(da0[3])
                         : "r"(aa0), "r"(aa1), "r"(aa2), "r"(aa3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(da1[0]), "+f"(da1[1]), "+f"(da1[2]), "+f"(da1[3])
                         : "r"(aa0), "r"(aa1), "r"(aa2), "r"(aa3), "r"(b2), "r"(b3));

            uint32_t ab0 = *reinterpret_cast<const uint32_t*>(&sh_wb[wr0][ks + t * 2]);
            uint32_t ab1 = *reinterpret_cast<const uint32_t*>(&sh_wb[wr1][ks + t * 2]);
            uint32_t ab2 = *reinterpret_cast<const uint32_t*>(&sh_wb[wr0][ks + 8 + t * 2]);
            uint32_t ab3 = *reinterpret_cast<const uint32_t*>(&sh_wb[wr1][ks + 8 + t * 2]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(db0[0]), "+f"(db0[1]), "+f"(db0[2]), "+f"(db0[3])
                         : "r"(ab0), "r"(ab1), "r"(ab2), "r"(ab3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(db1[0]), "+f"(db1[1]), "+f"(db1[2]), "+f"(db1[3])
                         : "r"(ab0), "r"(ab1), "r"(ab2), "r"(ab3), "r"(b2), "r"(b3));
        }
        __syncthreads();
    }

    const int h0 = h_base + wh * 16 + g, h1 = h0 + 8;
    const float neg_exp_a0 = -__expf(A_log[h0]), dt0 = dt_bias[h0];
    const float neg_exp_a1 = -__expf(A_log[h1]), dt1 = dt_bias[h1];
    auto emit = [&](int tg, int hh, float neg_ea, float dt, float va, float vb) {
        if (tg >= T) return;
        float a = __bfloat162float(__float2bfloat16(va)) + dt;
        float sp = (a > 20.0f) ? a : log1pf(__expf(a));
        decay_out[static_cast<size_t>(tg) * Hv + hh] = neg_ea * sp;
        float b = __bfloat162float(__float2bfloat16(vb));
        beta_out[static_cast<size_t>(tg) * Hv + hh] = 1.0f / (1.0f + __expf(-b));
    };
    const int tb0 = tok_base + wt * 16 + t * 2;
    const int tb1 = tb0 + 8;
    emit(tb0 + 0, h0, neg_exp_a0, dt0, da0[0], db0[0]);
    emit(tb0 + 0, h1, neg_exp_a1, dt1, da0[2], db0[2]);
    emit(tb0 + 1, h0, neg_exp_a0, dt0, da0[1], db0[1]);
    emit(tb0 + 1, h1, neg_exp_a1, dt1, da0[3], db0[3]);
    emit(tb1 + 0, h0, neg_exp_a0, dt0, da1[0], db1[0]);
    emit(tb1 + 0, h1, neg_exp_a1, dt1, da1[2], db1[2]);
    emit(tb1 + 1, h0, neg_exp_a0, dt0, da1[1], db1[1]);
    emit(tb1 + 1, h1, neg_exp_a1, dt1, da1[3], db1[3]);
}

// 3e) Wave 5B4 Zero-Stack 4-Tok/CTA High-Occupancy GDN a/b GEMV + Decay/Beta Gate (T=5..31)
//     Grid: dim3(Hv, (T+3)/4) = 128 CTAs @ T=16, 64 CTAs @ T=8 (2x-4x occupancy, 0 stack frame, 0 spills, 0-ULP!)
__global__ void __launch_bounds__(256, 4) gdn_ab_gemv_gate_w5b4_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const __nv_bfloat16* __restrict__ W_a,   // [Hv, H]
    const __nv_bfloat16* __restrict__ W_b,   // [Hv, H]
    const float* __restrict__ A_log,         // [Hv]
    const float* __restrict__ dt_bias,       // [Hv]
    float* __restrict__ decay_out,           // [T, Hv]
    float* __restrict__ beta_out,            // [T, Hv]
    int T, int Hv, int H
) {
    const int h  = blockIdx.x;
    const int t0 = blockIdx.y * 4;
    if (h >= Hv || t0 >= T) return;
    const int nt = (t0 + 4 <= T) ? 4 : (T - t0);

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wa = W_a + static_cast<size_t>(h) * H;
    const __nv_bfloat16* wb = W_b + static_cast<size_t>(h) * H;

    float acc_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 waraw = *reinterpret_cast<const uint4*>(wa + i);
        const auto* wav = reinterpret_cast<const __nv_bfloat162*>(&waraw);
        const float2 wa0 = __bfloat1622float2(wav[0]), wa1 = __bfloat1622float2(wav[1]);
        const float2 wa2 = __bfloat1622float2(wav[2]), wa3 = __bfloat1622float2(wav[3]);

        const uint4 wbraw = *reinterpret_cast<const uint4*>(wb + i);
        const auto* wbv = reinterpret_cast<const __nv_bfloat162*>(&wbraw);
        const float2 wb0 = __bfloat1622float2(wbv[0]), wb1 = __bfloat1622float2(wbv[1]);
        const float2 wb2 = __bfloat1622float2(wbv[2]), wb3 = __bfloat1622float2(wbv[3]);

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < nt) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(t0 + t) * H + i);
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                const float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
                const float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
                acc_a[t] = fmaf(x0.x, wa0.x, acc_a[t]); acc_a[t] = fmaf(x0.y, wa0.y, acc_a[t]);
                acc_a[t] = fmaf(x1.x, wa1.x, acc_a[t]); acc_a[t] = fmaf(x1.y, wa1.y, acc_a[t]);
                acc_a[t] = fmaf(x2.x, wa2.x, acc_a[t]); acc_a[t] = fmaf(x2.y, wa2.y, acc_a[t]);
                acc_a[t] = fmaf(x3.x, wa3.x, acc_a[t]); acc_a[t] = fmaf(x3.y, wa3.y, acc_a[t]);

                acc_b[t] = fmaf(x0.x, wb0.x, acc_b[t]); acc_b[t] = fmaf(x0.y, wb0.y, acc_b[t]);
                acc_b[t] = fmaf(x1.x, wb1.x, acc_b[t]); acc_b[t] = fmaf(x1.y, wb1.y, acc_b[t]);
                acc_b[t] = fmaf(x2.x, wb2.x, acc_b[t]); acc_b[t] = fmaf(x2.y, wb2.y, acc_b[t]);
                acc_b[t] = fmaf(x3.x, wb3.x, acc_b[t]); acc_b[t] = fmaf(x3.y, wb3.y, acc_b[t]);
            }
        }
    }

    __shared__ float sm_a[4][8];
    __shared__ float sm_b[4][8];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < nt) {
            float va = acc_a[t], vb = acc_b[t];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                va += __shfl_down_sync(0xffffffffu, va, o);
                vb += __shfl_down_sync(0xffffffffu, vb, o);
            }
            if (lane == 0) { sm_a[t][warp] = va; sm_b[t][warp] = vb; }
        }
    }
    __syncthreads();

    if (tid < nt) {
        const int t = tid;
        float va = 0.0f, vb = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { va += sm_a[t][w]; vb += sm_b[t][w]; }
        const float a = __bfloat162float(__float2bfloat16(va)) + dt_bias[h];
        const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
        decay_out[static_cast<size_t>(t0 + t) * Hv + h] = -__expf(A_log[h]) * sp;
        const float b = __bfloat162float(__float2bfloat16(vb));
        beta_out[static_cast<size_t>(t0 + t) * Hv + h] = 1.0f / (1.0f + __expf(-b));
    }
}

// 3f) Wave E2 Low-Footprint BF16 Tensor-Core GDN a/b Projection + Fused Decay/Beta Gate (T=2..8)
//     Grid: dim3(Hv / 16, 2) = ONLY 4 CTAs for Hv=32 (steals ~2% of SMs from concurrent GDN_qkvz on st_main!)
//     Block: 256 threads (8 warps), each warp owns K=32 per BK=256 pass (2x m16n8k16 MMAs/warp/pass).
//     SMEM: 12 KB (W[16][256] + X[8][256] aliased with 4 KB warp-reduction buffer), XOR-swizzled 0-bank-conflict ldmatrix.
//     Requires Hv % 16 == 0, H % 256 == 0, 2 <= T <= 8.
__global__ void __launch_bounds__(256, 4) gdn_ab_tc_small_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const __nv_bfloat16* __restrict__ W_a,   // [Hv, H]
    const __nv_bfloat16* __restrict__ W_b,   // [Hv, H]
    const float* __restrict__ A_log,         // [Hv]
    const float* __restrict__ dt_bias,       // [Hv]
    float* __restrict__ decay_out,           // [T, Hv]
    float* __restrict__ beta_out,            // [T, Hv]
    int T, int Hv, int H
) {
    const int h_base = static_cast<int>(blockIdx.x) * 16;
    const bool is_b  = (blockIdx.y != 0);
    if (h_base >= Hv) return;

    const __nv_bfloat16* __restrict__ W = is_b ? W_b : W_a;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;    // 0..7 -> K-slice [warp*32 .. warp*32+31]
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int tl   = lane & 3;    // 0..3

    union ShMem {
        struct {
            __nv_bfloat16 w[16][256]; // 8 KB
            __nv_bfloat16 x[8][256];  // 4 KB
        } k;
        float red[8][8][16];          // 4 KB: [warp][t_loc][h_loc], 0-bank-conflict epilogue read
    };
    __shared__ alignas(16) ShMem sh;

    const int r0     = warp;         // 0..7 (100% warp-uniform row index!)
    const int c8     = lane;         // 0..31 (32 x 8 BF16 = 256 BF16 = 512 B/row, 100% coalesced)
    const int c8_sw  = c8 ^ r0;      // same swizzle for W[r0], W[r0+8], and X[r0]

    // Zero inactive token rows (r0 >= T) once before pass 0 (no extra barrier needed).
    if (r0 >= T) {
        *reinterpret_cast<uint4*>(&sh.k.x[r0][c8_sw * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int lane16  = lane & 15;
    const int lane8   = lane & 7;
    const int a_koff  = lane >> 4;       // 0 or 1
    const int b_koff  = (lane >> 3) & 1; // 0 or 1
    const int k8_base = warp * 4;        // 0, 4, ..., 28 (4 x 8 BF16 = 32 K/warp)

    for (int k0 = 0; k0 < H; k0 += 256) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(h_base + r0) * H + k0 + c8 * 8);
        const uint4 w1 = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(h_base + r0 + 8) * H + k0 + c8 * 8);
        uint4 xv;
        if (r0 < T) {
            xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(r0) * H + k0 + c8 * 8);
        }
        *reinterpret_cast<uint4*>(&sh.k.w[r0][c8_sw * 8])     = w0;
        *reinterpret_cast<uint4*>(&sh.k.w[r0 + 8][c8_sw * 8]) = w1;
        if (r0 < T) {
            *reinterpret_cast<uint4*>(&sh.k.x[r0][c8_sw * 8]) = xv;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k8 = k8_base + ks * 2;
            const int wc = (k8 + a_koff) ^ (lane16 & 7);
            const uint32_t addr_w = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[lane16][wc * 8]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_w));

            const int xc = (k8 + b_koff) ^ lane8;
            const uint32_t addr_x = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[lane8][xc * 8]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(addr_x));

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    sh.red[warp][tl * 2 + 0][g]     = acc[0];
    sh.red[warp][tl * 2 + 1][g]     = acc[1];
    sh.red[warp][tl * 2 + 0][g + 8] = acc[2];
    sh.red[warp][tl * 2 + 1][g + 8] = acc[3];
    __syncthreads();

    if (tid < 128) {
        const int t_loc = tid >> 4; // 0..7
        const int h_loc = tid & 15; // 0..15
        if (t_loc < T) {
            const float s0 = (sh.red[0][t_loc][h_loc] + sh.red[1][t_loc][h_loc])
                           + (sh.red[2][t_loc][h_loc] + sh.red[3][t_loc][h_loc]);
            const float s1 = (sh.red[4][t_loc][h_loc] + sh.red[5][t_loc][h_loc])
                           + (sh.red[6][t_loc][h_loc] + sh.red[7][t_loc][h_loc]);
            const float v  = s0 + s1;
            const int h    = h_base + h_loc;
            const size_t out_idx = static_cast<size_t>(t_loc) * Hv + h;
            if (!is_b) {
                const float a  = __bfloat162float(__float2bfloat16(v)) + dt_bias[h];
                const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
                decay_out[out_idx] = -__expf(A_log[h]) * sp;
            } else {
                const float b = __bfloat162float(__float2bfloat16(v));
                beta_out[out_idx] = 1.0f / (1.0f + __expf(-b));
            }
        }
    }
}

__device__ __forceinline__ uint4 gdn_ab_ldg_stream_na_256b_u4(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint4 gdn_ab_ld_global_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void gdn_ab_unpack_bf16x8_f32(const uint4 raw, float (&f)[8]) {
    f[0] = __uint_as_float(raw.x << 16);
    f[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    f[2] = __uint_as_float(raw.y << 16);
    f[3] = __uint_as_float(raw.y & 0xFFFF0000u);
    f[4] = __uint_as_float(raw.z << 16);
    f[5] = __uint_as_float(raw.z & 0xFFFF0000u);
    f[6] = __uint_as_float(raw.w << 16);
    f[7] = __uint_as_float(raw.w & 0xFFFF0000u);
}

__device__ __forceinline__ float gdn_ab_dot_bf16x8_u4_f32(const uint4 xraw, const float (&w)[8], float acc) {
    acc = fmaf(__uint_as_float(xraw.x << 16),         w[0], acc);
    acc = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), w[1], acc);
    acc = fmaf(__uint_as_float(xraw.y << 16),         w[2], acc);
    acc = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), w[3], acc);
    acc = fmaf(__uint_as_float(xraw.z << 16),         w[4], acc);
    acc = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), w[5], acc);
    acc = fmaf(__uint_as_float(xraw.w << 16),         w[6], acc);
    acc = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), w[7], acc);
    return acc;
}

// 3g) Wave I2 Single-Pass Streaming GDN a/b Decode Kernel (64-CTA dim3(Hv, 2), 256T)
//     - Reads each W_a[h] and W_b[h] row EXACTLY ONCE across ALL T <= 32 tokens (2x-8x less HBM vs w5b4!)
//     - Uses L1::no_allocate + L2::evict_first + L2::256B on weights to protect L2-resident GDN S_t!
//     - Single-pass 1-barrier execution for all T <= 16 (BT=1/4/8/16), 0B stack frame / 0B spills!
template <int BT, bool H_IS_2048>
__global__ void __launch_bounds__(256, 4) gdn_ab_gemv_gate_i2_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const __nv_bfloat16* __restrict__ W_a,   // [Hv, H]
    const __nv_bfloat16* __restrict__ W_b,   // [Hv, H]
    const float* __restrict__ A_log,         // [Hv]
    const float* __restrict__ dt_bias,       // [Hv]
    float* __restrict__ decay_out,           // [T, Hv]
    float* __restrict__ beta_out,            // [T, Hv]
    int T, int Hv, int H
) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= Hv) return;
    const bool is_b = (blockIdx.y != 0);

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* w_row = (is_b ? W_b : W_a) + static_cast<size_t>(h) * H;
    const uint64_t wpol        = optc_l2_evict_first_policy();

    __shared__ float sm[BT][9]; // stride 9 -> 0 bank conflicts

    const float neg_exp_a = (!is_b && tid < BT) ? -__expf(A_log[h]) : 0.0f;
    const float dt_b      = (!is_b && tid < BT) ? dt_bias[h] : 0.0f;

    if constexpr (H_IS_2048) {
        const int col = tid * 8;
        float wf[8];
        gdn_ab_unpack_bf16x8_f32(gdn_ab_ldg_stream_na_256b_u4(w_row + col, wpol), wf);

        for (int t0 = 0; t0 < T; t0 += BT) {
            const int nt = (t0 + BT <= T) ? BT : (T - t0);
            float acc[BT];
            #pragma unroll
            for (int t = 0; t < BT; ++t) acc[t] = 0.0f;

            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                if (t < nt) {
                    const uint4 xraw = gdn_ab_ld_global_u4(X + static_cast<size_t>(t0 + t) * 2048 + col);
                    float xf[8];
                    gdn_ab_unpack_bf16x8_f32(xraw, xf);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[t] = fmaf(xf[j], wf[j], acc[t]);
                }
            }

            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                if (t < nt) {
                    float v = acc[t];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                    if (lane == 0) sm[t][warp] = v;
                }
            }
            __syncthreads();

            if (tid < nt) {
                const float v = ((sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3])) +
                                ((sm[tid][4] + sm[tid][5]) + (sm[tid][6] + sm[tid][7]));
                const size_t out_idx = static_cast<size_t>(t0 + tid) * Hv + h;
                if (!is_b) {
                    const float a  = __bfloat162float(__float2bfloat16(v)) + dt_b;
                    const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
                    decay_out[out_idx] = neg_exp_a * sp;
                } else {
                    const float b = __bfloat162float(__float2bfloat16(v));
                    beta_out[out_idx] = 1.0f / (1.0f + __expf(-b));
                }
            }
            if (t0 + BT < T) __syncthreads();
        }
    } else {
        for (int t0 = 0; t0 < T; t0 += BT) {
            const int nt = (t0 + BT <= T) ? BT : (T - t0);
            float acc[BT];
            #pragma unroll
            for (int t = 0; t < BT; ++t) acc[t] = 0.0f;

            for (int col = tid * 8; col < H; col += 2048) {
                float wf[8];
                gdn_ab_unpack_bf16x8_f32(gdn_ab_ldg_stream_na_256b_u4(w_row + col, wpol), wf);
                #pragma unroll
                for (int t = 0; t < BT; ++t) {
                    if (t < nt) {
                        const uint4 xraw = gdn_ab_ld_global_u4(X + static_cast<size_t>(t0 + t) * H + col);
                        float xf[8];
                        gdn_ab_unpack_bf16x8_f32(xraw, xf);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) acc[t] = fmaf(xf[j], wf[j], acc[t]);
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                if (t < nt) {
                    float v = acc[t];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                    if (lane == 0) sm[t][warp] = v;
                }
            }
            __syncthreads();

            if (tid < nt) {
                const float v = ((sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3])) +
                                ((sm[tid][4] + sm[tid][5]) + (sm[tid][6] + sm[tid][7]));
                const size_t out_idx = static_cast<size_t>(t0 + tid) * Hv + h;
                if (!is_b) {
                    const float a  = __bfloat162float(__float2bfloat16(v)) + dt_b;
                    const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
                    decay_out[out_idx] = neg_exp_a * sp;
                } else {
                    const float b = __bfloat162float(__float2bfloat16(v));
                    beta_out[out_idx] = 1.0f / (1.0f + __expf(-b));
                }
            }
            if (t0 + BT < T) __syncthreads();
        }
    }
}

// 3h) Wave I2 Optional 32-CTA Fused-a+b Variant (`OPTC_GDN_AB_DEC_I2_32CTA=1`, Grid=Hv, 256T)
//     - Reads X ONCE per head for BOTH W_a[h] and W_b[h] (half L2 X traffic & half SM footprint
//       when running concurrently on aux_st alongside gdn_qkvz on st_main!).
template <int BT, bool H_IS_2048>
__global__ void __launch_bounds__(256, 4) gdn_ab_gemv_gate_i2_32cta_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const __nv_bfloat16* __restrict__ W_a,   // [Hv, H]
    const __nv_bfloat16* __restrict__ W_b,   // [Hv, H]
    const float* __restrict__ A_log,         // [Hv]
    const float* __restrict__ dt_bias,       // [Hv]
    float* __restrict__ decay_out,           // [T, Hv]
    float* __restrict__ beta_out,            // [T, Hv]
    int T, int Hv, int H
) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= Hv) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wa = W_a + static_cast<size_t>(h) * H;
    const __nv_bfloat16* wb = W_b + static_cast<size_t>(h) * H;
    const uint64_t wpol     = optc_l2_evict_first_policy();

    __shared__ float sm_a[BT][9];
    __shared__ float sm_b[BT][9];

    const float neg_exp_a = (tid < BT) ? -__expf(A_log[h]) : 0.0f;
    const float dt_b      = (tid < BT) ? dt_bias[h] : 0.0f;

    if constexpr (H_IS_2048) {
        const int col = tid * 8;
        float waf[8], wbf[8];
        gdn_ab_unpack_bf16x8_f32(gdn_ab_ldg_stream_na_256b_u4(wa + col, wpol), waf);
        gdn_ab_unpack_bf16x8_f32(gdn_ab_ldg_stream_na_256b_u4(wb + col, wpol), wbf);

        for (int t0 = 0; t0 < T; t0 += BT) {
            const int nt = (t0 + BT <= T) ? BT : (T - t0);
            float acc_a[BT], acc_b[BT];
            #pragma unroll
            for (int t = 0; t < BT; ++t) { acc_a[t] = 0.0f; acc_b[t] = 0.0f; }

            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                if (t < nt) {
                    const uint4 xraw = gdn_ab_ld_global_u4(X + static_cast<size_t>(t0 + t) * 2048 + col);
                    float xf[8];
                    gdn_ab_unpack_bf16x8_f32(xraw, xf);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc_a[t] = fmaf(xf[j], waf[j], acc_a[t]);
                        acc_b[t] = fmaf(xf[j], wbf[j], acc_b[t]);
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                if (t < nt) {
                    float va = acc_a[t], vb = acc_b[t];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        va += __shfl_down_sync(0xffffffffu, va, o);
                        vb += __shfl_down_sync(0xffffffffu, vb, o);
                    }
                    if (lane == 0) { sm_a[t][warp] = va; sm_b[t][warp] = vb; }
                }
            }
            __syncthreads();

            if (tid < nt) {
                const float va = ((sm_a[tid][0] + sm_a[tid][1]) + (sm_a[tid][2] + sm_a[tid][3])) +
                                 ((sm_a[tid][4] + sm_a[tid][5]) + (sm_a[tid][6] + sm_a[tid][7]));
                const float vb = ((sm_b[tid][0] + sm_b[tid][1]) + (sm_b[tid][2] + sm_b[tid][3])) +
                                 ((sm_b[tid][4] + sm_b[tid][5]) + (sm_b[tid][6] + sm_b[tid][7]));
                const size_t out_idx = static_cast<size_t>(t0 + tid) * Hv + h;
                const float a  = __bfloat162float(__float2bfloat16(va)) + dt_b;
                const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
                decay_out[out_idx] = neg_exp_a * sp;
                const float b = __bfloat162float(__float2bfloat16(vb));
                beta_out[out_idx] = 1.0f / (1.0f + __expf(-b));
            }
            if (t0 + BT < T) __syncthreads();
        }
    } else {
        for (int t0 = 0; t0 < T; t0 += BT) {
            const int nt = (t0 + BT <= T) ? BT : (T - t0);
            float acc_a[BT], acc_b[BT];
            #pragma unroll
            for (int t = 0; t < BT; ++t) { acc_a[t] = 0.0f; acc_b[t] = 0.0f; }

            #pragma unroll 1
            for (int col = tid * 8; col < H; col += 2048) {
                float waf[8], wbf[8];
                gdn_ab_unpack_bf16x8_f32(gdn_ab_ldg_stream_na_256b_u4(wa + col, wpol), waf);
                gdn_ab_unpack_bf16x8_f32(gdn_ab_ldg_stream_na_256b_u4(wb + col, wpol), wbf);
                #pragma unroll
                for (int t = 0; t < BT; ++t) {
                    if (t < nt) {
                        const uint4 xraw = gdn_ab_ld_global_u4(X + static_cast<size_t>(t0 + t) * H + col);
                        acc_a[t] = gdn_ab_dot_bf16x8_u4_f32(xraw, waf, acc_a[t]);
                        acc_b[t] = gdn_ab_dot_bf16x8_u4_f32(xraw, wbf, acc_b[t]);
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                if (t < nt) {
                    float va = acc_a[t], vb = acc_b[t];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        va += __shfl_down_sync(0xffffffffu, va, o);
                        vb += __shfl_down_sync(0xffffffffu, vb, o);
                    }
                    if (lane == 0) { sm_a[t][warp] = va; sm_b[t][warp] = vb; }
                }
            }
            __syncthreads();

            if (tid < nt) {
                const float va = ((sm_a[tid][0] + sm_a[tid][1]) + (sm_a[tid][2] + sm_a[tid][3])) +
                                 ((sm_a[tid][4] + sm_a[tid][5]) + (sm_a[tid][6] + sm_a[tid][7]));
                const float vb = ((sm_b[tid][0] + sm_b[tid][1]) + (sm_b[tid][2] + sm_b[tid][3])) +
                                 ((sm_b[tid][4] + sm_b[tid][5]) + (sm_b[tid][6] + sm_b[tid][7]));
                const size_t out_idx = static_cast<size_t>(t0 + tid) * Hv + h;
                const float a  = __bfloat162float(__float2bfloat16(va)) + dt_b;
                const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
                decay_out[out_idx] = neg_exp_a * sp;
                const float b = __bfloat162float(__float2bfloat16(vb));
                beta_out[out_idx] = 1.0f / (1.0f + __expf(-b));
            }
            if (t0 + BT < T) __syncthreads();
        }
    }
}

// 3i) Wave Q2 Blackwell sm_120a GDN a/b Decode Suite (`OPTC_GDN_QSA_DEC_Q2=1`, default ON):
//     - T == 1:    64-CTA x 128T (4 warps) 256-bit `v8.u32` streaming W + X (1.42 us vs 1.67 us!)
//     - T = 2..4:  64-CTA x 512T (16 warps, 1.00x W read, L2::evict_first, overlapped X+W)
//     - T = 5..8:  Split-T=2 256T (`dim3(Hv, 2, (T+1)/2)` = 192..256 CTAs, 0 atomics, L2-coalesced W)
//     - T = 9..16: 128-CTA RegDir BF16-TC `m16n8k16` Split-K=16 (1.00x W read, L2::evict_first,
//                  deterministic self-resetting turnstile -> 2.44 us vs 3.60 us w5b4, 1.47x faster!)
//     - 0B stack frame, 0B register spills, 100% CUDA-Graph safe!
struct alignas(32) gdn_ab_q2_u32x8 { uint32_t v[8]; };

__device__ __forceinline__ gdn_ab_q2_u32x8 gdn_ab_q2_ldg_evict_256b(const void* ptr) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    gdn_ab_q2_u32x8 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr));
    return r;
#else
    gdn_ab_q2_u32x8 r;
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p);
    const uint4 b = __ldg(p + 1);
    r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
    r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
    return r;
#endif
}

__device__ __forceinline__ gdn_ab_q2_u32x8 gdn_ab_q2_ldg_l2_256b(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    gdn_ab_q2_u32x8 r;
    asm volatile("ld.global.nc.L2::256B.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
                   "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
                 : "l"(ptr));
    return r;
#else
    gdn_ab_q2_u32x8 r;
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p);
    const uint4 b = __ldg(p + 1);
    r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
    r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
    return r;
#endif
}

__device__ __forceinline__ uint2 gdn_ab_q2_ldg_evict_256b_u2(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint2*>(ptr));
#endif
}

// Y1-T1: 64-CTA x 256T (8 warps, 8 BF16/thread uint4, 22 regs, 0B spills) for T == 1 (H % 8 == 0)
//        Beats Q2-T1 (49.8 vs 51.8 us/30L Cold-L2) with 2x warps/CTA and lower reg pressure for aux-stream overlap.
template <bool H_IS_2048>
__global__ void __launch_bounds__(256, 6) gdn_ab_gemv_gate_y1_t1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_a,
    const __nv_bfloat16* __restrict__ W_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int Hv, int H
) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= Hv) return;
    const bool is_b = (blockIdx.y != 0);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* w_row = (is_b ? W_b : W_a) + static_cast<size_t>(h) * H;
    const float neg_exp_a = (!is_b && tid == 0) ? -__expf(A_log[h]) : 0.0f;
    const float dt_b      = (!is_b && tid == 0) ? dt_bias[h] : 0.0f;
    float acc = 0.0f;

    if constexpr (H_IS_2048) {
        const int col = tid * 8;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + col));
        acc = fmaf(__uint_as_float(xv.x << 16),         __uint_as_float(wv.x << 16),         acc);
        acc = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(wv.x & 0xFFFF0000u), acc);
        acc = fmaf(__uint_as_float(xv.y << 16),         __uint_as_float(wv.y << 16),         acc);
        acc = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), __uint_as_float(wv.y & 0xFFFF0000u), acc);
        acc = fmaf(__uint_as_float(xv.z << 16),         __uint_as_float(wv.z << 16),         acc);
        acc = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), __uint_as_float(wv.z & 0xFFFF0000u), acc);
        acc = fmaf(__uint_as_float(xv.w << 16),         __uint_as_float(wv.w << 16),         acc);
        acc = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), __uint_as_float(wv.w & 0xFFFF0000u), acc);
    } else {
        for (int col = tid * 8; col < H; col += 2048) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + col));
            acc = fmaf(__uint_as_float(xv.x << 16),         __uint_as_float(wv.x << 16),         acc);
            acc = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(wv.x & 0xFFFF0000u), acc);
            acc = fmaf(__uint_as_float(xv.y << 16),         __uint_as_float(wv.y << 16),         acc);
            acc = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), __uint_as_float(wv.y & 0xFFFF0000u), acc);
            acc = fmaf(__uint_as_float(xv.z << 16),         __uint_as_float(wv.z << 16),         acc);
            acc = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), __uint_as_float(wv.z & 0xFFFF0000u), acc);
            acc = fmaf(__uint_as_float(xv.w << 16),         __uint_as_float(wv.w << 16),         acc);
            acc = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), __uint_as_float(wv.w & 0xFFFF0000u), acc);
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        const float v = ((sm[0] + sm[1]) + (sm[2] + sm[3])) + ((sm[4] + sm[5]) + (sm[6] + sm[7]));
        if (!is_b) {
            const float a  = __bfloat162float(__float2bfloat16(v)) + dt_b;
            const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
            decay_out[h] = neg_exp_a * sp;
        } else {
            const float b = __bfloat162float(__float2bfloat16(v));
            beta_out[h] = 1.0f / (1.0f + __expf(-b));
        }
    }
}

// Q2-T1: 64-CTA x 128T (4 warps) 256-bit streaming W + X for T == 1 (H % 2048 == 0 or H % 16 == 0)
template <bool H_IS_2048>
__global__ void __launch_bounds__(128, 8) gdn_ab_gemv_gate_q2_t1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_a,
    const __nv_bfloat16* __restrict__ W_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int Hv, int H
) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= Hv) return;
    const bool is_b = (blockIdx.y != 0);
    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* w_row = (is_b ? W_b : W_a) + static_cast<size_t>(h) * H;
    const float neg_exp_a = (!is_b && tid == 0) ? -__expf(A_log[h]) : 0.0f;
    const float dt_b      = (!is_b && tid == 0) ? dt_bias[h] : 0.0f;
    float acc = 0.0f;

    if constexpr (H_IS_2048) {
        const int col = tid * 16;
        const gdn_ab_q2_u32x8 wv = gdn_ab_q2_ldg_evict_256b(w_row + col);
        const gdn_ab_q2_u32x8 xv = gdn_ab_q2_ldg_l2_256b(X + col);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(__uint_as_float(xv.v[i] << 16),         __uint_as_float(wv.v[i] << 16),         acc);
            acc = fmaf(__uint_as_float(xv.v[i] & 0xFFFF0000u), __uint_as_float(wv.v[i] & 0xFFFF0000u), acc);
        }
    } else {
        for (int col = tid * 16; col < H; col += 2048) {
            const gdn_ab_q2_u32x8 wv = gdn_ab_q2_ldg_evict_256b(w_row + col);
            const gdn_ab_q2_u32x8 xv = gdn_ab_q2_ldg_l2_256b(X + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc = fmaf(__uint_as_float(xv.v[i] << 16),         __uint_as_float(wv.v[i] << 16),         acc);
                acc = fmaf(__uint_as_float(xv.v[i] & 0xFFFF0000u), __uint_as_float(wv.v[i] & 0xFFFF0000u), acc);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        const float v = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        if (!is_b) {
            const float a  = __bfloat162float(__float2bfloat16(v)) + dt_b;
            const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
            decay_out[h] = neg_exp_a * sp;
        } else {
            const float b = __bfloat162float(__float2bfloat16(v));
            beta_out[h] = 1.0f / (1.0f + __expf(-b));
        }
    }
}

// Q2-T4: 64-CTA x 512T (16 warps, 4 BF16s/thread, 1.00x W read with L2::evict_first) for 2 <= T <= 4, H == 2048
template <int BT>
__global__ void __launch_bounds__(512, 3) gdn_ab_gemv_gate_q2_512t_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_a,
    const __nv_bfloat16* __restrict__ W_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int T, int Hv, int H
) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= Hv) return;
    const bool is_b = (blockIdx.y != 0);
    const int tid  = static_cast<int>(threadIdx.x); // 0..511 (16 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 4;
    const uint64_t pol = optc_l2_evict_first_policy();

    const __nv_bfloat16* w_row = (is_b ? W_b : W_a) + static_cast<size_t>(h) * H;
    const uint2 wraw = gdn_ab_q2_ldg_evict_256b_u2(w_row + col, pol);
    const float neg_exp_a = (!is_b && tid < BT * 16 && ((tid & 15) == 0)) ? -__expf(A_log[h]) : 0.0f;
    const float dt_b      = (!is_b && tid < BT * 16 && ((tid & 15) == 0)) ? dt_bias[h] : 0.0f;

    uint2 xraw[BT];
    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        xraw[t] = (t < T) ? __ldg(reinterpret_cast<const uint2*>(X + static_cast<size_t>(t) * H + col))
                          : make_uint2(0u, 0u);
    }

    const float w0 = __uint_as_float(wraw.x << 16);
    const float w1 = __uint_as_float(wraw.x & 0xFFFF0000u);
    const float w2 = __uint_as_float(wraw.y << 16);
    const float w3 = __uint_as_float(wraw.y & 0xFFFF0000u);

    __shared__ float sm[BT][17];
    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        if (t < T) {
            float acc = fmaf(__uint_as_float(xraw[t].x << 16),         w0,
                        fmaf(__uint_as_float(xraw[t].x & 0xFFFF0000u), w1,
                        fmaf(__uint_as_float(xraw[t].y << 16),         w2,
                             __uint_as_float(xraw[t].y & 0xFFFF0000u) * w3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0) sm[t][warp] = acc;
        }
    }
    __syncthreads();

    if (tid < T * 16) {
        const int tk = tid >> 4;
        const int w  = tid & 15;
        float v = sm[tk][w];
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o, 16);
        if (w == 0) {
            const size_t oidx = static_cast<size_t>(tk) * Hv + h;
            if (!is_b) {
                const float a  = __bfloat162float(__float2bfloat16(v)) + dt_b;
                const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
                decay_out[oidx] = neg_exp_a * sp;
            } else {
                const float b = __bfloat162float(__float2bfloat16(v));
                beta_out[oidx] = 1.0f / (1.0f + __expf(-b));
            }
        }
    }
}

// Q2-SpT: Split-T 256T (`dim3(Hv, 2, (T+BT_SUB-1)/BT_SUB)` = 192..256 CTAs, 0 atomics, L2-coalesced W)
template <int BT_SUB, bool H_IS_2048>
__global__ void __launch_bounds__(256, (H_IS_2048 ? 6 : 4)) gdn_ab_gemv_gate_q2_splitt_256t_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_a,
    const __nv_bfloat16* __restrict__ W_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int T, int Hv, int H
) {
    const int h    = static_cast<int>(blockIdx.x);
    const bool is_b = (blockIdx.y != 0);
    const int t0   = static_cast<int>(blockIdx.z) * BT_SUB;
    if (h >= Hv || t0 >= T) return;
    const int nt   = (t0 + BT_SUB <= T) ? BT_SUB : (T - t0);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* w_row = (is_b ? W_b : W_a) + static_cast<size_t>(h) * H;
    const float neg_exp_a = (!is_b && tid < BT_SUB) ? -__expf(A_log[h]) : 0.0f;
    const float dt_b      = (!is_b && tid < BT_SUB) ? dt_bias[h] : 0.0f;
    __shared__ float sm[BT_SUB][9];

    if constexpr (H_IS_2048) {
        const int col = tid * 8;
        const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(w_row + col));
        uint4 xraw[BT_SUB];
        #pragma unroll
        for (int t = 0; t < BT_SUB; ++t) {
            xraw[t] = (t < nt) ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(t0 + t) * 2048 + col))
                               : make_uint4(0u, 0u, 0u, 0u);
        }
        float wf[8];
        gdn_ab_unpack_bf16x8_f32(wraw, wf);
        #pragma unroll
        for (int t = 0; t < BT_SUB; ++t) {
            if (t < nt) {
                float acc = gdn_ab_dot_bf16x8_u4_f32(xraw[t], wf, 0.0f);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
                if (lane == 0) sm[t][warp] = acc;
            }
        }
    } else {
        float acc[BT_SUB];
        #pragma unroll
        for (int t = 0; t < BT_SUB; ++t) acc[t] = 0.0f;
        for (int col = tid * 8; col < H; col += 2048) {
            float wf[8];
            gdn_ab_unpack_bf16x8_f32(__ldg(reinterpret_cast<const uint4*>(w_row + col)), wf);
            #pragma unroll
            for (int t = 0; t < BT_SUB; ++t) {
                if (t < nt) {
                    const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(t0 + t) * H + col));
                    acc[t] = gdn_ab_dot_bf16x8_u4_f32(xraw, wf, acc[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < BT_SUB; ++t) {
            if (t < nt) {
                float v = acc[t];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) sm[t][warp] = v;
            }
        }
    }
    __syncthreads();

    if (tid < nt) {
        const float v = ((sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3])) +
                        ((sm[tid][4] + sm[tid][5]) + (sm[tid][6] + sm[tid][7]));
        const size_t oidx = static_cast<size_t>(t0 + tid) * Hv + h;
        if (!is_b) {
            const float a  = __bfloat162float(__float2bfloat16(v)) + dt_b;
            const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
            decay_out[oidx] = neg_exp_a * sp;
        } else {
            const float b = __bfloat162float(__float2bfloat16(v));
            beta_out[oidx] = 1.0f / (1.0f + __expf(-b));
        }
    }
}

// Q2-TC-SK16: 128-CTA RegDir BF16-TC `m16n8k16` Split-K=16 for 9 <= T <= 16 (Hv % 8 == 0, Hv <= 64, H % 2048 == 0)
//             Deterministic self-resetting turnstile (0-bit diff across CUDA Graph replays!), 1.00x W read!
static __device__ float    g_gdn_ab_q2_tc_part[16][2][8][16][8]; // 131 KB L2-hot
static __device__ uint32_t g_gdn_ab_q2_tc_done[2][8];            // 64 B

template <int T_MAX>
__global__ void __launch_bounds__(128, 6) gdn_ab_gemv_gate_q2_tc_sk16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_a,
    const __nv_bfloat16* __restrict__ W_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int T, int Hv, int H
) {
    constexpr int SK = 16;
    constexpr int N_WARPS = 4;
    const int tile_h   = static_cast<int>(blockIdx.x);
    const int row_base = tile_h * 8;
    const int is_b     = static_cast<int>(blockIdx.y);
    const int sk       = static_cast<int>(blockIdx.z);
    if (row_base >= Hv) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const uint64_t pol = optc_l2_evict_first_policy();
    const float neg_exp_a = (!is_b && tid < T_MAX * 8) ? -__expf(__ldg(A_log + row_base + (tid & 7))) : 0.0f;
    const float dt_b      = (!is_b && tid < T_MAX * 8) ? __ldg(dt_bias + row_base + (tid & 7)) : 0.0f;

    const int k_slice = H / SK;
    const int k_start = sk * k_slice;
    const int k_end   = k_start + k_slice;

    const __nv_bfloat16* W_row  = (is_b ? W_b : W_a) + static_cast<size_t>(row_base + g) * H + t * 8;
    const bool valid_x0 = (g < T);
    const bool valid_x1 = (T_MAX > 8) && ((g + 8) < T);
    const __nv_bfloat16* X_row0 = X + static_cast<size_t>(valid_x0 ? g : 0) * H + t * 8;
    const __nv_bfloat16* X_row1 = X + static_cast<size_t>(valid_x1 ? (g + 8) : 0) * H + t * 8;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_beg = k_start + warp * 32;
    constexpr int K_STEP = N_WARPS * 32;
    for (int k = k_beg; k < k_end; k += K_STEP) {
        const uint4 w  = gdn_ab_ldg_stream_na_256b_u4(W_row + k, pol);
        const uint4 x0 = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x1 = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + k)) : make_uint4(0u, 0u, 0u, 0u);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(x0.x), "r"(T_MAX > 8 ? x1.x : 0u), "r"(x0.y), "r"(T_MAX > 8 ? x1.y : 0u), "r"(w.x), "r"(w.y));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(x0.z), "r"(T_MAX > 8 ? x1.z : 0u), "r"(x0.w), "r"(T_MAX > 8 ? x1.w : 0u), "r"(w.z), "r"(w.w));
    }

    __shared__ alignas(16) float sm[N_WARPS][T_MAX][8];
    sm[warp][g][t * 2 + 0] = acc[0];
    sm[warp][g][t * 2 + 1] = acc[1];
    if constexpr (T_MAX > 8) {
        sm[warp][g + 8][t * 2 + 0] = acc[2];
        sm[warp][g + 8][t * 2 + 1] = acc[3];
    }
    __syncthreads();

    __shared__ int sh_last;
    if (tid < T_MAX * 8) {
        const int tk = tid >> 3;
        const int rl = tid & 7;
        if (tk < T) {
            const float sum = (sm[0][tk][rl] + sm[1][tk][rl]) + (sm[2][tk][rl] + sm[3][tk][rl]);
            g_gdn_ab_q2_tc_part[sk][is_b][tile_h][tk][rl] = sum;
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t done = atomicAdd(&g_gdn_ab_q2_tc_done[is_b][tile_h], 1u);
        sh_last = (done == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_last) atomicExch(&g_gdn_ab_q2_tc_done[is_b][tile_h], 0u);
    }
    __syncthreads();
    if (sh_last && tid < T_MAX * 8) {
        const int tk = tid >> 3;
        const int rl = tid & 7;
        if (tk < T) {
            float sum = g_gdn_ab_q2_tc_part[0][is_b][tile_h][tk][rl];
            #pragma unroll
            for (int s = 1; s < SK; ++s) sum += g_gdn_ab_q2_tc_part[s][is_b][tile_h][tk][rl];
            const int h = row_base + rl;
            const size_t oidx = static_cast<size_t>(tk) * Hv + h;
            if (!is_b) {
                const float a  = __bfloat162float(__float2bfloat16(sum)) + dt_b;
                const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
                decay_out[oidx] = neg_exp_a * sp;
            } else {
                const float b = __bfloat162float(__float2bfloat16(sum));
                beta_out[oidx] = 1.0f / (1.0f + __expf(-b));
            }
        }
    }
}

// PR #64 Lever Q-2 (`OPTC_QWEN4_GDN_AB_T1_FIX`, default ON = 1):
//   Replaces the under-occupied 64-CTA x 256T `gdn_ab_gemv_gate_y1_t1_kernel` (155.6 us @ T=1)
//   with a 128-CTA (`dim3(Hv, 2, 2)`) x 64T 1-shot `LDG.256` `L2::evict_first` Split-K=2 kernel
//   filling 128/170 SMs with deterministic `sk=0 + sk=1` FP32 reduction (strict TVD=0, 0B spills).
inline bool optc_qwen4_gdn_ab_t1_fix() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_GDN_AB_T1_FIX");
        if (!v || !*v) return false; // Default OFF per RTX 5090 ablation (-0.10%)
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

static __device__ float    g_gdn_ab_q4_t1_part[2][64][2]; // 1 KiB L2-hot Split-K=2 partials
static __device__ uint32_t g_gdn_ab_q4_t1_done[2][64];    // 512 B self-resetting turnstile (zero-init)

__device__ __forceinline__ uint32_t gdn_ab_q4_atom_acqrel_add_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(ptr, val);
#endif
}

__device__ __forceinline__ float gdn_ab_q4_ld_cg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

template <bool H_IS_2048>
__global__ void __launch_bounds__(64, 8) gdn_ab_gemv_gate_qwen4_t1_sk2_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_a,
    const __nv_bfloat16* __restrict__ W_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int Hv, int H
) {
    const int h    = static_cast<int>(blockIdx.x);
    const int is_b = static_cast<int>(blockIdx.y);
    const int sk   = static_cast<int>(blockIdx.z); // 0 or 1
    if (h >= Hv) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..63 (2 warps)
    const int warp = tid >> 5;                      // 0..1
    const int lane = tid & 31;

    const __nv_bfloat16* w_row = (is_b ? W_b : W_a) + static_cast<size_t>(h) * H;
    float acc = 0.0f;

    if constexpr (H_IS_2048) {
        const int col = sk * 1024 + tid * 16;
        const gdn_ab_q2_u32x8 wv = gdn_ab_q2_ldg_evict_256b(w_row + col);
        const gdn_ab_q2_u32x8 xv = gdn_ab_q2_ldg_l2_256b(X + col);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(__uint_as_float(xv.v[i] << 16),         __uint_as_float(wv.v[i] << 16),         acc);
            acc = fmaf(__uint_as_float(xv.v[i] & 0xFFFF0000u), __uint_as_float(wv.v[i] & 0xFFFF0000u), acc);
        }
    } else {
        const int half_H = (H >> 1) & ~15;
        const int k_beg  = (sk == 0) ? 0 : half_H;
        const int k_end  = (sk == 0) ? half_H : H;
        for (int col = k_beg + tid * 16; col < k_end; col += 1024) {
            const gdn_ab_q2_u32x8 wv = gdn_ab_q2_ldg_evict_256b(w_row + col);
            const gdn_ab_q2_u32x8 xv = gdn_ab_q2_ldg_l2_256b(X + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc = fmaf(__uint_as_float(xv.v[i] << 16),         __uint_as_float(wv.v[i] << 16),         acc);
                acc = fmaf(__uint_as_float(xv.v[i] & 0xFFFF0000u), __uint_as_float(wv.v[i] & 0xFFFF0000u), acc);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    __shared__ float sh_w[2];
    if (lane == 0) sh_w[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        const float part_sum = sh_w[0] + sh_w[1];
        g_gdn_ab_q4_t1_part[is_b][h][sk] = part_sum;
        const uint32_t prev = gdn_ab_q4_atom_acqrel_add_u32(&g_gdn_ab_q4_t1_done[is_b][h], 1u);
        if (prev == 1u) {
            // Self-reset turnstile (race-free: all CTAs for (is_b, h) have arrived)
            g_gdn_ab_q4_t1_done[is_b][h] = 0u;
            // Deterministic sk=0 + sk=1 FP32 sum -> strict TVD=0
            const float p0 = (sk == 0) ? part_sum : gdn_ab_q4_ld_cg_f32(&g_gdn_ab_q4_t1_part[is_b][h][0]);
            const float p1 = (sk == 1) ? part_sum : gdn_ab_q4_ld_cg_f32(&g_gdn_ab_q4_t1_part[is_b][h][1]);
            const float sum = p0 + p1;
            if (!is_b) {
                const float neg_exp_a = -__expf(__ldg(A_log + h));
                const float a  = __bfloat162float(__float2bfloat16(sum)) + __ldg(dt_bias + h);
                const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
                decay_out[h] = neg_exp_a * sp;
            } else {
                const float b = __bfloat162float(__float2bfloat16(sum));
                beta_out[h] = 1.0f / (1.0f + __expf(-b));
            }
        }
    }
}

inline void launch_gdn_ab_gemv_gate_fused(
    const __nv_bfloat16* X, const __nv_bfloat16* W_a, const __nv_bfloat16* W_b,
    const float* A_log, const float* dt_bias, float* decay_out, float* beta_out,
    int T, int Hv, int H, cudaStream_t stream = nullptr, bool canonical = false
) {
    const int tc_min_T = optc_use_w8a1_t32() ? 33 : 32;
    if (!canonical && T >= tc_min_T && (Hv % 32 == 0) && (H % 64 == 0)) {
        gdn_ab_tc_prefill_kernel<<<dim3(Hv / 32, (T + 63) / 64), 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
    } else if (!canonical && optc_use_gdn_qsa_dec_q2() && T >= 1 && T <= 16 && Hv > 0 && H > 0 && ((H & 7) == 0)) {
        const bool is_2048 = (H == 2048);
        if (T == 1 && optc_qwen4_gdn_ab_t1_fix() && Hv <= 64 && ((H & 31) == 0)) {
            const dim3 grid(static_cast<unsigned int>(Hv), 2u, 2u);
            if (is_2048) gdn_ab_gemv_gate_qwen4_t1_sk2_kernel<true><<<grid, 64, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, Hv, H);
            else         gdn_ab_gemv_gate_qwen4_t1_sk2_kernel<false><<<grid, 64, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, Hv, H);
        } else if (T == 1 && optc_use_gdn_ab_t1_y1()) {
            const dim3 grid(static_cast<unsigned int>(Hv), 2u);
            if (is_2048) gdn_ab_gemv_gate_y1_t1_kernel<true><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, Hv, H);
            else         gdn_ab_gemv_gate_y1_t1_kernel<false><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, Hv, H);
        } else if (T == 1 && ((H & 15) == 0)) {
            const dim3 grid(static_cast<unsigned int>(Hv), 2u);
            if (is_2048) gdn_ab_gemv_gate_q2_t1_kernel<true><<<grid, 128, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, Hv, H);
            else         gdn_ab_gemv_gate_q2_t1_kernel<false><<<grid, 128, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, Hv, H);
        } else if (optc_use_gdn_conv_x1() && is_2048 && ((T >= 2 && T <= 4) || (T >= 9 && T <= 12))) {
            // Wave X1: Turnstile-free 256T Split-T=4 (64 CTAs @ T=2..4, 192 CTAs @ T=9..12 -> faster @ T=2,4,12 with 0 T=6 regression!)
            const dim3 grid(static_cast<unsigned int>(Hv), 2u, static_cast<unsigned int>((T + 3) / 4));
            gdn_ab_gemv_gate_q2_splitt_256t_kernel<4, true><<<grid, 256, 0, stream>>>(
                X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
        } else if (T <= 4 && is_2048) {
            gdn_ab_gemv_gate_q2_512t_kernel<4><<<dim3(static_cast<unsigned int>(Hv), 2u), 512, 0, stream>>>(
                X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
        } else if (T <= 8) {
            const dim3 grid(static_cast<unsigned int>(Hv), 2u, static_cast<unsigned int>((T + 1) / 2));
            if (is_2048) gdn_ab_gemv_gate_q2_splitt_256t_kernel<2, true><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
            else         gdn_ab_gemv_gate_q2_splitt_256t_kernel<2, false><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
        } else if ((Hv % 8 == 0) && (Hv <= 64) && (H % 2048 == 0)) {
            gdn_ab_gemv_gate_q2_tc_sk16_kernel<16><<<dim3(static_cast<unsigned int>(Hv / 8), 2u, 16u), 128, 0, stream>>>(
                X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
        } else {
            const dim3 grid(static_cast<unsigned int>(Hv), 2u, static_cast<unsigned int>((T + 3) / 4));
            if (is_2048) gdn_ab_gemv_gate_q2_splitt_256t_kernel<4, true><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
            else         gdn_ab_gemv_gate_q2_splitt_256t_kernel<4, false><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
        }
    } else if (!canonical && optc_gdn_ab_fast_tc() && T >= 2 && T <= 8 && Hv > 0 && H > 0 && (Hv % 16 == 0) && (H % 256 == 0)) {
        gdn_ab_tc_small_kernel<<<dim3(Hv / 16, 2), 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
    } else if (!canonical && optc_gdn_ab_dec_i2() && T >= 1 && T <= 8 && Hv > 0 && H > 0 && ((H & 7) == 0)) {
        const bool is_2048 = (H == 2048);
        if (optc_gdn_ab_dec_i2_32cta()) {
            if (T == 1) {
                if (is_2048) gdn_ab_gemv_gate_i2_32cta_kernel<1, true><<<Hv, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
                else         gdn_ab_gemv_gate_i2_32cta_kernel<1, false><<<Hv, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
            } else if (T <= 4) {
                if (is_2048) gdn_ab_gemv_gate_i2_32cta_kernel<4, true><<<Hv, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
                else         gdn_ab_gemv_gate_i2_32cta_kernel<4, false><<<Hv, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
            } else {
                if (is_2048) gdn_ab_gemv_gate_i2_32cta_kernel<8, true><<<Hv, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
                else         gdn_ab_gemv_gate_i2_32cta_kernel<8, false><<<Hv, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
            }
        } else {
            const dim3 grid(static_cast<unsigned int>(Hv), 2u);
            if (T == 1) {
                if (is_2048) gdn_ab_gemv_gate_i2_kernel<1, true><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
                else         gdn_ab_gemv_gate_i2_kernel<1, false><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
            } else if (T <= 4) {
                if (is_2048) gdn_ab_gemv_gate_i2_kernel<4, true><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
                else         gdn_ab_gemv_gate_i2_kernel<4, false><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
            } else if (T <= 8) {
                if (is_2048) gdn_ab_gemv_gate_i2_kernel<8, true><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
                else         gdn_ab_gemv_gate_i2_kernel<8, false><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
            } else {
                if (is_2048) gdn_ab_gemv_gate_i2_kernel<16, true><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
                else         gdn_ab_gemv_gate_i2_kernel<16, false><<<grid, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
            }
        }
    } else if ((canonical || optc_use_w5b4_gdn()) && T >= 5 && (canonical || T < tc_min_T)) {
        gdn_ab_gemv_gate_w5b4_kernel<<<dim3(Hv, (T + 3) / 4), 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
    } else if (T == 1) gdn_ab_gemv_gate_fused_kernel<1><<<Hv, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, Hv, H);
    else if (T == 4)   gdn_ab_gemv_gate_fused_kernel<4><<<Hv, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, Hv, H);
    else if (T == 8)   gdn_ab_gemv_gate_fused_kernel<8><<<Hv, 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, Hv, H);
    else               gdn_ab_gemv_gate_prefill_kernel<<<dim3(Hv, (T + 7) / 8), 256, 0, stream>>>(X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
}

// 4) Layer-1 PLE Host-RAM INT4 N-Gram Dequantizer (Mode 0: ~11.2 GiB resident INT4 host RAM!)
//    Each PLE row (1024 dims) is stored as 512 bytes packed signed INT4 (2 values/byte, [-7..7]) + 16 FP16 scales (g=64)!
//    Total per row = 544 bytes vs 2,048 bytes BF16 -> 3.76x smaller host RAM footprint!
inline void ple_int4_host_gather_pinned(
    const uint8_t* host_ple_q4,      // [N_rows, D_ple / 2] packed INT4 (nibble - 8)
    const uint16_t* host_ple_sc_f16, // [N_rows, D_ple / 64] FP16 scales (stored as uint16 bits)
    const uint64_t* row_indices,     // [T * n_heads] hashed n-gram indices
    __nv_bfloat16* pinned_out,       // [T, D_ple] pinned host buffer ready for async H2D DMA!
    int T, int n_heads, int D_ple
) {
    const int head_dim = D_ple / n_heads;
    const int g_per_row = D_ple / 64;
    for (int t = 0; t < T; ++t) {
        for (int hd = 0; hd < n_heads; ++hd) {
            uint64_t r = row_indices[static_cast<size_t>(t) * n_heads + hd];
            const uint8_t* qrow = host_ple_q4 + r * (D_ple / 2);
            const uint16_t* srow = host_ple_sc_f16 + r * g_per_row;
            int d_beg = hd * head_dim;
            int d_end = d_beg + head_dim;
            for (int d = d_beg; d < d_end; d += 2) {
                uint16_t sb = srow[d >> 6];
                // Fast host FP16 -> FP32 decode
                uint32_t s_sign = (sb & 0x8000u) << 16;
                uint32_t s_exp  = (sb & 0x7C00u) >> 10;
                uint32_t s_man  = (sb & 0x03FFu);
                uint32_t f32_bits = (s_exp == 0) ? s_sign : (s_sign | ((s_exp + 112u) << 23) | (s_man << 13));
                float sc;
                memcpy(&sc, &f32_bits, 4);

                uint8_t byte = qrow[d >> 1];
                int q0 = static_cast<int>(byte & 0xFu) - 8;
                int q1 = static_cast<int>(byte >> 4) - 8;
                pinned_out[static_cast<size_t>(t) * D_ple + d]     = __float2bfloat16(static_cast<float>(q0) * sc);
                pinned_out[static_cast<size_t>(t) * D_ple + d + 1] = __float2bfloat16(static_cast<float>(q1) * sc);
            }
        }
    }
}

inline void launch_embed_to_hc4(const int32_t* ids, const __nv_bfloat16* emb, __nv_bfloat16* X, int T, int H, cudaStream_t st = nullptr) {
    embed_tokens_to_hc4_kernel<<<T, 256, 0, st>>>(ids, emb, X, T, H);
}

inline void launch_gdn_conv1d_silu(
    const __nv_bfloat16* in, __nv_bfloat16* state, const __nv_bfloat16* w, const __nv_bfloat16* b,
    __nv_bfloat16* out, int T, int C, cudaStream_t st = nullptr
) {
    gdn_causal_conv1d_silu_kernel<<<(C + 255) / 256, 256, 0, st>>>(in, state, w, b, out, T, C);
}

// 5) Fused Layer-1 PLE Norm(Key) + Norm(Query) + Gate*Value + Norm(GV) in ONE dim3(T, 4) launch!
//    Replaces 4 separate 4-CTA launches:
//      1) hc_per_stream_rmsnorm(K_in, norm_key, K_norm)
//      2) hc_per_stream_rmsnorm(X_in, norm_query, Q_norm)
//      3) ple_gate_value(K_norm, Q_norm, Val, GV_out)
//      4) hc_per_stream_rmsnorm(GV_out, norm_conv, GVN_out)
//    Exact same math & BF16 intermediate rounding (0-ULP parity), eliminates 3 launches + K_norm/Q_norm/GV_out HBM traffic!
__global__ void ple_norm_gate_norm_kernel(
    const __nv_bfloat16* __restrict__ K_in,      // [T, 4, H] raw projected key (dPleKey)
    const __nv_bfloat16* __restrict__ X_in,      // [T, 4, H] 4-stream residual query (dX)
    const __nv_bfloat16* __restrict__ Val,       // [T, H]    projected value (dPleVal)
    const float* __restrict__ norm_key,          // [4, H]    folded 1.0 + weight
    const float* __restrict__ norm_query,        // [4, H]    folded 1.0 + weight
    const float* __restrict__ norm_conv,         // [4, H]    folded 1.0 + weight
    __nv_bfloat16* __restrict__ GV_out,          // [T, 4, H] dPleGV
    __nv_bfloat16* __restrict__ GVN_out,         // [T, 4, H] dPleGVN / dPleGVN_spec
    int T, int H, float eps = 1e-6f
) {
    const int t = blockIdx.x;
    const int s = blockIdx.y; // 0..3
    if (t >= T || s >= 4) return;
    const int tid = threadIdx.x; // 256 threads (8 warps)
    const size_t base = (static_cast<size_t>(t) * 4 + s) * H;
    const __nv_bfloat16* kr = K_in + base;
    const __nv_bfloat16* qr = X_in + base;
    const __nv_bfloat16* vr = Val + static_cast<size_t>(t) * H;
    const float* gk = norm_key   + static_cast<size_t>(s) * H;
    const float* gq = norm_query + static_cast<size_t>(s) * H;
    const float* gc = norm_conv  + static_cast<size_t>(s) * H;
    __nv_bfloat16* gv_out  = GV_out  + base;
    __nv_bfloat16* gvn_out = GVN_out + base;

    __shared__ float sm_a[8];
    __shared__ float sm_b[8];

    // Pass 1: Dual RMSNorm sum-of-squares for K_in and X_in
    float ss_k = 0.0f;
    float ss_q = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float kf = __bfloat162float(kr[i]);
        const float qf = __bfloat162float(qr[i]);
        ss_k += kf * kf;
        ss_q += qf * qf;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss_k += __shfl_down_sync(0xffffffffu, ss_k, o);
        ss_q += __shfl_down_sync(0xffffffffu, ss_q, o);
    }
    if ((tid & 31) == 0) {
        sm_a[tid >> 5] = ss_k;
        sm_b[tid >> 5] = ss_q;
    }
    __syncthreads();
    if (tid < 32) {
        float vk = (tid < 8) ? sm_a[tid] : 0.0f;
        float vq = (tid < 8) ? sm_b[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            vk += __shfl_down_sync(0xffffffffu, vk, o);
            vq += __shfl_down_sync(0xffffffffu, vq, o);
        }
        if (tid == 0) {
            sm_a[0] = rsqrtf(vk / static_cast<float>(H) + eps);
            sm_b[0] = rsqrtf(vq / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();
    const float inv_k = sm_a[0];
    const float inv_q = sm_b[0];
    __syncthreads();

    // Pass 2: Normed K . Normed Q dot product (matching exact BF16 intermediate rounding!) -> signed_sqrt + sigmoid gate
    float dot = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float kn = __bfloat162float(__float2bfloat16(__bfloat162float(kr[i]) * inv_k * gk[i]));
        const float qn = __bfloat162float(__float2bfloat16(__bfloat162float(qr[i]) * inv_q * gq[i]));
        dot = fmaf(kn, qn, dot);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
    if ((tid & 31) == 0) sm_a[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_a[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) {
            const float g = v * rsqrtf(static_cast<float>(H));
            const float sg = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
            sm_a[0] = 1.0f / (1.0f + __expf(-sg));
        }
    }
    __syncthreads();
    const float gate_sig = sm_a[0];

    // Pass 3: GV_out = bf16(gate_sig * Val) + accumulate sum-of-squares for norm_conv (using disjoint sm_b!)
    float ss_gv = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const __nv_bfloat16 gv_bf = __float2bfloat16(gate_sig * __bfloat162float(vr[i]));
        gv_out[i] = gv_bf;
        const float gv_f = __bfloat162float(gv_bf);
        ss_gv += gv_f * gv_f;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss_gv += __shfl_down_sync(0xffffffffu, ss_gv, o);
    if ((tid & 31) == 0) sm_b[tid >> 5] = ss_gv;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm_b[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) sm_b[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_gv = sm_b[0];

    // Pass 4: GVN_out = bf16(GV_out * inv_gv * norm_conv)
    for (int i = tid; i < H; i += blockDim.x) {
        gvn_out[i] = __float2bfloat16(__bfloat162float(gv_out[i]) * inv_gv * gc[i]);
    }
}

inline void launch_ple_norm_gate_norm(
    const __nv_bfloat16* K_in,
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* Val,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    __nv_bfloat16* GV_out,
    __nv_bfloat16* GVN_out,
    int T, int H, cudaStream_t st = nullptr, float eps = 1e-6f
) {
    if (T <= 0) return;
    ple_norm_gate_norm_kernel<<<dim3(T, 4), 256, 0, st>>>(
        K_in, X_in, Val, norm_key, norm_query, norm_conv, GV_out, GVN_out, T, H, eps);
}

// ============================================================================
// 6) Wave 2D: Exact Tree-16 PLE Dilated Causal Conv1d + Winning-Path State Commit!
//    - `ple_dilated_conv_tree_kernel`: READ-ONLY on `conv_state[C, 12]`, uses precomputed
//      `ple_conv_tap[T * 3]` = `{tap_d1, tap_d2, tap_d3}` (from `TreeVerifyPlan::ple_conv_tap`!):
//        - `tap >= 0` : reads ancestor node's `gv_norm[tap, c]`
//        - `tap <  0` : reads committed history `conv_state[c, 12 + tap]` (`-r` steps before root)
//      Works identically for ANY dilation (d=2, d=3, d=4) matching `ple_dilated_conv_add_kernel` to 0-ULP!
//    - `ple_commit_tree_path_kernel`: Updates `conv_state[C, 12]` along winning path `d_win_nodes[0..n_commit-1]` (0-ULP exact!)
// ============================================================================
__global__ void ple_dilated_conv_tree_kernel(
    const __nv_bfloat16* __restrict__ gv_raw,      // [T, C] (C = 4*H)
    const __nv_bfloat16* __restrict__ gv_norm,     // [T, C]
    const __nv_bfloat16* __restrict__ conv_state,  // [C, 12] (READ-ONLY!)
    const __nv_bfloat16* __restrict__ conv_w,      // [C, 4]
    const int32_t* __restrict__ ple_conv_tap,      // [T, 3] flattened: {t-1*d, t-2*d, t-3*d}
    __nv_bfloat16* __restrict__ X_hc4,             // [T, C] updated in-place: X += gv_raw + silu(conv(gv_norm))!
    int T, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= C || t >= T) return;

    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    const int tap_d1 = ple_conv_tap[t * 3 + 0]; // t - 1*d -> w2
    const int tap_d2 = ple_conv_tap[t * 3 + 1]; // t - 2*d -> w1
    const int tap_d3 = ple_conv_tap[t * 3 + 2]; // t - 3*d -> w0

    const __nv_bfloat16* st = conv_state + static_cast<size_t>(c) * 12;
    auto load_tap = [&](int tap) -> float {
        if (tap >= 0) return __bfloat162float(gv_norm[static_cast<size_t>(tap) * C + c]);
        const int idx = 12 + tap;
        return (idx >= 0 && idx < 12) ? __bfloat162float(st[idx]) : 0.0f;
    };

    const size_t off = static_cast<size_t>(t) * C + c;
    const float x   = __bfloat162float(gv_norm[off]);
    const float h0  = load_tap(tap_d3);
    const float h1  = load_tap(tap_d2);
    const float h2  = load_tap(tap_d1);
    const float y   = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
    const float sy  = y / (1.0f + __expf(-y));
    const float add = __bfloat162float(gv_raw[off]) + sy;
    X_hc4[off]      = __float2bfloat16(__bfloat162float(X_hc4[off]) + add);
}

__global__ void ple_commit_tree_path_kernel(
    const __nv_bfloat16* __restrict__ gv_norm,     // [T_tree, C]
    const int32_t* __restrict__ d_win_nodes,       // [n_commit] winning tree node indices
    __nv_bfloat16* __restrict__ conv_state,        // [C, 12] updated in-place!
    int n_commit, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || n_commit <= 0) return;

    __nv_bfloat16* st = conv_state + static_cast<size_t>(c) * 12;
    if (n_commit >= 12) {
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int node = d_win_nodes[n_commit - 12 + i];
            st[i] = gv_norm[static_cast<size_t>(node) * C + c];
        }
    } else {
        __nv_bfloat16 h[12];
        #pragma unroll
        for (int i = 0; i < 12; ++i) h[i] = st[i];
        for (int k = 0; k < n_commit; ++k) {
            const int node = d_win_nodes[k];
            #pragma unroll
            for (int i = 0; i < 11; ++i) h[i] = h[i + 1];
            h[11] = gv_norm[static_cast<size_t>(node) * C + c];
        }
        #pragma unroll
        for (int i = 0; i < 12; ++i) st[i] = h[i];
    }
}

inline void launch_ple_dilated_conv_tree(
    const __nv_bfloat16* gv_raw,
    const __nv_bfloat16* gv_norm,
    const __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_w,
    const int32_t* ple_conv_tap,
    __nv_bfloat16* X_hc4,
    int T, int C, cudaStream_t st = nullptr
) {
    if (T <= 0 || C <= 0) return;
    ple_dilated_conv_tree_kernel<<<dim3((C + 255) / 256, T), 256, 0, st>>>(
        gv_raw, gv_norm, conv_state, conv_w, ple_conv_tap, X_hc4, T, C);
}

inline void launch_ple_commit_tree_path(
    const __nv_bfloat16* gv_norm,
    const int32_t* d_win_nodes,
    __nv_bfloat16* conv_state,
    int n_commit, int C, cudaStream_t st = nullptr
) {
    if (n_commit <= 0 || C <= 0) return;
    ple_commit_tree_path_kernel<<<(C + 255) / 256, 256, 0, st>>>(
        gv_norm, d_win_nodes, conv_state, n_commit, C);
}

// ============================================================================
// 7) Item #5: GPU-Resident VRAM Zipf Hot-Row PLE Cache Dequantizer (CUDA-Graph Safe, 0B Spills!)
//    Grid: dim3(T, 16), Block: 128 (1 thread per dim d in 0..127 -> coalesced 128B FP8 / 256B BF16).
//    - d_slot_idx[t * 16 + h] >= 0 : VRAM cache HIT -> load fp8 from d_cache_fp8[s * 128 + d]
//    - d_slot_idx[t * 16 + h] <  0 : MISS index mi = -s - 1 -> load fp8 from d_miss_fp8[mi * 128 + d],
//      and if d_promote_slot[mi] >= 0, write-through fp8 into d_cache_fp8[p * 128 + d]!
//    Matches `ple_dequant_fp8_e4m3_kernel` bit-for-bit (0-bit BF16 diff)!
// ============================================================================
__global__ void __launch_bounds__(128) ple_dequant_fp8_vram_cache_kernel(
    uint8_t* __restrict__ d_cache_fp8,           // [total_slots, 128] VRAM hot-row FP8 E4M3 cache
    const int32_t* __restrict__ d_slot_idx,      // [T * 16] >=0 hit slot, <0 miss idx (-s - 1)
    const uint8_t* __restrict__ d_miss_fp8,      // [n_misses, 128] H2D miss FP8 rows
    const int32_t* __restrict__ d_promote_slot,  // [n_misses] >=0 victim VRAM slot to fill, -1 bypass
    float weight_scale,
    __nv_bfloat16* __restrict__ out_bf16,        // [T, 2048] BF16 PLE output
    int T
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;  // 0..15
    const int d = threadIdx.x; // 0..127
    if (t >= T) return;

    const int idx = t * 16 + h;
    const int32_t s = d_slot_idx[idx];
    uint8_t fp8;
    if (s >= 0) {
        fp8 = d_cache_fp8[static_cast<size_t>(s) * 128ULL + static_cast<size_t>(d)];
    } else {
        const int mi = -s - 1;
        fp8 = d_miss_fp8[static_cast<size_t>(mi) * 128ULL + static_cast<size_t>(d)];
        const int32_t p = d_promote_slot[mi];
        if (p >= 0) {
            d_cache_fp8[static_cast<size_t>(p) * 128ULL + static_cast<size_t>(d)] = fp8;
        }
    }

    __nv_fp8_e4m3 f;
    f.__x = fp8;
    out_bf16[static_cast<size_t>(t) * 2048ULL + static_cast<size_t>(h) * 128ULL + static_cast<size_t>(d)] =
        __float2bfloat16(static_cast<float>(f) * weight_scale);
}

inline void launch_ple_dequant_fp8_vram_cache(
    uint8_t* d_cache_fp8,
    const int32_t* d_slot_idx,
    const uint8_t* d_miss_fp8,
    const int32_t* d_promote_slot,
    float weight_scale,
    __nv_bfloat16* d_out_bf16,
    int T,
    cudaStream_t st = nullptr
) {
    if (T <= 0) return;
    ple_dequant_fp8_vram_cache_kernel<<<dim3(T, 16), 128, 0, st>>>(
        d_cache_fp8, d_slot_idx, d_miss_fp8, d_promote_slot, weight_scale, d_out_bf16, T);
}

// ============================================================================
// 8) Wave Z4s (W-3): Zero-Copy Mapped-RAM PLE Wait + FP8 E4M3 -> BF16 Dequantizer (T=1, 1 CTA x 256T, 0B Spills!)
//    - Thread 0 reads `*d_ple_target_seq` (copied pre-L0 by optc_copy_u4_vec_kernel into d_io_packed) and polls
//      mapped host `*d_ple_ready_seq_mapped` via `ld.acquire.sys.global.u64` + `nanosleep.u32 64` + `clock64()`
//      safety guard (~200 ms) so GPU can never hang even on host exception.
//    - After `__syncthreads()`, all 256 threads load 8 FP8 bytes each (coalesced 8B PCIe read via `ld.global.cv.v2.u32`,
//      bypassing L1 so stale cache lines across CUDA Graph replays are impossible) directly from `d_ple_raw_mapped`
//      (zero HBM bounce!) and dequantize into `out_bf16[0..2047]` (0-bit diff vs `ple_dequant_fp8_e4m3_kernel`!).
// ============================================================================
__global__ void __launch_bounds__(256, 1) ple_dequant_fp8_mapped_wait_kernel(
    const uint8_t*  __restrict__ d_ple_raw_mapped,       // [2048] mapped pinned host FP8 E4M3 (8B+ aligned)
    const uint64_t* __restrict__ d_ple_ready_seq_mapped, // [1] mapped pinned host release-stored seq
    const uint64_t* __restrict__ d_ple_target_seq,       // [1] device target seq in d_io_packed
    float weight_scale,
    __nv_bfloat16*  __restrict__ out_bf16,               // [2048] BF16 PLE output
    uint64_t max_wait_cycles
) {
    const int tid = threadIdx.x; // 0..255
    if (tid == 0) {
        const uint64_t target = *d_ple_target_seq;
        if (target != 0ULL) {
            const uint64_t t0 = static_cast<uint64_t>(clock64());
            for (;;) {
                uint64_t cur = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                             : "=l"(cur) : "l"(d_ple_ready_seq_mapped) : "memory");
#else
                cur = *reinterpret_cast<const volatile uint64_t*>(d_ple_ready_seq_mapped);
                __threadfence_system();
#endif
                if (cur >= target) break;
                if (max_wait_cycles > 0ULL && (static_cast<uint64_t>(clock64()) - t0) >= max_wait_cycles) {
                    break;
                }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("nanosleep.u32 64;");
#endif
            }
        }
    }
    __syncthreads();

    const uint8_t* src8 = d_ple_raw_mapped + static_cast<size_t>(tid) * 8ULL;
    uint32_t lo = 0u, hi = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];"
                 : "=r"(lo), "=r"(hi) : "l"(src8) : "memory");
#else
    const volatile uint32_t* p32 = reinterpret_cast<const volatile uint32_t*>(src8);
    lo = p32[0];
    hi = p32[1];
#endif
    uint8_t b[8];
    b[0] = static_cast<uint8_t>(lo);
    b[1] = static_cast<uint8_t>(lo >> 8);
    b[2] = static_cast<uint8_t>(lo >> 16);
    b[3] = static_cast<uint8_t>(lo >> 24);
    b[4] = static_cast<uint8_t>(hi);
    b[5] = static_cast<uint8_t>(hi >> 8);
    b[6] = static_cast<uint8_t>(hi >> 16);
    b[7] = static_cast<uint8_t>(hi >> 24);

    __nv_bfloat16 out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_fp8_e4m3 f;
        f.__x = b[i];
        out[i] = __float2bfloat16(static_cast<float>(f) * weight_scale);
    }
    *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(tid) * 8ULL) =
        *reinterpret_cast<const uint4*>(out);
}

inline void launch_ple_dequant_fp8_mapped_wait(
    const uint8_t* d_ple_raw_mapped,
    const uint64_t* d_ple_ready_seq_mapped,
    const uint64_t* d_ple_target_seq,
    float weight_scale,
    __nv_bfloat16* d_out_bf16,
    uint64_t max_wait_cycles,
    cudaStream_t st = nullptr
) {
    ple_dequant_fp8_mapped_wait_kernel<<<1, 256, 0, st>>>(
        d_ple_raw_mapped, d_ple_ready_seq_mapped, d_ple_target_seq,
        weight_scale, d_out_bf16, max_wait_cycles);
}

} // namespace optc::kernels
