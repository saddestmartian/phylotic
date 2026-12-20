#pragma once
// Phase 2B — Mistral 5 Nano (NemoChonk-Nano-95B-A7B) Blackwell sm_120a Architectural Kernels
// (`kernels/nemochonk_ops.cuh`, namespace `optc::kernels::nemochonk`)
//
// Kernels provided:
//   1. 3-Stream WideResidual (`hc_mult=3`, `H=3072`, `max_forget=0.1`):
//        - `wide_residual_expand`          ([T, H] -> [T, S, H] FP32)
//        - `wide_residual_read_rmsnorm`    (weighted read via `sigmoid(read_logit)` + optional RMSNorm `eps=1e-5`)
//        - `wide_residual_write`           (`gamma = 1 - max_forget * sigmoid(-retention_logit)`, `w = 2 * sigmoid(write_logit)`)
//   2. Gated DeltaProduct (`GDP P=3` Householder, `24Q/24K/24V`, `Dk=128`, `Dv=64`, `conv1d k=4`, gate-first `o_norm`):
//        - `gdp_causal_conv1d_silu`        (decode & prefill, optional snapshot for speculative rollback)
//        - `gdp_decode_fused`              (`T=1..16`, register-resident `S[Dv,Dk]`, CUDA-Graph safe, zero sync, rollback snapshot)
//        - `gdp_prefill_chunked`           (`T>16`, 16-token / 48-step Chunked WY prefill, FP32 recurrence + gate-first `o_norm`)
//   3. Clamped ReLU^2 (`relu(c * tanh(x / c))^2`, `c=16.0`) + Latent-MoE `routed_expert_norm` (`D=768`, `eps=1e-5`):
//        - `clamped_relu2`
//        - `routed_expert_norm`
//        - `latent_moe_reduce_rmsnorm`
//   4. GPU-Resident `E<=512, top-10` Router + CSR Compactor (`nemochonk_router_topk_csr`):
//        - Supports `DS3_SIGMOID_SCORE_BIAS` (Mistral 5 Nano: sigmoid + `router_biases` + `routed_scale=3.16`)
//          AND `SOFTMAX_TOPK` (Qwen 3.8 Flash-Next: softmax top-10), zero CPU-GPU sync, CUDA-Graph safe for decode & prefill.
//   5. NoPE Sparse MQA (`16Q/1KV, HD=256`) + DSA Lightning Indexer (`4H, HD=128, topk=2048, norm_eps=1e-6`):
//        - `dsa_layernorm` / `dsa_knorm_scatter`
//        - `dsa_indexer_score` + `dsa_topk_select` (4-pass radix histogram threshold + deterministic lowest-index tie-break)
//        - `nope_mqa_kv_scatter`           (512-token paged KV: FP16 and/or per-token symmetric K8V8)
//        - `nope_mqa_decode`               (`T=1..16`, split-KV FlashDecode + combine, dense & sparse, FP16 & K8V8)
//        - `nope_mqa_prefill`              (`T>16`, Blackwell `mma.sync.aligned.m16n8k16` FlashAttention, dense & sparse, FP16 & K8V8)
//        - `small_fp16_proj_gemm`          (small unquantized FP16 projections: `beta_proj`, `decay_proj`, `indexer_*`)
//
// Blackwell sm_120a invariants: 0B register spills/stack/lmem (`ptxas -v`), <= 48 KB static SMEM (0B dynamic SMEM).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#if defined(_MSC_VER) && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif
#include <cooperative_groups.h>
#endif
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "ptx_cache_hints.cuh"

namespace optc::kernels::nemochonk {

// ============================================================================
// Common Type Conversion Helpers
// ============================================================================
template <typename T>
__device__ __forceinline__ float to_f32(T v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(v);
    } else {
        return __bfloat162float(v);
    }
}

template <typename T>
__device__ __forceinline__ T from_f32(float v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __float2half_rn(v);
    } else {
        return __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ uint32_t pack_half2_u32(__half lo, __half hi) {
    __half2 h2 = __halves2half2(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t pack_bf162_u32(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    __nv_bfloat162 b2 = __halves2bfloat162(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float v0, float v1) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void f32x2_to_bf16x2_hi_lo(float v0, float v1, uint32_t& hi_u32, uint32_t& lo_u32) {
    const __nv_bfloat162 bh = __floats2bfloat162_rn(v0, v1);
    const float2 fh = __bfloat1622float2(bh);
    const __nv_bfloat162 bl = __floats2bfloat162_rn(v0 - fh.x, v1 - fh.y);
    hi_u32 = *reinterpret_cast<const uint32_t*>(&bh);
    lo_u32 = *reinterpret_cast<const uint32_t*>(&bl);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float tanh_approx_f32(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Upward power-of-two UE8M0 exponent byte for FP8 E4M3 quantization (max finite E4M3 = 448.0).
// Clamped to [1, 253] so both scale = 2^(e-127) and inv_scale = 2^(127-e) are exact normal FP32 powers of two.
__device__ __forceinline__ uint8_t ue8m0_ceil_exp_from_amax_e4m3(float amax) {
    const float raw = fmaxf(amax * (1.0f / 448.0f), 1.17549435e-38f);
    const uint32_t bits = __float_as_uint(raw);
    const uint32_t ceil_exp = ((bits + 0x007FFFFFu) & 0x7F800000u) >> 23;
    const uint32_t clamped = (ceil_exp < 1u) ? 1u : ((ceil_exp > 253u) ? 253u : ceil_exp);
    return static_cast<uint8_t>(clamped);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t exp_u8) {
    return __uint_as_float(static_cast<uint32_t>(exp_u8) << 23);
}

__device__ __forceinline__ float ue8m0_inv_to_f32(uint8_t exp_u8) {
    return __uint_as_float((254u - static_cast<uint32_t>(exp_u8)) << 23);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_u16(float v0, float v1) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4_u32(float v0, float v1, float v2, float v3) {
    const uint32_t lo = static_cast<uint32_t>(f32x2_to_e4m3x2_u16(v0, v1));
    const uint32_t hi = static_cast<uint32_t>(f32x2_to_e4m3x2_u16(v2, v3));
    return lo | (hi << 16);
}

// ============================================================================
// 1. 3-Stream WideResidual (`hc_mult=3`, `H=3072`, `max_forget=0.1`)
// ============================================================================
template <typename InT>
__global__ __launch_bounds__(256)
void wide_residual_expand_kernel(
    const InT* __restrict__ x_in,   // [T, H]
    float* __restrict__ streams,    // [T, S, H] FP32
    int T, int S, int H
) {
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (t >= T || d >= H) return;
    const float v = to_f32(x_in[static_cast<size_t>(t) * H + d]);
    for (int s = 0; s < S; ++s) {
        streams[(static_cast<size_t>(t) * S + s) * H + d] = v;
    }
}

template <typename InT>
inline void wide_residual_expand(
    const InT* x_in, float* streams,
    int T, int S, int H, cudaStream_t stream = nullptr
) {
    dim3 grid((H + 255) / 256, T);
    wide_residual_expand_kernel<InT><<<grid, 256, 0, stream>>>(x_in, streams, T, S, H);
}

// Fused 3-Stream WideResidual weighted read + optional RMSNorm (`eps=1e-5`).
// Supports `use_write=false` sites (`shortcut_moe_reader`, `wide_residual_readout`) identically.
// When `rmsnorm_weight == nullptr`, performs weighted stream read without RMSNorm.
template <typename OutT, int S_FIXED = 3>
__global__ __launch_bounds__(256)
void wide_residual_read_rmsnorm_kernel(
    const float* __restrict__ streams,        // [T, S, H] FP32
    const float* __restrict__ read_logit,     // [S] FP32
    const float* __restrict__ rmsnorm_weight, // [H] FP32 (nullptr -> skip RMSNorm)
    OutT* __restrict__ out,                   // [T, H]
    int T, int H, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float a0 = sigmoid_f32(read_logit[0]);
    float a1 = (S_FIXED > 1) ? sigmoid_f32(read_logit[1]) : 0.0f;
    float a2 = (S_FIXED > 2) ? sigmoid_f32(read_logit[2]) : 0.0f;

    const float* s0_ptr = streams + (static_cast<size_t>(t) * S_FIXED + 0) * H;
    const float* s1_ptr = streams + (static_cast<size_t>(t) * S_FIXED + 1) * H;
    const float* s2_ptr = streams + (static_cast<size_t>(t) * S_FIXED + 2) * H;
    OutT* out_row = out + static_cast<size_t>(t) * H;

    __shared__ float sh_red[8];

    // Fast 1-pass register-cached path for H == 3072 (exact Nano hidden size: 3 float4s/thread = 12 floats!)
    if (H == 3072 && S_FIXED == 3) {
        const int idx0 = tid * 4;
        const int idx1 = (tid + 256) * 4;
        const int idx2 = (tid + 512) * 4;

        auto mix4 = [&](int idx) -> float4 {
            const float4 v0 = *reinterpret_cast<const float4*>(s0_ptr + idx);
            const float4 v1 = *reinterpret_cast<const float4*>(s1_ptr + idx);
            const float4 v2 = *reinterpret_cast<const float4*>(s2_ptr + idx);
            return make_float4(
                fmaf(a0, v0.x, fmaf(a1, v1.x, a2 * v2.x)),
                fmaf(a0, v0.y, fmaf(a1, v1.y, a2 * v2.y)),
                fmaf(a0, v0.z, fmaf(a1, v1.z, a2 * v2.z)),
                fmaf(a0, v0.w, fmaf(a1, v1.w, a2 * v2.w))
            );
        };

        float4 y0 = mix4(idx0);
        float4 y1 = mix4(idx1);
        float4 y2 = mix4(idx2);

        if (rmsnorm_weight != nullptr) {
            float ss = 0.0f;
            ss = fmaf(y0.x, y0.x, ss); ss = fmaf(y0.y, y0.y, ss);
            ss = fmaf(y0.z, y0.z, ss); ss = fmaf(y0.w, y0.w, ss);
            ss = fmaf(y1.x, y1.x, ss); ss = fmaf(y1.y, y1.y, ss);
            ss = fmaf(y1.z, y1.z, ss); ss = fmaf(y1.w, y1.w, ss);
            ss = fmaf(y2.x, y2.x, ss); ss = fmaf(y2.y, y2.y, ss);
            ss = fmaf(y2.z, y2.z, ss); ss = fmaf(y2.w, y2.w, ss);

            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lane == 0) sh_red[warp] = ss;
            __syncthreads();
            if (warp == 0) {
                float s = (lane < 8) ? sh_red[lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
                if (lane == 0) sh_red[0] = rsqrtf(s * (1.0f / 3072.0f) + eps);
            }
            __syncthreads();
            const float inv = sh_red[0];

            auto store_norm4 = [&](int idx, float4 y) {
                const float4 g = *reinterpret_cast<const float4*>(rmsnorm_weight + idx);
                const float r0 = y.x * inv * g.x;
                const float r1 = y.y * inv * g.y;
                const float r2 = y.z * inv * g.z;
                const float r3 = y.w * inv * g.w;
                if constexpr (std::is_same_v<OutT, __half>) {
                    uint2 raw;
                    auto* h2 = reinterpret_cast<__half2*>(&raw);
                    h2[0] = __floats2half2_rn(r0, r1);
                    h2[1] = __floats2half2_rn(r2, r3);
                    *reinterpret_cast<uint2*>(out_row + idx) = raw;
                } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    uint2 raw;
                    auto* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
                    b2[0] = __floats2bfloat162_rn(r0, r1);
                    b2[1] = __floats2bfloat162_rn(r2, r3);
                    *reinterpret_cast<uint2*>(out_row + idx) = raw;
                } else {
                    *reinterpret_cast<float4*>(out_row + idx) = make_float4(r0, r1, r2, r3);
                }
            };
            store_norm4(idx0, y0);
            store_norm4(idx1, y1);
            store_norm4(idx2, y2);
        } else {
            auto store_raw4 = [&](int idx, float4 y) {
                if constexpr (std::is_same_v<OutT, __half>) {
                    uint2 raw;
                    auto* h2 = reinterpret_cast<__half2*>(&raw);
                    h2[0] = __floats2half2_rn(y.x, y.y);
                    h2[1] = __floats2half2_rn(y.z, y.w);
                    *reinterpret_cast<uint2*>(out_row + idx) = raw;
                } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    uint2 raw;
                    auto* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
                    b2[0] = __floats2bfloat162_rn(y.x, y.y);
                    b2[1] = __floats2bfloat162_rn(y.z, y.w);
                    *reinterpret_cast<uint2*>(out_row + idx) = raw;
                } else {
                    *reinterpret_cast<float4*>(out_row + idx) = y;
                }
            };
            store_raw4(idx0, y0);
            store_raw4(idx1, y1);
            store_raw4(idx2, y2);
        }
        return;
    }

    // General path for arbitrary H (e.g. mini test H=256 or Flash-Next H=2560)
    float inv = 1.0f;
    if (rmsnorm_weight != nullptr) {
        float ss = 0.0f;
        for (int d = tid; d < H; d += 256) {
            float y = a0 * s0_ptr[d];
            if constexpr (S_FIXED > 1) y = fmaf(a1, s1_ptr[d], y);
            if constexpr (S_FIXED > 2) y = fmaf(a2, s2_ptr[d], y);
            ss = fmaf(y, y, ss);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            if (lane == 0) sh_red[0] = rsqrtf(s / static_cast<float>(H) + eps);
        }
        __syncthreads();
        inv = sh_red[0];
    }
    for (int d = tid; d < H; d += 256) {
        float y = a0 * s0_ptr[d];
        if constexpr (S_FIXED > 1) y = fmaf(a1, s1_ptr[d], y);
        if constexpr (S_FIXED > 2) y = fmaf(a2, s2_ptr[d], y);
        if (rmsnorm_weight != nullptr) y = y * inv * rmsnorm_weight[d];
        out_row[d] = from_f32<OutT>(y);
    }
}

template <typename OutT = __half>
inline void wide_residual_read_rmsnorm(
    const float* streams,
    const float* read_logit,
    const float* rmsnorm_weight,
    OutT* out,
    int T, int H,
    float eps = 1e-5f,
    cudaStream_t stream = nullptr
) {
    wide_residual_read_rmsnorm_kernel<OutT, 3><<<T, 256, 0, stream>>>(
        streams, read_logit, rmsnorm_weight, out, T, H, eps);
}

// WideResidual write: streams_out[t, s, d] = gamma[s] * streams_in[t, s, d] + w[s] * (update[t, d] + update_add[t, d])
// where w[s] = 2 * sigmoid(write_logit[s]), gamma[s] = 1 - max_forget * sigmoid(-retention_logit[s]).
// `streams_out` may alias `streams_in` for in-place updates; `update_add` is optional (nullptr to skip).
template <typename UpdT, typename AddT = float, int S_FIXED = 3>
__global__ __launch_bounds__(256)
void wide_residual_write_kernel(
    const float* __restrict__ streams_in,       // [T, S, H] FP32
    float* __restrict__ streams_out,            // [T, S, H] FP32 (may alias streams_in)
    const UpdT* __restrict__ update,            // [T, H]
    const AddT* __restrict__ update_add,        // optional [T, H] (e.g. shared expert output)
    const float* __restrict__ write_logit,      // [S] FP32
    const float* __restrict__ retention_logit,  // [S] FP32
    int T, int H, float max_forget
) {
    const int t = static_cast<int>(blockIdx.y);
    const int d_base = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
    if (t >= T || d_base >= H) return;

    const float w0 = 2.0f * sigmoid_f32(write_logit[0]);
    const float w1 = (S_FIXED > 1) ? (2.0f * sigmoid_f32(write_logit[1])) : 0.0f;
    const float w2 = (S_FIXED > 2) ? (2.0f * sigmoid_f32(write_logit[2])) : 0.0f;

    const float g0 = 1.0f - max_forget * sigmoid_f32(-retention_logit[0]);
    const float g1 = (S_FIXED > 1) ? (1.0f - max_forget * sigmoid_f32(-retention_logit[1])) : 1.0f;
    const float g2 = (S_FIXED > 2) ? (1.0f - max_forget * sigmoid_f32(-retention_logit[2])) : 1.0f;

    const size_t t_off = static_cast<size_t>(t) * H;

    if (d_base + 4 <= H) {
        auto load4_f32 = [](const auto* ptr) -> float4 {
            using ElemT = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
            if constexpr (std::is_same_v<ElemT, __half>) {
                const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
                const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
                const float2 f0 = __half22float2(h2[0]);
                const float2 f1 = __half22float2(h2[1]);
                return make_float4(f0.x, f0.y, f1.x, f1.y);
            } else if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
                const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 f0 = __bfloat1622float2(b2[0]);
                const float2 f1 = __bfloat1622float2(b2[1]);
                return make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                return *reinterpret_cast<const float4*>(ptr);
            }
        };
        float4 uv = load4_f32(update + t_off + d_base);
        if (update_add != nullptr) {
            const float4 av = load4_f32(update_add + t_off + d_base);
            uv.x += av.x; uv.y += av.y; uv.z += av.z; uv.w += av.w;
        }
        const float u0 = uv.x, u1 = uv.y, u2 = uv.z, u3 = uv.w;
        auto upd_stream = [&](int s, float g, float w) {
            const size_t off = (static_cast<size_t>(t) * S_FIXED + s) * H + d_base;
            const float4 x = *reinterpret_cast<const float4*>(streams_in + off);
            const float4 r = make_float4(
                fmaf(g, x.x, w * u0),
                fmaf(g, x.y, w * u1),
                fmaf(g, x.z, w * u2),
                fmaf(g, x.w, w * u3)
            );
            *reinterpret_cast<float4*>(streams_out + off) = r;
        };
        upd_stream(0, g0, w0);
        if constexpr (S_FIXED > 1) upd_stream(1, g1, w1);
        if constexpr (S_FIXED > 2) upd_stream(2, g2, w2);
    } else {
        for (int d = d_base; d < H; ++d) {
            float u = to_f32(update[t_off + d]);
            if (update_add != nullptr) u += to_f32(update_add[t_off + d]);
            const size_t off0 = (static_cast<size_t>(t) * S_FIXED + 0) * H + d;
            streams_out[off0] = fmaf(g0, streams_in[off0], w0 * u);
            if constexpr (S_FIXED > 1) {
                const size_t off1 = (static_cast<size_t>(t) * S_FIXED + 1) * H + d;
                streams_out[off1] = fmaf(g1, streams_in[off1], w1 * u);
            }
            if constexpr (S_FIXED > 2) {
                const size_t off2 = (static_cast<size_t>(t) * S_FIXED + 2) * H + d;
                streams_out[off2] = fmaf(g2, streams_in[off2], w2 * u);
            }
        }
    }
}

template <typename UpdT = float, typename AddT = float>
inline void wide_residual_write(
    const float* streams_in,
    float* streams_out,
    const UpdT* update,
    const float* write_logit,
    const float* retention_logit,
    int T, int H,
    float max_forget = 0.1f,
    const AddT* update_add = nullptr,
    cudaStream_t stream = nullptr
) {
    const int n4 = (H + 3) / 4;
    dim3 grid((n4 + 255) / 256, T);
    wide_residual_write_kernel<UpdT, AddT, 3><<<grid, 256, 0, stream>>>(
        streams_in, streams_out, update, update_add, write_logit, retention_logit, T, H, max_forget);
}

// Helper: vectorized 4-element load -> float4 and float4 -> vectorized store for WideResidual fused kernels
template <typename ElemT>
__device__ __forceinline__ float4 wr_load4_f32(const ElemT* ptr) {
    if constexpr (std::is_same_v<ElemT, __half>) {
        const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
        const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        return *reinterpret_cast<const float4*>(ptr);
    }
}

template <typename OutT>
__device__ __forceinline__ void wr_store4_f32(OutT* dst, float r0, float r1, float r2, float r3) {
    if constexpr (std::is_same_v<OutT, __half>) {
        uint2 raw;
        auto* h2 = reinterpret_cast<__half2*>(&raw);
        h2[0] = __floats2half2_rn(r0, r1);
        h2[1] = __floats2half2_rn(r2, r3);
        *reinterpret_cast<uint2*>(dst) = raw;
    } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        uint2 raw;
        auto* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
        b2[0] = __floats2bfloat162_rn(r0, r1);
        b2[1] = __floats2bfloat162_rn(r2, r3);
        *reinterpret_cast<uint2*>(dst) = raw;
    } else {
        *reinterpret_cast<float4*>(dst) = make_float4(r0, r1, r2, r3);
    }
}

// Fused 3-Stream WideResidual Dual Read + RMSNorm (e.g. Attention + Shortcut-MoE pre-attention read in 1 launch!).
// Reads `streams[t, 0..2, :]` ONCE into registers and produces BOTH `(out_a, out_b)`.
template <typename OutT, int S_FIXED = 3>
__global__ __launch_bounds__(256)
void wide_residual_dual_read_rmsnorm_kernel(
    const float* __restrict__ streams,          // [T, S, H] FP32
    const float* __restrict__ read_logit_a,     // [S] FP32
    const float* __restrict__ rmsnorm_w_a,      // [H] FP32 (nullptr -> raw read)
    OutT* __restrict__ out_a,                   // [T, H]
    const float* __restrict__ read_logit_b,     // [S] FP32
    const float* __restrict__ rmsnorm_w_b,      // [H] FP32 (nullptr -> raw read)
    OutT* __restrict__ out_b,                   // [T, H]
    int T, int H, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float a0 = sigmoid_f32(read_logit_a[0]);
    const float a1 = (S_FIXED > 1) ? sigmoid_f32(read_logit_a[1]) : 0.0f;
    const float a2 = (S_FIXED > 2) ? sigmoid_f32(read_logit_a[2]) : 0.0f;

    const float b0 = sigmoid_f32(read_logit_b[0]);
    const float b1 = (S_FIXED > 1) ? sigmoid_f32(read_logit_b[1]) : 0.0f;
    const float b2 = (S_FIXED > 2) ? sigmoid_f32(read_logit_b[2]) : 0.0f;

    const float* s0_ptr = streams + (static_cast<size_t>(t) * S_FIXED + 0) * H;
    const float* s1_ptr = streams + (static_cast<size_t>(t) * S_FIXED + 1) * H;
    const float* s2_ptr = streams + (static_cast<size_t>(t) * S_FIXED + 2) * H;
    OutT* out_a_row = out_a + static_cast<size_t>(t) * H;
    OutT* out_b_row = out_b + static_cast<size_t>(t) * H;

    __shared__ float sh_red_a[8];
    __shared__ float sh_red_b[8];

    if (H == 3072 && S_FIXED == 3) {
        const int idx0 = tid * 4;
        const int idx1 = (tid + 256) * 4;
        const int idx2 = (tid + 512) * 4;

        auto load_mix = [&](int idx, float4& ya, float4& yb) {
            const float4 v0 = *reinterpret_cast<const float4*>(s0_ptr + idx);
            const float4 v1 = *reinterpret_cast<const float4*>(s1_ptr + idx);
            const float4 v2 = *reinterpret_cast<const float4*>(s2_ptr + idx);
            ya = make_float4(
                fmaf(a0, v0.x, fmaf(a1, v1.x, a2 * v2.x)),
                fmaf(a0, v0.y, fmaf(a1, v1.y, a2 * v2.y)),
                fmaf(a0, v0.z, fmaf(a1, v1.z, a2 * v2.z)),
                fmaf(a0, v0.w, fmaf(a1, v1.w, a2 * v2.w)));
            yb = make_float4(
                fmaf(b0, v0.x, fmaf(b1, v1.x, b2 * v2.x)),
                fmaf(b0, v0.y, fmaf(b1, v1.y, b2 * v2.y)),
                fmaf(b0, v0.z, fmaf(b1, v1.z, b2 * v2.z)),
                fmaf(b0, v0.w, fmaf(b1, v1.w, b2 * v2.w)));
        };

        float4 ya0, ya1, ya2, yb0, yb1, yb2;
        load_mix(idx0, ya0, yb0);
        load_mix(idx1, ya1, yb1);
        load_mix(idx2, ya2, yb2);

        float inv_a = 1.0f, inv_b = 1.0f;
        if (rmsnorm_w_a != nullptr || rmsnorm_w_b != nullptr) {
            float ssa = 0.0f, ssb = 0.0f;
            if (rmsnorm_w_a != nullptr) {
                ssa = fmaf(ya0.x, ya0.x, ssa); ssa = fmaf(ya0.y, ya0.y, ssa);
                ssa = fmaf(ya0.z, ya0.z, ssa); ssa = fmaf(ya0.w, ya0.w, ssa);
                ssa = fmaf(ya1.x, ya1.x, ssa); ssa = fmaf(ya1.y, ya1.y, ssa);
                ssa = fmaf(ya1.z, ya1.z, ssa); ssa = fmaf(ya1.w, ya1.w, ssa);
                ssa = fmaf(ya2.x, ya2.x, ssa); ssa = fmaf(ya2.y, ya2.y, ssa);
                ssa = fmaf(ya2.z, ya2.z, ssa); ssa = fmaf(ya2.w, ya2.w, ssa);
            }
            if (rmsnorm_w_b != nullptr) {
                ssb = fmaf(yb0.x, yb0.x, ssb); ssb = fmaf(yb0.y, yb0.y, ssb);
                ssb = fmaf(yb0.z, yb0.z, ssb); ssb = fmaf(yb0.w, yb0.w, ssb);
                ssb = fmaf(yb1.x, yb1.x, ssb); ssb = fmaf(yb1.y, yb1.y, ssb);
                ssb = fmaf(yb1.z, yb1.z, ssb); ssb = fmaf(yb1.w, yb1.w, ssb);
                ssb = fmaf(yb2.x, yb2.x, ssb); ssb = fmaf(yb2.y, yb2.y, ssb);
                ssb = fmaf(yb2.z, yb2.z, ssb); ssb = fmaf(yb2.w, yb2.w, ssb);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                ssa += __shfl_down_sync(0xffffffffu, ssa, o);
                ssb += __shfl_down_sync(0xffffffffu, ssb, o);
            }
            if (lane == 0) { sh_red_a[warp] = ssa; sh_red_b[warp] = ssb; }
            __syncthreads();
            if (warp == 0) {
                float sa = (lane < 8) ? sh_red_a[lane] : 0.0f;
                float sb = (lane < 8) ? sh_red_b[lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    sa += __shfl_down_sync(0xffffffffu, sa, o);
                    sb += __shfl_down_sync(0xffffffffu, sb, o);
                }
                if (lane == 0) {
                    sh_red_a[0] = rsqrtf(sa * (1.0f / 3072.0f) + eps);
                    sh_red_b[0] = rsqrtf(sb * (1.0f / 3072.0f) + eps);
                }
            }
            __syncthreads();
            inv_a = sh_red_a[0];
            inv_b = sh_red_b[0];
        }

        auto emit4 = [&](OutT* dst_row, const float* w_ptr, int idx, float4 y, float inv) {
            if (w_ptr != nullptr) {
                const float4 g = *reinterpret_cast<const float4*>(w_ptr + idx);
                wr_store4_f32(dst_row + idx, y.x * inv * g.x, y.y * inv * g.y, y.z * inv * g.z, y.w * inv * g.w);
            } else {
                wr_store4_f32(dst_row + idx, y.x, y.y, y.z, y.w);
            }
        };
        emit4(out_a_row, rmsnorm_w_a, idx0, ya0, inv_a);
        emit4(out_a_row, rmsnorm_w_a, idx1, ya1, inv_a);
        emit4(out_a_row, rmsnorm_w_a, idx2, ya2, inv_a);
        emit4(out_b_row, rmsnorm_w_b, idx0, yb0, inv_b);
        emit4(out_b_row, rmsnorm_w_b, idx1, yb1, inv_b);
        emit4(out_b_row, rmsnorm_w_b, idx2, yb2, inv_b);
        return;
    }

    // General path for arbitrary H
    float inv_a = 1.0f, inv_b = 1.0f;
    if (rmsnorm_w_a != nullptr || rmsnorm_w_b != nullptr) {
        float ssa = 0.0f, ssb = 0.0f;
        for (int d = tid; d < H; d += 256) {
            const float v0 = s0_ptr[d];
            const float v1 = (S_FIXED > 1) ? s1_ptr[d] : 0.0f;
            const float v2 = (S_FIXED > 2) ? s2_ptr[d] : 0.0f;
            if (rmsnorm_w_a != nullptr) {
                const float ya = fmaf(a0, v0, fmaf(a1, v1, a2 * v2));
                ssa = fmaf(ya, ya, ssa);
            }
            if (rmsnorm_w_b != nullptr) {
                const float yb = fmaf(b0, v0, fmaf(b1, v1, b2 * v2));
                ssb = fmaf(yb, yb, ssb);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ssa += __shfl_down_sync(0xffffffffu, ssa, o);
            ssb += __shfl_down_sync(0xffffffffu, ssb, o);
        }
        if (lane == 0) { sh_red_a[warp] = ssa; sh_red_b[warp] = ssb; }
        __syncthreads();
        if (warp == 0) {
            float sa = (lane < 8) ? sh_red_a[lane] : 0.0f;
            float sb = (lane < 8) ? sh_red_b[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                sa += __shfl_down_sync(0xffffffffu, sa, o);
                sb += __shfl_down_sync(0xffffffffu, sb, o);
            }
            if (lane == 0) {
                sh_red_a[0] = rsqrtf(sa / static_cast<float>(H) + eps);
                sh_red_b[0] = rsqrtf(sb / static_cast<float>(H) + eps);
            }
        }
        __syncthreads();
        inv_a = sh_red_a[0];
        inv_b = sh_red_b[0];
    }
    for (int d = tid; d < H; d += 256) {
        const float v0 = s0_ptr[d];
        const float v1 = (S_FIXED > 1) ? s1_ptr[d] : 0.0f;
        const float v2 = (S_FIXED > 2) ? s2_ptr[d] : 0.0f;
        float ya = fmaf(a0, v0, fmaf(a1, v1, a2 * v2));
        float yb = fmaf(b0, v0, fmaf(b1, v1, b2 * v2));
        if (rmsnorm_w_a != nullptr) ya = ya * inv_a * rmsnorm_w_a[d];
        if (rmsnorm_w_b != nullptr) yb = yb * inv_b * rmsnorm_w_b[d];
        out_a_row[d] = from_f32<OutT>(ya);
        out_b_row[d] = from_f32<OutT>(yb);
    }
}

template <typename OutT = __half>
inline void wide_residual_dual_read_rmsnorm(
    const float* streams,
    const float* read_logit_a, const float* rmsnorm_w_a, OutT* out_a,
    const float* read_logit_b, const float* rmsnorm_w_b, OutT* out_b,
    int T, int H,
    float eps = 1e-5f,
    cudaStream_t stream = nullptr
) {
    wide_residual_dual_read_rmsnorm_kernel<OutT, 3><<<T, 256, 0, stream>>>(
        streams, read_logit_a, rmsnorm_w_a, out_a, read_logit_b, rmsnorm_w_b, out_b, T, H, eps);
}

// Fused WideResidual Write + Read (+ optional RMSNorm) across a sublayer/layer boundary in 1 launch!
// Updates `streams_out` (may alias `streams_in`) AND immediately computes `out` from the updated streams
// in registers (ZERO extra HBM round-trip!). Supports optional `update_add` and `rmsnorm_weight == nullptr`.
template <typename UpdT, typename AddT, typename OutT, bool DUAL_READ, int S_FIXED = 3>
__global__ __launch_bounds__(256)
void wide_residual_write_then_read_rmsnorm_kernel(
    const float* __restrict__ streams_in,       // [T, S, H] FP32
    float* __restrict__ streams_out,            // [T, S, H] FP32 (may alias streams_in)
    const UpdT* __restrict__ update,            // [T, H]
    const AddT* __restrict__ update_add,        // optional [T, H]
    const float* __restrict__ write_logit,      // [S] FP32
    const float* __restrict__ retention_logit,  // [S] FP32
    const float* __restrict__ read_logit_a,     // [S] FP32
    const float* __restrict__ rmsnorm_w_a,      // [H] FP32 (nullptr -> raw read)
    OutT* __restrict__ out_a,                   // [T, H]
    const float* __restrict__ read_logit_b,     // [S] FP32 (only when DUAL_READ)
    const float* __restrict__ rmsnorm_w_b,      // [H] FP32 (only when DUAL_READ)
    OutT* __restrict__ out_b,                   // [T, H] (only when DUAL_READ)
    int T, int H, float max_forget, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float w0 = 2.0f * sigmoid_f32(write_logit[0]);
    const float w1 = (S_FIXED > 1) ? (2.0f * sigmoid_f32(write_logit[1])) : 0.0f;
    const float w2 = (S_FIXED > 2) ? (2.0f * sigmoid_f32(write_logit[2])) : 0.0f;

    const float g0 = 1.0f - max_forget * sigmoid_f32(-retention_logit[0]);
    const float g1 = (S_FIXED > 1) ? (1.0f - max_forget * sigmoid_f32(-retention_logit[1])) : 1.0f;
    const float g2 = (S_FIXED > 2) ? (1.0f - max_forget * sigmoid_f32(-retention_logit[2])) : 1.0f;

    const float a0 = sigmoid_f32(read_logit_a[0]);
    const float a1 = (S_FIXED > 1) ? sigmoid_f32(read_logit_a[1]) : 0.0f;
    const float a2 = (S_FIXED > 2) ? sigmoid_f32(read_logit_a[2]) : 0.0f;

    const float b0 = DUAL_READ ? sigmoid_f32(read_logit_b[0]) : 0.0f;
    const float b1 = (DUAL_READ && S_FIXED > 1) ? sigmoid_f32(read_logit_b[1]) : 0.0f;
    const float b2 = (DUAL_READ && S_FIXED > 2) ? sigmoid_f32(read_logit_b[2]) : 0.0f;

    const size_t t_off = static_cast<size_t>(t) * H;
    const float* s0_in  = streams_in  + (static_cast<size_t>(t) * S_FIXED + 0) * H;
    const float* s1_in  = streams_in  + (static_cast<size_t>(t) * S_FIXED + 1) * H;
    const float* s2_in  = streams_in  + (static_cast<size_t>(t) * S_FIXED + 2) * H;
    float*       s0_out = streams_out + (static_cast<size_t>(t) * S_FIXED + 0) * H;
    float*       s1_out = streams_out + (static_cast<size_t>(t) * S_FIXED + 1) * H;
    float*       s2_out = streams_out + (static_cast<size_t>(t) * S_FIXED + 2) * H;
    OutT* out_a_row = out_a + t_off;
    OutT* out_b_row = DUAL_READ ? (out_b + t_off) : nullptr;

    __shared__ float sh_red_a[8];
    __shared__ float sh_red_b[8];

    if (H == 3072 && S_FIXED == 3) {
        const int idx0 = tid * 4;
        const int idx1 = (tid + 256) * 4;
        const int idx2 = (tid + 512) * 4;

        auto upd_and_mix = [&](int idx, float4& ya, float4& yb) {
            float4 uv = wr_load4_f32(update + t_off + idx);
            if (update_add != nullptr) {
                const float4 av = wr_load4_f32(update_add + t_off + idx);
                uv.x += av.x; uv.y += av.y; uv.z += av.z; uv.w += av.w;
            }
            const float4 x0 = *reinterpret_cast<const float4*>(s0_in + idx);
            const float4 x1 = *reinterpret_cast<const float4*>(s1_in + idx);
            const float4 x2 = *reinterpret_cast<const float4*>(s2_in + idx);
            const float4 n0 = make_float4(fmaf(g0, x0.x, w0 * uv.x), fmaf(g0, x0.y, w0 * uv.y),
                                          fmaf(g0, x0.z, w0 * uv.z), fmaf(g0, x0.w, w0 * uv.w));
            const float4 n1 = make_float4(fmaf(g1, x1.x, w1 * uv.x), fmaf(g1, x1.y, w1 * uv.y),
                                          fmaf(g1, x1.z, w1 * uv.z), fmaf(g1, x1.w, w1 * uv.w));
            const float4 n2 = make_float4(fmaf(g2, x2.x, w2 * uv.x), fmaf(g2, x2.y, w2 * uv.y),
                                          fmaf(g2, x2.z, w2 * uv.z), fmaf(g2, x2.w, w2 * uv.w));
            *reinterpret_cast<float4*>(s0_out + idx) = n0;
            *reinterpret_cast<float4*>(s1_out + idx) = n1;
            *reinterpret_cast<float4*>(s2_out + idx) = n2;
            ya = make_float4(
                fmaf(a0, n0.x, fmaf(a1, n1.x, a2 * n2.x)),
                fmaf(a0, n0.y, fmaf(a1, n1.y, a2 * n2.y)),
                fmaf(a0, n0.z, fmaf(a1, n1.z, a2 * n2.z)),
                fmaf(a0, n0.w, fmaf(a1, n1.w, a2 * n2.w)));
            if constexpr (DUAL_READ) {
                yb = make_float4(
                    fmaf(b0, n0.x, fmaf(b1, n1.x, b2 * n2.x)),
                    fmaf(b0, n0.y, fmaf(b1, n1.y, b2 * n2.y)),
                    fmaf(b0, n0.z, fmaf(b1, n1.z, b2 * n2.z)),
                    fmaf(b0, n0.w, fmaf(b1, n1.w, b2 * n2.w)));
            }
        };

        float4 ya0, ya1, ya2;
        float4 yb0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 yb1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 yb2 = make_float4(0.f, 0.f, 0.f, 0.f);
        upd_and_mix(idx0, ya0, yb0);
        upd_and_mix(idx1, ya1, yb1);
        upd_and_mix(idx2, ya2, yb2);

        float inv_a = 1.0f, inv_b = 1.0f;
        const bool need_norm_a = (rmsnorm_w_a != nullptr);
        const bool need_norm_b = DUAL_READ && (rmsnorm_w_b != nullptr);
        if (need_norm_a || need_norm_b) {
            float ssa = 0.0f, ssb = 0.0f;
            if (need_norm_a) {
                ssa = fmaf(ya0.x, ya0.x, ssa); ssa = fmaf(ya0.y, ya0.y, ssa);
                ssa = fmaf(ya0.z, ya0.z, ssa); ssa = fmaf(ya0.w, ya0.w, ssa);
                ssa = fmaf(ya1.x, ya1.x, ssa); ssa = fmaf(ya1.y, ya1.y, ssa);
                ssa = fmaf(ya1.z, ya1.z, ssa); ssa = fmaf(ya1.w, ya1.w, ssa);
                ssa = fmaf(ya2.x, ya2.x, ssa); ssa = fmaf(ya2.y, ya2.y, ssa);
                ssa = fmaf(ya2.z, ya2.z, ssa); ssa = fmaf(ya2.w, ya2.w, ssa);
            }
            if constexpr (DUAL_READ) {
                if (need_norm_b) {
                    ssb = fmaf(yb0.x, yb0.x, ssb); ssb = fmaf(yb0.y, yb0.y, ssb);
                    ssb = fmaf(yb0.z, yb0.z, ssb); ssb = fmaf(yb0.w, yb0.w, ssb);
                    ssb = fmaf(yb1.x, yb1.x, ssb); ssb = fmaf(yb1.y, yb1.y, ssb);
                    ssb = fmaf(yb1.z, yb1.z, ssb); ssb = fmaf(yb1.w, yb1.w, ssb);
                    ssb = fmaf(yb2.x, yb2.x, ssb); ssb = fmaf(yb2.y, yb2.y, ssb);
                    ssb = fmaf(yb2.z, yb2.z, ssb); ssb = fmaf(yb2.w, yb2.w, ssb);
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                ssa += __shfl_down_sync(0xffffffffu, ssa, o);
                if constexpr (DUAL_READ) ssb += __shfl_down_sync(0xffffffffu, ssb, o);
            }
            if (lane == 0) {
                sh_red_a[warp] = ssa;
                if constexpr (DUAL_READ) sh_red_b[warp] = ssb;
            }
            __syncthreads();
            if (warp == 0) {
                float sa = (lane < 8) ? sh_red_a[lane] : 0.0f;
                float sb = (DUAL_READ && lane < 8) ? sh_red_b[lane] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    sa += __shfl_down_sync(0xffffffffu, sa, o);
                    if constexpr (DUAL_READ) sb += __shfl_down_sync(0xffffffffu, sb, o);
                }
                if (lane == 0) {
                    sh_red_a[0] = rsqrtf(sa * (1.0f / 3072.0f) + eps);
                    if constexpr (DUAL_READ) sh_red_b[0] = rsqrtf(sb * (1.0f / 3072.0f) + eps);
                }
            }
            __syncthreads();
            inv_a = sh_red_a[0];
            if constexpr (DUAL_READ) inv_b = sh_red_b[0];
        }

        auto emit4 = [&](OutT* dst_row, const float* w_ptr, int idx, float4 y, float inv) {
            if (w_ptr != nullptr) {
                const float4 g = *reinterpret_cast<const float4*>(w_ptr + idx);
                wr_store4_f32(dst_row + idx, y.x * inv * g.x, y.y * inv * g.y, y.z * inv * g.z, y.w * inv * g.w);
            } else {
                wr_store4_f32(dst_row + idx, y.x, y.y, y.z, y.w);
            }
        };
        emit4(out_a_row, rmsnorm_w_a, idx0, ya0, inv_a);
        emit4(out_a_row, rmsnorm_w_a, idx1, ya1, inv_a);
        emit4(out_a_row, rmsnorm_w_a, idx2, ya2, inv_a);
        if constexpr (DUAL_READ) {
            emit4(out_b_row, rmsnorm_w_b, idx0, yb0, inv_b);
            emit4(out_b_row, rmsnorm_w_b, idx1, yb1, inv_b);
            emit4(out_b_row, rmsnorm_w_b, idx2, yb2, inv_b);
        }
        return;
    }

    // General path for arbitrary H
    float ssa = 0.0f, ssb = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float u = to_f32(update[t_off + d]);
        if (update_add != nullptr) u += to_f32(update_add[t_off + d]);
        const float n0 = fmaf(g0, s0_in[d], w0 * u);
        s0_out[d] = n0;
        float n1 = 0.0f, n2 = 0.0f;
        if constexpr (S_FIXED > 1) { n1 = fmaf(g1, s1_in[d], w1 * u); s1_out[d] = n1; }
        if constexpr (S_FIXED > 2) { n2 = fmaf(g2, s2_in[d], w2 * u); s2_out[d] = n2; }
        const float ya = fmaf(a0, n0, fmaf(a1, n1, a2 * n2));
        if (rmsnorm_w_a != nullptr) {
            ssa = fmaf(ya, ya, ssa);
        } else {
            out_a_row[d] = from_f32<OutT>(ya);
        }
        if constexpr (DUAL_READ) {
            const float yb = fmaf(b0, n0, fmaf(b1, n1, b2 * n2));
            if (rmsnorm_w_b != nullptr) {
                ssb = fmaf(yb, yb, ssb);
            } else {
                out_b_row[d] = from_f32<OutT>(yb);
            }
        }
    }
    const bool need_norm_a = (rmsnorm_w_a != nullptr);
    const bool need_norm_b = DUAL_READ && (rmsnorm_w_b != nullptr);
    if (need_norm_a || need_norm_b) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ssa += __shfl_down_sync(0xffffffffu, ssa, o);
            if constexpr (DUAL_READ) ssb += __shfl_down_sync(0xffffffffu, ssb, o);
        }
        if (lane == 0) {
            sh_red_a[warp] = ssa;
            if constexpr (DUAL_READ) sh_red_b[warp] = ssb;
        }
        __syncthreads();
        if (warp == 0) {
            float sa = (lane < 8) ? sh_red_a[lane] : 0.0f;
            float sb = (DUAL_READ && lane < 8) ? sh_red_b[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                sa += __shfl_down_sync(0xffffffffu, sa, o);
                if constexpr (DUAL_READ) sb += __shfl_down_sync(0xffffffffu, sb, o);
            }
            if (lane == 0) {
                sh_red_a[0] = rsqrtf(sa / static_cast<float>(H) + eps);
                if constexpr (DUAL_READ) sh_red_b[0] = rsqrtf(sb / static_cast<float>(H) + eps);
            }
        }
        __syncthreads();
        const float inv_a = sh_red_a[0];
        const float inv_b = DUAL_READ ? sh_red_b[0] : 1.0f;
        for (int d = tid; d < H; d += 256) {
            const float n0 = s0_out[d];
            const float n1 = (S_FIXED > 1) ? s1_out[d] : 0.0f;
            const float n2 = (S_FIXED > 2) ? s2_out[d] : 0.0f;
            if (need_norm_a) {
                const float ya = fmaf(a0, n0, fmaf(a1, n1, a2 * n2));
                out_a_row[d] = from_f32<OutT>(ya * inv_a * rmsnorm_w_a[d]);
            }
            if constexpr (DUAL_READ) {
                if (need_norm_b) {
                    const float yb = fmaf(b0, n0, fmaf(b1, n1, b2 * n2));
                    out_b_row[d] = from_f32<OutT>(yb * inv_b * rmsnorm_w_b[d]);
                }
            }
        }
    }
}

template <typename UpdT = __half, typename AddT = __half, typename OutT = __half>
inline void wide_residual_write_then_read_rmsnorm(
    const float* streams_in,
    float* streams_out,
    const UpdT* update,
    const float* write_logit,
    const float* retention_logit,
    const float* read_logit,
    const float* rmsnorm_weight,
    OutT* out,
    int T, int H,
    float max_forget = 0.1f,
    float eps = 1e-5f,
    const AddT* update_add = nullptr,
    cudaStream_t stream = nullptr
) {
    wide_residual_write_then_read_rmsnorm_kernel<UpdT, AddT, OutT, false, 3><<<T, 256, 0, stream>>>(
        streams_in, streams_out, update, update_add, write_logit, retention_logit,
        read_logit, rmsnorm_weight, out, nullptr, nullptr, nullptr, T, H, max_forget, eps);
}

template <typename UpdT = __half, typename AddT = __half, typename OutT = __half>
inline void wide_residual_write_then_dual_read_rmsnorm(
    const float* streams_in,
    float* streams_out,
    const UpdT* update,
    const float* write_logit,
    const float* retention_logit,
    const float* read_logit_a, const float* rmsnorm_w_a, OutT* out_a,
    const float* read_logit_b, const float* rmsnorm_w_b, OutT* out_b,
    int T, int H,
    float max_forget = 0.1f,
    float eps = 1e-5f,
    const AddT* update_add = nullptr,
    cudaStream_t stream = nullptr
) {
    wide_residual_write_then_read_rmsnorm_kernel<UpdT, AddT, OutT, true, 3><<<T, 256, 0, stream>>>(
        streams_in, streams_out, update, update_add, write_logit, retention_logit,
        read_logit_a, rmsnorm_w_a, out_a, read_logit_b, rmsnorm_w_b, out_b, T, H, max_forget, eps);
}

// ============================================================================
// 2. Gated DeltaProduct (GDP P=3 Householder)
//    Nano geometry: H=24 QK/V heads, Dk=128, Dv=64, P=3, K_conv=4
//    d_q = H*Dk = 3072, d_k = H*P*Dk = 9216, d_v = H*P*Dv = 4608, d_tot = 16896
// ============================================================================

// Causal depthwise conv1d (kernel_size=4) + SiLU.
// Accepts separate (q_raw, k_raw, v_raw) OR packed qkv_raw (pass k_raw=nullptr, v_raw=nullptr).
// `conv_state_in` / `conv_state_out` have channel-contiguous layout [3, d_tot] (may alias; in may be nullptr -> zeros).
// Optional `conv_state_snap` [T, 3, d_tot] records post-token-t conv states for O(1) speculative rollback.
template <typename InT, typename ConvWT, typename StateT, typename OutT>
__global__ __launch_bounds__(256)
void gdp_causal_conv1d_silu_k4_kernel(
    const InT* __restrict__ q_raw,           // [T, d_q] (or packed [T, d_tot] if k_raw == nullptr)
    const InT* __restrict__ k_raw,           // [T, d_k] or nullptr
    const InT* __restrict__ v_raw,           // [T, d_v] or nullptr
    const ConvWT* __restrict__ conv_w,       // [d_tot, 4]
    const float* __restrict__ conv_bias,     // optional [d_tot] FP32
    const StateT* __restrict__ conv_state_in,  // optional [3, d_tot] (nullptr -> zero init)
    StateT* __restrict__ conv_state_out,       // optional [3, d_tot] (may alias conv_state_in)
    StateT* __restrict__ conv_state_snap,      // optional [T, 3, d_tot]
    OutT* __restrict__ q_out,                // [T, d_q] (or packed [T, d_tot] if k_out == nullptr)
    OutT* __restrict__ k_out,                // [T, d_k] or nullptr
    OutT* __restrict__ v_out,                // [T, d_v] or nullptr
    int T, int d_q, int d_k, int d_v
) {
    const int d_tot = d_q + d_k + d_v;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= d_tot) return;

    const float w0 = to_f32(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = to_f32(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = to_f32(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = to_f32(conv_w[static_cast<size_t>(c) * 4 + 3]);
    const float b  = (conv_bias != nullptr) ? conv_bias[c] : 0.0f;

    float s0 = (conv_state_in != nullptr) ? to_f32(conv_state_in[static_cast<size_t>(0) * d_tot + c]) : 0.0f;
    float s1 = (conv_state_in != nullptr) ? to_f32(conv_state_in[static_cast<size_t>(1) * d_tot + c]) : 0.0f;
    float s2 = (conv_state_in != nullptr) ? to_f32(conv_state_in[static_cast<size_t>(2) * d_tot + c]) : 0.0f;

    const bool packed_in  = (k_raw == nullptr);
    const bool packed_out = (k_out == nullptr);

    const InT* in_base = q_raw;
    int in_stride = d_tot;
    int in_col = c;
    if (!packed_in) {
        if (c < d_q) {
            in_base = q_raw; in_stride = d_q; in_col = c;
        } else if (c < d_q + d_k) {
            in_base = k_raw; in_stride = d_k; in_col = c - d_q;
        } else {
            in_base = v_raw; in_stride = d_v; in_col = c - d_q - d_k;
        }
    }

    OutT* out_base = q_out;
    int out_stride = d_tot;
    int out_col = c;
    if (!packed_out) {
        if (c < d_q) {
            out_base = q_out; out_stride = d_q; out_col = c;
        } else if (c < d_q + d_k) {
            out_base = k_out; out_stride = d_k; out_col = c - d_q;
        } else {
            out_base = v_out; out_stride = d_v; out_col = c - d_q - d_k;
        }
    }

    for (int t = 0; t < T; ++t) {
        const float u = to_f32(in_base[static_cast<size_t>(t) * in_stride + in_col]);
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, u, b))));
        out_base[static_cast<size_t>(t) * out_stride + out_col] = from_f32<OutT>(silu_f32(acc));
        s0 = s1;
        s1 = s2;
        s2 = u;
        if (conv_state_snap != nullptr) {
            const size_t snap_base = static_cast<size_t>(t) * 3 * d_tot + c;
            conv_state_snap[snap_base + static_cast<size_t>(0) * d_tot] = from_f32<StateT>(s0);
            conv_state_snap[snap_base + static_cast<size_t>(1) * d_tot] = from_f32<StateT>(s1);
            conv_state_snap[snap_base + static_cast<size_t>(2) * d_tot] = from_f32<StateT>(s2);
        }
    }

    if (conv_state_out != nullptr) {
        conv_state_out[static_cast<size_t>(0) * d_tot + c] = from_f32<StateT>(s0);
        conv_state_out[static_cast<size_t>(1) * d_tot + c] = from_f32<StateT>(s1);
        conv_state_out[static_cast<size_t>(2) * d_tot + c] = from_f32<StateT>(s2);
    }
}

template <typename InT = __half, typename ConvWT = __nv_bfloat16, typename StateT = float, typename OutT = float>
inline void gdp_causal_conv1d_silu(
    const InT* q_raw, const InT* k_raw, const InT* v_raw,
    const ConvWT* conv_w, const float* conv_bias,
    const StateT* conv_state_in, StateT* conv_state_out, StateT* conv_state_snap,
    OutT* q_out, OutT* k_out, OutT* v_out,
    int T, int d_q, int d_k, int d_v,
    cudaStream_t stream = nullptr
) {
    const int d_tot = d_q + d_k + d_v;
    const int grid = (d_tot + 255) / 256;
    gdp_causal_conv1d_silu_k4_kernel<InT, ConvWT, StateT, OutT><<<grid, 256, 0, stream>>>(
        q_raw, k_raw, v_raw, conv_w, conv_bias,
        conv_state_in, conv_state_out, conv_state_snap,
        q_out, k_out, v_out, T, d_q, d_k, d_v);
}

// Streaming (L2-evicting) 128-bit store for cold rollback state snapshots (`S_snap`).
__device__ __forceinline__ void st_global_cs_f4(float* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

// Fused GDP (P=3 Householder) Decode kernel (`T=1..16`, CUDA-Graph safe, zero sync, rollback snapshot!).
// Optimized for T=1..16: 1-CTA/head (zero cross-SM cluster stall), single-warp `o_norm` (2 barriers/tok vs 4!),
// and L2-bypassing `st.global.cs.v4.f32` for cold `S_snap` rollback writes!
template <typename QkvT, typename GateT, typename OutT, int DK = 128, int DV = 64, int P_HH = 3>
__global__ __launch_bounds__(512, 1)
void gdp_decode_fused_kernel(
    const QkvT* __restrict__ q_tilde,     // [T, H, DK] (post conv1d+silu)
    const QkvT* __restrict__ k_tilde,     // [T, H, P_HH, DK]
    const QkvT* __restrict__ v_tilde,     // [T, H, P_HH, DV]
    const GateT* __restrict__ z_gate,     // [T, H, DV]
    const GateT* __restrict__ b_raw,      // [T, H, P_HH] (pre-sigmoid)
    const GateT* __restrict__ a_raw,      // [T, H] (pre-softplus)
    const float* __restrict__ A_log,      // [H] FP32
    const float* __restrict__ dt_bias,    // [H] FP32
    const float* __restrict__ o_norm_w,   // [H, DV] FP32
    const float* __restrict__ S_in,       // [H, DV, DK] FP32 (may be nullptr -> zero init)
    float* __restrict__ S_out,            // [H, DV, DK] FP32 (may alias S_in; may be nullptr)
    float* __restrict__ S_snap,           // optional [T, H, DV, DK] FP32
    OutT* __restrict__ out,               // [T, H, DV]
    int T, int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "gdp_decode_fused_kernel specialized for Dk=128, Dv=64, P=3");
    const int h = static_cast<int>(blockIdx.x);
    if (h >= H) return;

    const int tid   = static_cast<int>(threadIdx.x); // 0..511
    const int warp  = tid >> 5;                      // 0..15
    const int lane  = tid & 31;                      // 0..31
    const int v_row = tid >> 3;                      // 0..63
    const int k_grp = tid & 7;                       // 0..7 (8 threads/row x 16 cols/thread = 128 cols)

    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t head_s_stride = static_cast<size_t>(DV) * DK;
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;
    if (S_in != nullptr) {
        s0 = *reinterpret_cast<const float4*>(S_in + row_s_off + 0);
        s1 = *reinterpret_cast<const float4*>(S_in + row_s_off + 32);
        s2 = *reinterpret_cast<const float4*>(S_in + row_s_off + 64);
        s3 = *reinterpret_cast<const float4*>(S_in + row_s_off + 96);
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float dt_b      = dt_bias[h];
    constexpr float q_scale = 0.08838834764831845f; // 128^-0.5

    // Preload o_norm weights for warp 0 (32 lanes x 2 elems = 64!)
    const float ow0 = (warp == 0) ? o_norm_w[static_cast<size_t>(h) * DV + lane]      : 0.0f;
    const float ow1 = (warp == 0) ? o_norm_w[static_cast<size_t>(h) * DV + lane + 32] : 0.0f;

    __shared__ float sh_q[DK];           // 512 B
    __shared__ float sh_k[P_HH][DK];     // 1,536 B
    __shared__ float sh_v[P_HH][DV];     // 768 B
    __shared__ float sh_o[DV];           // 256 B
    __shared__ float sh_beta[P_HH];      // 12 B
    __shared__ float sh_decay;           // 4 B

    for (int t = 0; t < T; ++t) {
        // 1) Cooperatively load & L2-normalize q[t,h], k[t,h,0..2], v[t,h,0..2], beta, decay
        if (warp < 4) {
            const QkvT* src = (warp == 0)
                ? (q_tilde + (static_cast<size_t>(t) * H + h) * DK)
                : (k_tilde + ((static_cast<size_t>(t) * H + h) * P_HH + (warp - 1)) * DK);
            const float x0 = to_f32(src[lane * 4 + 0]);
            const float x1 = to_f32(src[lane * 4 + 1]);
            const float x2 = to_f32(src[lane * 4 + 2]);
            const float x3 = to_f32(src[lane * 4 + 3]);
            float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss + 1e-6f) * ((warp == 0) ? q_scale : 1.0f);
            float* dst = (warp == 0) ? sh_q : sh_k[warp - 1];
            *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
        } else if (warp == 4) {
            const QkvT* vbase = v_tilde + (static_cast<size_t>(t) * H + h) * P_HH * DV;
            #pragma unroll
            for (int p = 0; p < P_HH; ++p) {
                sh_v[p][lane]      = to_f32(vbase[p * DV + lane]);
                sh_v[p][lane + 32] = to_f32(vbase[p * DV + lane + 32]);
            }
            if (lane < P_HH) {
                sh_beta[lane] = sigmoid_f32(to_f32(b_raw[(static_cast<size_t>(t) * H + h) * P_HH + lane]));
            }
            if (lane == 0) {
                float gv = neg_exp_a * softplus_f32(to_f32(a_raw[static_cast<size_t>(t) * H + h]) + dt_b);
                if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
                sh_decay = expf(gv);
            }
        }
        __syncthreads();

        // 2) Scalar decay + P=3 sequential rank-1 Householder updates (ZERO barriers!)
        const float decay = sh_decay;
        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

        #pragma unroll
        for (int p = 0; p < P_HH; ++p) {
            const float* kp = sh_k[p] + k_grp * 4;
            const float4 k0 = *reinterpret_cast<const float4*>(kp + 0);
            const float4 k1 = *reinterpret_cast<const float4*>(kp + 32);
            const float4 k2 = *reinterpret_cast<const float4*>(kp + 64);
            const float4 k3 = *reinterpret_cast<const float4*>(kp + 96);

            float pred = 0.0f;
            pred = fmaf(s0.x, k0.x, pred); pred = fmaf(s0.y, k0.y, pred);
            pred = fmaf(s0.z, k0.z, pred); pred = fmaf(s0.w, k0.w, pred);
            pred = fmaf(s1.x, k1.x, pred); pred = fmaf(s1.y, k1.y, pred);
            pred = fmaf(s1.z, k1.z, pred); pred = fmaf(s1.w, k1.w, pred);
            pred = fmaf(s2.x, k2.x, pred); pred = fmaf(s2.y, k2.y, pred);
            pred = fmaf(s2.z, k2.z, pred); pred = fmaf(s2.w, k2.w, pred);
            pred = fmaf(s3.x, k3.x, pred); pred = fmaf(s3.y, k3.y, pred);
            pred = fmaf(s3.z, k3.z, pred); pred = fmaf(s3.w, k3.w, pred);

            pred += __shfl_xor_sync(0xffffffffu, pred, 4);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);

            const float delta = (sh_v[p][v_row] - pred) * sh_beta[p];
            s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
            s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
            s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
            s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
            s2.x = fmaf(delta, k2.x, s2.x); s2.y = fmaf(delta, k2.y, s2.y);
            s2.z = fmaf(delta, k2.z, s2.z); s2.w = fmaf(delta, k2.w, s2.w);
            s3.x = fmaf(delta, k3.x, s3.x); s3.y = fmaf(delta, k3.y, s3.y);
            s3.z = fmaf(delta, k3.z, s3.z); s3.w = fmaf(delta, k3.w, s3.w);
        }

        // 3) Query output o[t, h, v_row] = dot(S[v_row, :], sh_q)
        {
            const float* qp = sh_q + k_grp * 4;
            const float4 q0 = *reinterpret_cast<const float4*>(qp + 0);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + 32);
            const float4 q2 = *reinterpret_cast<const float4*>(qp + 64);
            const float4 q3 = *reinterpret_cast<const float4*>(qp + 96);

            float ov = 0.0f;
            ov = fmaf(s0.x, q0.x, ov); ov = fmaf(s0.y, q0.y, ov);
            ov = fmaf(s0.z, q0.z, ov); ov = fmaf(s0.w, q0.w, ov);
            ov = fmaf(s1.x, q1.x, ov); ov = fmaf(s1.y, q1.y, ov);
            ov = fmaf(s1.z, q1.z, ov); ov = fmaf(s1.w, q1.w, ov);
            ov = fmaf(s2.x, q2.x, ov); ov = fmaf(s2.y, q2.y, ov);
            ov = fmaf(s2.z, q2.z, ov); ov = fmaf(s2.w, q2.w, ov);
            ov = fmaf(s3.x, q3.x, ov); ov = fmaf(s3.y, q3.y, ov);
            ov = fmaf(s3.z, q3.z, ov); ov = fmaf(s3.w, q3.w, ov);

            ov += __shfl_xor_sync(0xffffffffu, ov, 4);
            ov += __shfl_xor_sync(0xffffffffu, ov, 2);
            ov += __shfl_xor_sync(0xffffffffu, ov, 1);

            if (k_grp == 0) {
                const float zv = to_f32(z_gate[(static_cast<size_t>(t) * H + h) * DV + v_row]);
                sh_o[v_row] = ov * silu_f32(zv);
            }
        }

        // Optional speculative rollback snapshot after token t (streaming L2-bypassing stores!)
        if (S_snap != nullptr) {
            const size_t snap_off = static_cast<size_t>(t) * H * head_s_stride + row_s_off;
            st_global_cs_f4(S_snap + snap_off + 0,  s0);
            st_global_cs_f4(S_snap + snap_off + 32, s1);
            st_global_cs_f4(S_snap + snap_off + 64, s2);
            st_global_cs_f4(S_snap + snap_off + 96, s3);
        }
        __syncthreads();

        // 4) Single-warp gate-first per-head RMSNorm across DV=64 (ZERO extra barriers!)
        if (warp == 0) {
            const float u0 = sh_o[lane];
            const float u1 = sh_o[lane + 32];
            float ssq = fmaf(u0, u0, u1 * u1);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
            const float inv_rms = rsqrtf(ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
            const size_t o_base = (static_cast<size_t>(t) * H + h) * DV;
            out[o_base + lane]      = from_f32<OutT>(u0 * inv_rms * ow0);
            out[o_base + lane + 32] = from_f32<OutT>(u1 * inv_rms * ow1);
        }
        if (t + 1 < T) __syncthreads();
    }

    if (S_out != nullptr) {
        *reinterpret_cast<float4*>(S_out + row_s_off + 0)  = s0;
        *reinterpret_cast<float4*>(S_out + row_s_off + 32) = s1;
        *reinterpret_cast<float4*>(S_out + row_s_off + 64) = s2;
        *reinterpret_cast<float4*>(S_out + row_s_off + 96) = s3;
    }
}

// Wave N2 Lever #6a: 4-CTA Cluster Dv-Split GDP Decode (`96` CTAs on H=24 = 4x GPU occupancy!).
// Each cluster of 4 CTAs owns one head (`16` Dv rows/CTA x `128` Dk cols = 8 state floats/thread!).
// Specialized `<TB_MAX=1>` for `T=1` (2.7 KB SMEM, zero loops) and `<TB_MAX=4>` for `T=2..16` (10.4 KB SMEM,
// 4x fewer barriers), deferring per-head RMSNorm to ONE DSMEM `cluster.barrier_arrive/wait` overlapped with `S_out`!
template <typename QkvT, typename GateT, typename OutT, int TB_MAX = 4, int DK = 128, int DV = 64, int P_HH = 3>
__global__ __cluster_dims__(4, 1, 1) __launch_bounds__(256, 2)
void gdp_decode_fused_dvsplit_cluster_kernel(
    const QkvT* __restrict__ q_tilde,     // [T, H, DK]
    const QkvT* __restrict__ k_tilde,     // [T, H, P_HH, DK]
    const QkvT* __restrict__ v_tilde,     // [T, H, P_HH, DV]
    const GateT* __restrict__ z_gate,     // [T, H, DV]
    const GateT* __restrict__ b_raw,      // [T, H, P_HH]
    const GateT* __restrict__ a_raw,      // [T, H]
    const float* __restrict__ A_log,      // [H] FP32
    const float* __restrict__ dt_bias,    // [H] FP32
    const float* __restrict__ o_norm_w,   // [H, DV] FP32
    const float* __restrict__ S_in,       // [H, DV, DK] FP32 (may be nullptr -> zero init)
    float* __restrict__ S_out,            // [H, DV, DK] FP32 (may alias S_in; may be nullptr)
    float* __restrict__ S_snap,           // optional [T, H, DV, DK] FP32
    OutT* __restrict__ out,               // [T, H, DV]
    int T, int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "gdp_decode_fused_dvsplit_cluster_kernel specialized for Dk=128, Dv=64, P=3");
    constexpr int DV_SLICE = 16;
    constexpr int U_ROWS   = (TB_MAX == 1) ? 1 : 16;

    const int v_slice = static_cast<int>(blockIdx.x); // 0..3
    const int h       = static_cast<int>(blockIdx.y); // 0..H-1
    if (h >= H) return;
    const int v_base  = v_slice * DV_SLICE;

    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int warp    = tid >> 5;                      // 0..7
    const int lane    = tid & 31;                      // 0..31
    const int v_local = tid >> 4;                      // 0..15
    const int k_grp   = tid & 15;                      // 0..15 (16 threads/row x 8 cols/thread = 128)
    const int v_row   = v_base + v_local;

    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t head_s_stride = static_cast<size_t>(DV) * DK;
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;
    if (S_in != nullptr) {
        s0 = *reinterpret_cast<const float4*>(S_in + row_s_off + 0);
        s1 = *reinterpret_cast<const float4*>(S_in + row_s_off + 64);
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float dt_b      = dt_bias[h];
    constexpr float q_scale = 0.08838834764831845f; // 128^-0.5
    const float my_ow = o_norm_w[static_cast<size_t>(h) * DV + v_base + (tid & 15)];

    __shared__ float sh_q[TB_MAX][DK];
    __shared__ float sh_k[TB_MAX][P_HH][DK];
    __shared__ float sh_v[TB_MAX][P_HH][DV_SLICE];
    __shared__ float sh_z[TB_MAX][DV_SLICE];
    __shared__ float sh_beta[TB_MAX][P_HH];
    __shared__ float sh_decay[TB_MAX];
    __shared__ float sh_u[U_ROWS][DV_SLICE];
    __shared__ float sh_ssq[U_ROWS];

    const int t_limit = (TB_MAX == 1) ? 1 : T;
    for (int t0 = 0; t0 < t_limit; t0 += TB_MAX) {
        const int tb_cur = (TB_MAX == 1) ? 1 : min(TB_MAX, T - t0);

        for (int vec_id = warp; vec_id < tb_cur * 4; vec_id += 8) {
            const int tk   = vec_id >> 2;
            const int kind = vec_id & 3;
            const int t    = t0 + tk;
            const QkvT* src = (kind == 0)
                ? (q_tilde + (static_cast<size_t>(t) * H + h) * DK)
                : (k_tilde + ((static_cast<size_t>(t) * H + h) * P_HH + (kind - 1)) * DK);
            float x0, x1, x2, x3;
            if constexpr (std::is_same_v<QkvT, float>) {
                const float4 xv = *reinterpret_cast<const float4*>(src + lane * 4);
                x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
            } else {
                x0 = to_f32(src[lane * 4 + 0]);
                x1 = to_f32(src[lane * 4 + 1]);
                x2 = to_f32(src[lane * 4 + 2]);
                x3 = to_f32(src[lane * 4 + 3]);
            }
            float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss + 1e-6f) * ((kind == 0) ? q_scale : 1.0f);
            float* dst = (kind == 0) ? sh_q[tk] : sh_k[tk][kind - 1];
            *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
        }

        if (tid < tb_cur * 64) {
            const int tk = tid >> 6;
            const int r  = tid & 63;
            const int t  = t0 + tk;
            if (r < 48) {
                const int p  = r >> 4;
                const int vl = r & 15;
                sh_v[tk][p][vl] = to_f32(v_tilde[((static_cast<size_t>(t) * H + h) * P_HH + p) * DV + v_base + vl]);
            } else {
                const int vl = r - 48;
                sh_z[tk][vl] = to_f32(z_gate[(static_cast<size_t>(t) * H + h) * DV + v_base + vl]);
            }
        }
        if (tid < tb_cur * 4) {
            const int tk = tid >> 2;
            const int c  = tid & 3;
            const int t  = t0 + tk;
            if (c < P_HH) {
                sh_beta[tk][c] = sigmoid_f32(to_f32(b_raw[(static_cast<size_t>(t) * H + h) * P_HH + c]));
            } else {
                float gv = neg_exp_a * softplus_f32(to_f32(a_raw[static_cast<size_t>(t) * H + h]) + dt_b);
                if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
                sh_decay[tk] = expf(gv);
            }
        }
        __syncthreads();

        for (int tk = 0; tk < tb_cur; ++tk) {
            const int t = t0 + tk;
            const float decay = sh_decay[tk];
            s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
            s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;

            #pragma unroll
            for (int p = 0; p < P_HH; ++p) {
                const float* kp = sh_k[tk][p] + k_grp * 4;
                const float4 k0 = *reinterpret_cast<const float4*>(kp + 0);
                const float4 k1 = *reinterpret_cast<const float4*>(kp + 64);

                float pred = 0.0f;
                pred = fmaf(s0.x, k0.x, pred); pred = fmaf(s0.y, k0.y, pred);
                pred = fmaf(s0.z, k0.z, pred); pred = fmaf(s0.w, k0.w, pred);
                pred = fmaf(s1.x, k1.x, pred); pred = fmaf(s1.y, k1.y, pred);
                pred = fmaf(s1.z, k1.z, pred); pred = fmaf(s1.w, k1.w, pred);

                pred += __shfl_xor_sync(0xffffffffu, pred, 8);
                pred += __shfl_xor_sync(0xffffffffu, pred, 4);
                pred += __shfl_xor_sync(0xffffffffu, pred, 2);
                pred += __shfl_xor_sync(0xffffffffu, pred, 1);

                const float delta = (sh_v[tk][p][v_local] - pred) * sh_beta[tk][p];
                s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
                s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
                s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
                s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
            }

            {
                const float* qp = sh_q[tk] + k_grp * 4;
                const float4 q0 = *reinterpret_cast<const float4*>(qp + 0);
                const float4 q1 = *reinterpret_cast<const float4*>(qp + 64);

                float ov = 0.0f;
                ov = fmaf(s0.x, q0.x, ov); ov = fmaf(s0.y, q0.y, ov);
                ov = fmaf(s0.z, q0.z, ov); ov = fmaf(s0.w, q0.w, ov);
                ov = fmaf(s1.x, q1.x, ov); ov = fmaf(s1.y, q1.y, ov);
                ov = fmaf(s1.z, q1.z, ov); ov = fmaf(s1.w, q1.w, ov);

                ov += __shfl_xor_sync(0xffffffffu, ov, 8);
                ov += __shfl_xor_sync(0xffffffffu, ov, 4);
                ov += __shfl_xor_sync(0xffffffffu, ov, 2);
                ov += __shfl_xor_sync(0xffffffffu, ov, 1);

                if (k_grp == 0) {
                    sh_u[t][v_local] = ov * silu_f32(sh_z[tk][v_local]);
                }
            }

            if (S_snap != nullptr) {
                const size_t snap_off = static_cast<size_t>(t) * H * head_s_stride + row_s_off;
                st_global_cs_f4(S_snap + snap_off + 0,  s0);
                st_global_cs_f4(S_snap + snap_off + 64, s1);
            }
        }
        if constexpr (TB_MAX > 1) {
            if (t0 + TB_MAX < T) __syncthreads();
        }
    }

    __syncthreads();
    {
        const int t  = tid >> 4;
        const int vl = tid & 15;
        const float u = (t < t_limit) ? sh_u[t][vl] : 0.0f;
        float ss = u * u;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (t < t_limit && vl == 0) sh_ssq[t] = ss;
    }
    __syncthreads();

    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    auto arr_tok = cluster.barrier_arrive();

    if (S_out != nullptr) {
        *reinterpret_cast<float4*>(S_out + row_s_off + 0)  = s0;
        *reinterpret_cast<float4*>(S_out + row_s_off + 64) = s1;
    }

    cluster.barrier_wait(std::move(arr_tok));

    if (tid < t_limit * DV_SLICE) {
        const int t  = tid >> 4;
        const int vl = tid & 15;
        float tot_ssq = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            tot_ssq += cluster.map_shared_rank(sh_ssq, r)[t];
        }
        const float inv_rms = rsqrtf(tot_ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
        out[(static_cast<size_t>(t) * H + h) * DV + v_base + vl] = from_f32<OutT>(sh_u[t][vl] * inv_rms * my_ow);
    }
    cluster.sync();
#endif
}

template <typename QkvT = float, typename GateT = __half, typename OutT = __half>
inline void gdp_decode_fused(
    const QkvT* q_tilde, const QkvT* k_tilde, const QkvT* v_tilde,
    const GateT* z_gate, const GateT* b_raw, const GateT* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in, float* S_out, float* S_snap,
    OutT* out,
    int T, int H = 24,
    float rms_norm_eps = 1e-5f,
    bool has_decay_lower_bound = false,
    float decay_lower_bound = 0.0f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || H <= 0) return;
    if (T == 1) {
        dim3 grid(4, H);
        gdp_decode_fused_dvsplit_cluster_kernel<QkvT, GateT, OutT, 1, 128, 64, 3><<<grid, 256, 0, stream>>>(
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, S_in, S_out, S_snap, out,
            T, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
    } else if (T <= 16) {
        dim3 grid(4, H);
        gdp_decode_fused_dvsplit_cluster_kernel<QkvT, GateT, OutT, 4, 128, 64, 3><<<grid, 256, 0, stream>>>(
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, S_in, S_out, S_snap, out,
            T, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
    } else {
        gdp_decode_fused_kernel<QkvT, GateT, OutT, 128, 64, 3><<<H, 512, 0, stream>>>(
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, S_in, S_out, S_snap, out,
            T, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
    }
}

// ============================================================================
// 2b. GDP (P=3 Householder) Chunked WY Prefill (`T > 16`, CHUNK_T = 16 -> L = 48 steps)
// ============================================================================
static constexpr int kGdpPrefillChunkT = 16;
static constexpr int kGdpPrefillChunkL = 48; // 16 * 3

struct GdpPrefillWorkspace {
    float* U;      // [num_chunks, H, 48, 64]
    float* W;      // [num_chunks, H, 48, 128]
    float* Ks;     // [num_chunks, H, 48, 128]
    float* Qs;     // [num_chunks, H, 16, 128]
    float* QK;     // [num_chunks, H, 16, 48]
    float* G_last; // [num_chunks, H]
};

inline size_t gdp_prefill_workspace_bytes(int T, int H = 24, int Dk = 128, int Dv = 64, int P = 3) {
    const size_t nc = static_cast<size_t>((T + kGdpPrefillChunkT - 1) / kGdpPrefillChunkT);
    const size_t L  = static_cast<size_t>(kGdpPrefillChunkT * P);
    const size_t elems = nc * static_cast<size_t>(H) * (
        L * Dv + L * Dk + L * Dk + static_cast<size_t>(kGdpPrefillChunkT) * Dk +
        static_cast<size_t>(kGdpPrefillChunkT) * L + 16
    );
    return (elems * sizeof(float) + 255) & ~size_t(255);
}

inline GdpPrefillWorkspace gdp_bind_prefill_workspace(void* ptr, int T, int H = 24, int Dk = 128, int Dv = 64, int P = 3) {
    const size_t nc = static_cast<size_t>((T + kGdpPrefillChunkT - 1) / kGdpPrefillChunkT);
    const size_t L  = static_cast<size_t>(kGdpPrefillChunkT * P);
    const size_t ch = nc * static_cast<size_t>(H);
    float* cur = reinterpret_cast<float*>(ptr);
    GdpPrefillWorkspace ws{};
    ws.U      = cur; cur += ch * L * Dv;
    ws.W      = cur; cur += ch * L * Dk;
    ws.Ks     = cur; cur += ch * L * Dk;
    ws.Qs     = cur; cur += ch * kGdpPrefillChunkT * Dk;
    ws.QK     = cur; cur += ch * kGdpPrefillChunkT * L;
    ws.G_last = cur;
    return ws;
}

// Stage 1: Parallel across ALL (chunk, head)! Blackwell 2-Term BF16 Tensor-Core (`mma.m16n8k16.f32.bf16.bf16.f32`,
// hi+lo = 15-bit mantissa accuracy <1e-4!) for Gram matrices (`K@K^T`, `Q@K^T`) & WY factors (`W`, `U`),
// plus block-16x16 FP32 `(I+L)^-1` inversion (8 barriers vs 94!). Static SMEM = 47,424 B (<= 48 KB!), 0B spills!
template <typename QkvT, typename GateT>
__global__ __launch_bounds__(256)
void gdp_prefill_wy_stage1_kernel(
    const QkvT* __restrict__ q_tilde,     // [T, H, 128]
    const QkvT* __restrict__ k_tilde,     // [T, H, 3, 128]
    const QkvT* __restrict__ v_tilde,     // [T, H, 3, 64]
    const GateT* __restrict__ b_raw,      // [T, H, 3]
    const GateT* __restrict__ a_raw,      // [T, H]
    const float* __restrict__ A_log,      // [H]
    const float* __restrict__ dt_bias,    // [H]
    float* __restrict__ ws_U,             // [nc, H, 48, 64]
    float* __restrict__ ws_W,             // [nc, H, 48, 128]
    float* __restrict__ ws_Ks,            // [nc, H, 48, 128]
    float* __restrict__ ws_Qs,            // [nc, H, 16, 128]
    float* __restrict__ ws_QK,            // [nc, H, 16, 48]
    float* __restrict__ ws_G_last,        // [nc, H]
    int T, int H,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    constexpr int CT     = 16;
    constexpr int CL     = 48;
    constexpr int DK     = 128;
    constexpr int DV     = 64;
    constexpr int P      = 3;
    constexpr int DK_PAD = 136; // 68 u32 words -> 0 bank conflicts
    constexpr int CL_PAD = 56;  // 28 u32 words -> 0 bank conflicts
    constexpr int T_STR  = 52;  // 52 floats -> 0 bank conflicts
    constexpr float q_scale = 0.08838834764831845f; // 128^-0.5

    const int chunk = static_cast<int>(blockIdx.x);
    const int h     = static_cast<int>(blockIdx.y);
    const int t0    = chunk * CT;
    if (t0 >= T || h >= H) return;

    const int L_tok = min(CT, T - t0);
    const int L     = L_tok * P;
    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int warp  = tid >> 5;                      // 0..7
    const int lane  = tid & 31;                      // 0..31
    const int g     = lane >> 2;                     // 0..7
    const int tr    = lane & 3;                      // 0..3
    const size_t ch_idx = static_cast<size_t>(chunk) * H + h;

    __shared__ __nv_bfloat16 sh_K_hi[CL][DK_PAD]; // 13,056 B (reused for K, K_beta, V)
    __shared__ __nv_bfloat16 sh_K_lo[CL][DK_PAD]; // 13,056 B
    __shared__ float         sh_T[CL][T_STR];     //  9,984 B
    union AuxSmem {
        struct {
            __nv_bfloat16 hi[CT][DK_PAD];         //  4,352 B
            __nv_bfloat16 lo[CT][DK_PAD];         //  4,352 B (8,704 B)
        } q;
        struct {
            __nv_bfloat16 hi[CL][CL_PAD];         //  5,376 B
            __nv_bfloat16 lo[CL][CL_PAD];         //  5,376 B (10,752 B)
        } t;
    };
    __shared__ AuxSmem sh_aux;                    // 10,752 B
    __shared__ float sh_G[CL];                    //    192 B
    __shared__ float sh_beta[CL];                 //    192 B
    __shared__ float sh_eg[CL];                   //    192 B (total 47,424 B <= 48 KB!)

    // 1) Prefix log-decay G[0..L-1], exp(G), and beta[0..L-1]
    if (tid == 0) {
        const float neg_exp_a = -expf(A_log[h]);
        const float dt_b      = dt_bias[h];
        float acc_g = 0.0f;
        for (int r = 0; r < L_tok; ++r) {
            float gv = neg_exp_a * softplus_f32(to_f32(a_raw[static_cast<size_t>(t0 + r) * H + h]) + dt_b);
            if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
            acc_g += gv;
            const float eg = expf(acc_g);
            sh_G[r * P + 0] = acc_g; sh_eg[r * P + 0] = eg;
            sh_G[r * P + 1] = acc_g; sh_eg[r * P + 1] = eg;
            sh_G[r * P + 2] = acc_g; sh_eg[r * P + 2] = eg;
        }
        const float eg_end = expf(acc_g);
        for (int i = L; i < CL; ++i) {
            sh_G[i]  = acc_g;
            sh_eg[i] = eg_end;
        }
        ws_G_last[ch_idx] = acc_g;
    }
    if (tid < L) {
        const int r = tid / P;
        const int p = tid - r * P;
        sh_beta[tid] = sigmoid_f32(to_f32(b_raw[(static_cast<size_t>(t0 + r) * H + h) * P + p]));
    } else if (tid < CL) {
        sh_beta[tid] = 0.0f;
    }
    __syncthreads();

    // 2) Load & L2-normalize K[0..L-1, 0..127] -> 2-term BF16 sh_K_hi/lo + exact FP32 ws_Ks!
    const float G_end = sh_G[L - 1];
    float* Ks_dst = ws_Ks + ch_idx * CL * DK;
    for (int i = warp; i < CL; i += 8) {
        if (i < L) {
            const int r = i / P;
            const int p = i - r * P;
            const QkvT* src = k_tilde + ((static_cast<size_t>(t0 + r) * H + h) * P + p) * DK;
            const float x0 = to_f32(src[lane * 4 + 0]);
            const float x1 = to_f32(src[lane * 4 + 1]);
            const float x2 = to_f32(src[lane * 4 + 2]);
            const float x3 = to_f32(src[lane * 4 + 3]);
            float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss + 1e-6f);
            const float k0 = x0 * inv, k1 = x1 * inv, k2 = x2 * inv, k3 = x3 * inv;

            uint2 kh, kl;
            f32x2_to_bf16x2_hi_lo(k0, k1, kh.x, kl.x);
            f32x2_to_bf16x2_hi_lo(k2, k3, kh.y, kl.y);
            *reinterpret_cast<uint2*>(&sh_K_hi[i][lane * 4]) = kh;
            *reinterpret_cast<uint2*>(&sh_K_lo[i][lane * 4]) = kl;

            const float ks_sc = expf(G_end - sh_G[i]);
            *reinterpret_cast<float4*>(Ks_dst + i * DK + lane * 4) =
                make_float4(k0 * ks_sc, k1 * ks_sc, k2 * ks_sc, k3 * ks_sc);
        } else {
            *reinterpret_cast<uint2*>(&sh_K_hi[i][lane * 4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sh_K_lo[i][lane * 4]) = make_uint2(0u, 0u);
            *reinterpret_cast<float4*>(Ks_dst + i * DK + lane * 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    // Also load & L2-normalize Q[0..L_tok-1] -> 2-term BF16 sh_aux.q + exact FP32 ws_Qs (before K is overwritten!)
    float* Qs_dst = ws_Qs + ch_idx * CT * DK;
    for (int r = warp; r < CT; r += 8) {
        if (r < L_tok) {
            const QkvT* src = q_tilde + (static_cast<size_t>(t0 + r) * H + h) * DK;
            const float x0 = to_f32(src[lane * 4 + 0]);
            const float x1 = to_f32(src[lane * 4 + 1]);
            const float x2 = to_f32(src[lane * 4 + 2]);
            const float x3 = to_f32(src[lane * 4 + 3]);
            float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss + 1e-6f) * q_scale;
            const float q0 = x0 * inv, q1 = x1 * inv, q2 = x2 * inv, q3 = x3 * inv;

            uint2 qh, ql;
            f32x2_to_bf16x2_hi_lo(q0, q1, qh.x, ql.x);
            f32x2_to_bf16x2_hi_lo(q2, q3, qh.y, ql.y);
            *reinterpret_cast<uint2*>(&sh_aux.q.hi[r][lane * 4]) = qh;
            *reinterpret_cast<uint2*>(&sh_aux.q.lo[r][lane * 4]) = ql;

            const float eg = sh_eg[r * P + (P - 1)];
            *reinterpret_cast<float4*>(Qs_dst + r * DK + lane * 4) =
                make_float4(q0 * eg, q1 * eg, q2 * eg, q3 * eg);
        } else {
            *reinterpret_cast<uint2*>(&sh_aux.q.hi[r][lane * 4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sh_aux.q.lo[r][lane * 4]) = make_uint2(0u, 0u);
            *reinterpret_cast<float4*>(Qs_dst + r * DK + lane * 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    // 3a) Lower-triangular K @ K^T Gram matrix via 2-term BF16 Tensor Cores (`mma.m16n8k16.f32.bf16.bf16.f32`)
    {
        constexpr int kTileM[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
        constexpr int kTileN[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
        for (int t_idx = warp; t_idx < 12; t_idx += 8) {
            const int m0 = kTileM[t_idx] * 16;
            const int n0 = kTileN[t_idx] * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < DK; ks += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_K_hi[m0 + g][ks + tr * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_K_hi[m0 + g + 8][ks + tr * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_K_hi[m0 + g][ks + 8 + tr * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_K_hi[m0 + g + 8][ks + 8 + tr * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_K_lo[m0 + g][ks + tr * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_K_lo[m0 + g + 8][ks + tr * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_K_lo[m0 + g][ks + 8 + tr * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_K_lo[m0 + g + 8][ks + 8 + tr * 2]);
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_K_hi[n0 + g][ks + tr * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_K_hi[n0 + g][ks + 8 + tr * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_K_lo[n0 + g][ks + tr * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_K_lo[n0 + g][ks + 8 + tr * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
            }
            const int r0 = m0 + g, r1 = r0 + 8;
            const int c0 = n0 + tr * 2, c1 = c0 + 1;
            auto write_t = [&](int r, int c, float dot) {
                float v = 0.0f;
                if (r == c) v = 1.0f;
                else if (r < L && c < r) v = sh_beta[r] * expf(sh_G[r] - sh_G[c]) * dot;
                sh_T[r][c] = v;
            };
            write_t(r0, c0, d0); write_t(r0, c1, d1);
            write_t(r1, c0, d2); write_t(r1, c1, d3);
        }
    }

    // 3b) Q @ K^T Gram matrix via 2-term BF16 Tensor Cores -> ws_QK (FP32) while Q & K are both resident!
    if (warp < 6) {
        float* QK_dst = ws_QK + ch_idx * CT * CL;
        const int n0 = warp * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < DK; ks += 16) {
            const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.hi[g][ks + tr * 2]);
            const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.hi[g + 8][ks + tr * 2]);
            const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.hi[g][ks + 8 + tr * 2]);
            const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.hi[g + 8][ks + 8 + tr * 2]);
            const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.lo[g][ks + tr * 2]);
            const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.lo[g + 8][ks + tr * 2]);
            const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.lo[g][ks + 8 + tr * 2]);
            const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.lo[g + 8][ks + 8 + tr * 2]);
            const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_K_hi[n0 + g][ks + tr * 2]);
            const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_K_hi[n0 + g][ks + 8 + tr * 2]);
            const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_K_lo[n0 + g][ks + tr * 2]);
            const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_K_lo[n0 + g][ks + 8 + tr * 2]);
            mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
        }
        const int r0 = g, r1 = g + 8;
        const int c0 = n0 + tr * 2, c1 = c0 + 1;
        auto scale_qk = [&](int r, int j, float dot) -> float {
            const int i_q = r * P + (P - 1);
            return (r < L_tok && j <= i_q) ? (expf(sh_G[i_q] - sh_G[j]) * dot) : 0.0f;
        };
        *reinterpret_cast<float2*>(QK_dst + r0 * CL + c0) = make_float2(scale_qk(r0, c0, d0), scale_qk(r0, c1, d1));
        *reinterpret_cast<float2*>(QK_dst + r1 * CL + c0) = make_float2(scale_qk(r1, c0, d2), scale_qk(r1, c1, d3));
    }
    __syncthreads();

    // Scale sh_K_hi/lo IN PLACE by beta[i] * exp(G[i]) -> K_beta for W = T_inv @ K_beta!
    for (int i = warp; i < L; i += 8) {
        const float w_sc = sh_beta[i] * sh_eg[i];
        const uint2 kh = *reinterpret_cast<const uint2*>(&sh_K_hi[i][lane * 4]);
        const uint2 kl = *reinterpret_cast<const uint2*>(&sh_K_lo[i][lane * 4]);
        const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kh.x));
        const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kh.y));
        const float2 l0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kl.x));
        const float2 l1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kl.y));
        uint2 nh, nl;
        f32x2_to_bf16x2_hi_lo((h0.x + l0.x) * w_sc, (h0.y + l0.y) * w_sc, nh.x, nl.x);
        f32x2_to_bf16x2_hi_lo((h1.x + l1.x) * w_sc, (h1.y + l1.y) * w_sc, nh.y, nl.y);
        *reinterpret_cast<uint2*>(&sh_K_hi[i][lane * 4]) = nh;
        *reinterpret_cast<uint2*>(&sh_K_lo[i][lane * 4]) = nl;
    }

    // 4) Fast Block-16x16 In-Place FP32 Unit Lower-Triangular Inversion (8 CTA barriers vs 94!)
    if (warp < 3) {
        const int base = warp * 16;
        for (int i = 1; i < 16; ++i) {
            float val = 0.0f;
            if (lane < i) {
                float sum = 0.0f;
                for (int m = lane; m < i; ++m) {
                    sum = fmaf(sh_T[base + i][base + m], sh_T[base + m][base + lane], sum);
                }
                val = -sum;
            }
            __syncwarp();
            if (lane < i) sh_T[base + i][base + lane] = val;
            __syncwarp();
        }
    }
    __syncthreads();

    {
        const int br = tid >> 4;
        const int bc = tid & 15;
        float b10 = 0.0f, b20 = 0.0f, b21 = 0.0f;
        #pragma unroll
        for (int k = bc; k < 16; ++k) {
            const float inv00 = sh_T[k][bc];
            b10 = fmaf(sh_T[16 + br][k], inv00, b10);
            b20 = fmaf(sh_T[32 + br][k], inv00, b20);
            b21 = fmaf(sh_T[32 + br][16 + k], sh_T[16 + k][16 + bc], b21);
        }
        __syncthreads();
        sh_T[16 + br][bc] = b10;
        sh_T[32 + br][bc] = b20;
        sh_T[br][16 + bc] = b21;
        __syncthreads();

        float x10 = 0.0f, x21 = 0.0f;
        #pragma unroll
        for (int k = 0; k <= br; ++k) {
            x10 = fmaf(sh_T[16 + br][16 + k], sh_T[16 + k][bc], x10);
            x21 = fmaf(sh_T[32 + br][32 + k], sh_T[k][16 + bc], x21);
        }
        __syncthreads();
        sh_T[16 + br][bc] = -x10;
        sh_T[br][16 + bc] = -x21;
        __syncthreads();

        float tmp20 = sh_T[32 + br][bc];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            tmp20 = fmaf(sh_T[32 + br][16 + k], sh_T[16 + k][bc], tmp20);
        }
        const float x21_saved = sh_T[br][16 + bc];
        __syncthreads();
        sh_T[32 + br][bc]      = tmp20;
        sh_T[32 + br][16 + bc] = x21_saved;
        __syncthreads();

        float x20 = 0.0f;
        #pragma unroll
        for (int k = 0; k <= br; ++k) {
            x20 = fmaf(sh_T[32 + br][32 + k], sh_T[32 + k][bc], x20);
        }
        __syncthreads();
        sh_T[32 + br][bc] = -x20;
    }
    __syncthreads();

    // Convert lower-triangular T_inv -> 2-term BF16 sh_aux.t.hi/lo (overwriting done Q!)
    for (int idx = tid; idx < CL * CL; idx += 256) {
        const int i = idx / CL;
        const int j = idx - i * CL;
        const float v = (j <= i) ? sh_T[i][j] : 0.0f;
        const __nv_bfloat16 bh = __float2bfloat16_rn(v);
        sh_aux.t.hi[i][j] = bh;
        sh_aux.t.lo[i][j] = __float2bfloat16_rn(v - __bfloat162float(bh));
    }
    __syncthreads();

    // 5) Compute W = T_inv @ K_beta via 2-term BF16 TC -> ws_W (FP32)
    {
        float* W_dst = ws_W + ch_idx * CL * DK;
        for (int t_idx = warp; t_idx < 48; t_idx += 8) {
            const int tm = t_idx >> 4;
            const int tn = t_idx & 15;
            const int m0 = tm * 16;
            const int n0 = tn * 8;
            const int k_lim = (tm + 1) * 16;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int ks = 0; ks < k_lim; ks += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.hi[m0 + g][ks + tr * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.hi[m0 + g + 8][ks + tr * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.hi[m0 + g][ks + 8 + tr * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.hi[m0 + g + 8][ks + 8 + tr * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.lo[m0 + g][ks + tr * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.lo[m0 + g + 8][ks + tr * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.lo[m0 + g][ks + 8 + tr * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.lo[m0 + g + 8][ks + 8 + tr * 2]);
                const int col = n0 + g;
                const uint32_t bh0 = pack_bf162_u32(sh_K_hi[ks + tr * 2][col],     sh_K_hi[ks + tr * 2 + 1][col]);
                const uint32_t bh1 = pack_bf162_u32(sh_K_hi[ks + 8 + tr * 2][col], sh_K_hi[ks + 8 + tr * 2 + 1][col]);
                const uint32_t bl0 = pack_bf162_u32(sh_K_lo[ks + tr * 2][col],     sh_K_lo[ks + tr * 2 + 1][col]);
                const uint32_t bl1 = pack_bf162_u32(sh_K_lo[ks + 8 + tr * 2][col], sh_K_lo[ks + 8 + tr * 2 + 1][col]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
            }
            const int r0 = m0 + g, r1 = r0 + 8;
            const int c0 = n0 + tr * 2;
            *reinterpret_cast<float2*>(W_dst + r0 * DK + c0) = make_float2(d0, d1);
            *reinterpret_cast<float2*>(W_dst + r1 * DK + c0) = make_float2(d2, d3);
        }
    }
    __syncthreads();

    // 6) Reuse sh_K_hi/lo[48][0..63] for beta*V -> compute U = T_inv @ (diag(beta) V) via 2-term BF16 TC -> ws_U (FP32)
    for (int idx = tid; idx < CL * DV; idx += 256) {
        const int i = idx / DV;
        const int d = idx - i * DV;
        float val = 0.0f;
        if (i < L) {
            const int r = i / P;
            const int p = i - r * P;
            val = sh_beta[i] * to_f32(v_tilde[((static_cast<size_t>(t0 + r) * H + h) * P + p) * DV + d]);
        }
        const __nv_bfloat16 bh = __float2bfloat16_rn(val);
        sh_K_hi[i][d] = bh;
        sh_K_lo[i][d] = __float2bfloat16_rn(val - __bfloat162float(bh));
    }
    __syncthreads();

    {
        float* U_dst = ws_U + ch_idx * CL * DV;
        for (int t_idx = warp; t_idx < 24; t_idx += 8) {
            const int tm = t_idx >> 3;
            const int tn = t_idx & 7;
            const int m0 = tm * 16;
            const int n0 = tn * 8;
            const int k_lim = (tm + 1) * 16;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int ks = 0; ks < k_lim; ks += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.hi[m0 + g][ks + tr * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.hi[m0 + g + 8][ks + tr * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.hi[m0 + g][ks + 8 + tr * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.hi[m0 + g + 8][ks + 8 + tr * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.lo[m0 + g][ks + tr * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.lo[m0 + g + 8][ks + tr * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.lo[m0 + g][ks + 8 + tr * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_aux.t.lo[m0 + g + 8][ks + 8 + tr * 2]);
                const int col = n0 + g;
                const uint32_t bh0 = pack_bf162_u32(sh_K_hi[ks + tr * 2][col],     sh_K_hi[ks + tr * 2 + 1][col]);
                const uint32_t bh1 = pack_bf162_u32(sh_K_hi[ks + 8 + tr * 2][col], sh_K_hi[ks + 8 + tr * 2 + 1][col]);
                const uint32_t bl0 = pack_bf162_u32(sh_K_lo[ks + tr * 2][col],     sh_K_lo[ks + tr * 2 + 1][col]);
                const uint32_t bl1 = pack_bf162_u32(sh_K_lo[ks + 8 + tr * 2][col], sh_K_lo[ks + 8 + tr * 2 + 1][col]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
            }
            const int r0 = m0 + g, r1 = r0 + 8;
            const int c0 = n0 + tr * 2;
            *reinterpret_cast<float2*>(U_dst + r0 * DV + c0) = make_float2(d0, d1);
            *reinterpret_cast<float2*>(U_dst + r1 * DV + c0) = make_float2(d2, d3);
        }
    }
}

// Stage 2: Persistent Register-Resident FP32 State S[64, 128] in MMA Layout + Blackwell 2-Term BF16 Tensor-Core
// Chunk Scan (15-bit mantissa accuracy <1e-4!) + Zero-Barrier 16-Token Parallel `o_norm`!
// Static SMEM = 46,592 B (<= 48 KB!), 256 threads (8 warps), 0B spills!
template <typename GateT, typename OutT>
__global__ __launch_bounds__(256, 2)
void gdp_prefill_wy_stage2_kernel(
    const float* __restrict__ ws_U,       // [nc, H, 48, 64]
    const float* __restrict__ ws_W,       // [nc, H, 48, 128]
    const float* __restrict__ ws_Ks,      // [nc, H, 48, 128]
    const float* __restrict__ ws_Qs,      // [nc, H, 16, 128]
    const float* __restrict__ ws_QK,      // [nc, H, 16, 48]
    const float* __restrict__ ws_G_last,  // [nc, H]
    const GateT* __restrict__ z_gate,     // [T, H, 64]
    const float* __restrict__ o_norm_w,   // [H, 64]
    const float* __restrict__ S_in,       // [H, 64, 128] or nullptr
    float* __restrict__ S_out,            // [H, 64, 128] or nullptr
    OutT* __restrict__ out,               // [T, H, 64]
    int T, int H, int num_chunks,
    float rms_norm_eps
) {
    constexpr int CT     = 16;
    constexpr int CL     = 48;
    constexpr int DK     = 128;
    constexpr int DV     = 64;
    constexpr int P      = 3;
    constexpr int DK_PAD = 136; // 68 u32 words -> 0 bank conflicts
    constexpr int CL_PAD = 56;  // 28 u32 words -> 0 bank conflicts

    const int h = static_cast<int>(blockIdx.x);
    if (h >= H) return;

    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int warp   = tid >> 5;                      // 0..7
    const int lane   = tid & 31;                      // 0..31
    const int g      = lane >> 2;                     // 0..7
    const int tr     = lane & 3;                      // 0..3
    const int warp_v = warp >> 1;                     // 0..3 (16 rows of Dv)
    const int warp_k = warp & 1;                      // 0..1 (64 cols of Dk)
    const int v0     = warp_v * 16;
    const int k0     = warp_k * 64;

    float s[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
    }

    if (S_in != nullptr) {
        const float* s_head = S_in + static_cast<size_t>(h) * DV * DK;
        const int r0 = v0 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = k0 + nt * 8 + tr * 2;
            const float2 lo = *reinterpret_cast<const float2*>(s_head + r0 * DK + c0);
            const float2 hi = *reinterpret_cast<const float2*>(s_head + r1 * DK + c0);
            s[nt][0] = lo.x; s[nt][1] = lo.y;
            s[nt][2] = hi.x; s[nt][3] = hi.y;
        }
    }

    // Total SMEM = 13,056*2 + 7,168*2 + 6,144 = 46,592 B (<= 48 KB!)
    __shared__ __nv_bfloat16 sh_mat_hi[CL][DK_PAD];  // 13,056 B (W_hi; then Qs_hi[0..15] + QK_hi[16..31]; then Ks_hi)
    __shared__ __nv_bfloat16 sh_mat_lo[CL][DK_PAD];  // 13,056 B (W_lo; then Qs_lo[0..15] + QK_lo[16..31]; then Ks_lo)
    __shared__ __nv_bfloat16 sh_delta_hi[DV][CL_PAD];//  7,168 B
    __shared__ __nv_bfloat16 sh_delta_lo[DV][CL_PAD];//  7,168 B
    __shared__ float         sh_part[DV][24];        //  6,144 B (2 sub-passes of 24 cols for S@W^T, & O[16, 64] = 4,096 B)

    auto load_f32_to_hi_lo = [](const float* src, __nv_bfloat16* dst_hi, __nv_bfloat16* dst_lo) {
        const float4 f4 = *reinterpret_cast<const float4*>(src);
        uint2 bh, bl;
        f32x2_to_bf16x2_hi_lo(f4.x, f4.y, bh.x, bl.x);
        f32x2_to_bf16x2_hi_lo(f4.z, f4.w, bh.y, bl.y);
        *reinterpret_cast<uint2*>(dst_hi) = bh;
        *reinterpret_cast<uint2*>(dst_lo) = bl;
    };

    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        const int t0    = chunk * CT;
        const int L_tok = min(CT, T - t0);
        const int L     = L_tok * P;
        const size_t ch_idx = static_cast<size_t>(chunk) * H + h;

        const float* U_src  = ws_U  + ch_idx * CL * DV;
        const float* W_src  = ws_W  + ch_idx * CL * DK;
        const float* Qs_src = ws_Qs + ch_idx * CT * DK;
        const float* QK_src = ws_QK + ch_idx * CT * CL;
        const float* Ks_src = ws_Ks + ch_idx * CL * DK;

        // 1) Load W[48, 128] -> sh_mat_hi/lo
        for (int idx4 = tid; idx4 < (CL * DK) / 4; idx4 += 256) {
            const int row = (idx4 * 4) >> 7;
            const int col = (idx4 * 4) & 127;
            if (row < L) {
                load_f32_to_hi_lo(W_src + idx4 * 4, &sh_mat_hi[row][col], &sh_mat_lo[row][col]);
            } else {
                *reinterpret_cast<uint2*>(&sh_mat_hi[row][col]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sh_mat_lo[row][col]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // 2) Compute Delta^T[64, 48] = U^T - S @ W^T in 2 sub-passes of 24 cols (3 N8 tiles) via 2-term BF16 TC!
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int n_sub = sub * 24;
            float ws_acc[3][4];
            #pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                ws_acc[nt][0] = 0.0f; ws_acc[nt][1] = 0.0f; ws_acc[nt][2] = 0.0f; ws_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
                f32x2_to_bf16x2_hi_lo(s[2 * kb][0],     s[2 * kb][1],     ah0, al0);
                f32x2_to_bf16x2_hi_lo(s[2 * kb][2],     s[2 * kb][3],     ah1, al1);
                f32x2_to_bf16x2_hi_lo(s[2 * kb + 1][0], s[2 * kb + 1][1], ah2, al2);
                f32x2_to_bf16x2_hi_lo(s[2 * kb + 1][2], s[2 * kb + 1][3], ah3, al3);
                const int kc = k0 + kb * 16;
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const int row_w = n_sub + nt * 8 + g;
                    const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[row_w][kc + tr * 2]);
                    const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[row_w][kc + 8 + tr * 2]);
                    const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[row_w][kc + tr * 2]);
                    const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[row_w][kc + 8 + tr * 2]);
                    mma_m16n8k16_bf16(ws_acc[nt][0], ws_acc[nt][1], ws_acc[nt][2], ws_acc[nt][3], ah0, ah1, ah2, ah3, bh0, bh1);
                    mma_m16n8k16_bf16(ws_acc[nt][0], ws_acc[nt][1], ws_acc[nt][2], ws_acc[nt][3], ah0, ah1, ah2, ah3, bl0, bl1);
                    mma_m16n8k16_bf16(ws_acc[nt][0], ws_acc[nt][1], ws_acc[nt][2], ws_acc[nt][3], al0, al1, al2, al3, bh0, bh1);
                }
            }
            if (warp_k == 0) {
                const int r0 = v0 + g, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const int lc0 = nt * 8 + tr * 2;
                    sh_part[r0][lc0 + 0] = ws_acc[nt][0];
                    sh_part[r0][lc0 + 1] = ws_acc[nt][1];
                    sh_part[r1][lc0 + 0] = ws_acc[nt][2];
                    sh_part[r1][lc0 + 1] = ws_acc[nt][3];
                }
            }
            __syncthreads();
            if (warp_k == 1) {
                const int r0 = v0 + g, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const int lc0 = nt * 8 + tr * 2;
                    const int c0 = n_sub + lc0, c1 = c0 + 1;
                    const float d0 = (c0 < L) ? (U_src[c0 * DV + r0] - (sh_part[r0][lc0 + 0] + ws_acc[nt][0])) : 0.0f;
                    const float d1 = (c1 < L) ? (U_src[c1 * DV + r0] - (sh_part[r0][lc0 + 1] + ws_acc[nt][1])) : 0.0f;
                    const float d2 = (c0 < L) ? (U_src[c0 * DV + r1] - (sh_part[r1][lc0 + 0] + ws_acc[nt][2])) : 0.0f;
                    const float d3 = (c1 < L) ? (U_src[c1 * DV + r1] - (sh_part[r1][lc0 + 1] + ws_acc[nt][3])) : 0.0f;
                    uint32_t h01, l01, h23, l23;
                    f32x2_to_bf16x2_hi_lo(d0, d1, h01, l01);
                    f32x2_to_bf16x2_hi_lo(d2, d3, h23, l23);
                    *reinterpret_cast<uint32_t*>(&sh_delta_hi[r0][c0]) = h01;
                    *reinterpret_cast<uint32_t*>(&sh_delta_lo[r0][c0]) = l01;
                    *reinterpret_cast<uint32_t*>(&sh_delta_hi[r1][c0]) = h23;
                    *reinterpret_cast<uint32_t*>(&sh_delta_lo[r1][c0]) = l23;
                }
            }
            __syncthreads();
        }

        // 3) Load Qs[16, 128] into sh_mat_hi/lo[0..15] AND QK[16, 48] into sh_mat_hi/lo[16..31][0..47]!
        for (int idx4 = tid; idx4 < (CT * DK) / 4; idx4 += 256) {
            const int row = (idx4 * 4) >> 7;
            const int col = (idx4 * 4) & 127;
            if (row < L_tok) {
                load_f32_to_hi_lo(Qs_src + idx4 * 4, &sh_mat_hi[row][col], &sh_mat_lo[row][col]);
            } else {
                *reinterpret_cast<uint2*>(&sh_mat_hi[row][col]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sh_mat_lo[row][col]) = make_uint2(0u, 0u);
            }
        }
        for (int idx4 = tid; idx4 < (CT * CL) / 4; idx4 += 256) {
            const int row = (idx4 * 4) / CL;
            const int col = (idx4 * 4) - row * CL;
            if (row < L_tok) {
                load_f32_to_hi_lo(QK_src + idx4 * 4, &sh_mat_hi[16 + row][col], &sh_mat_lo[16 + row][col]);
            } else {
                *reinterpret_cast<uint2*>(&sh_mat_hi[16 + row][col]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sh_mat_lo[16 + row][col]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // 4) Compute O[64, 16] = S @ Qs^T + Delta^T @ QK^T via 2-term BF16 TC!
        float o_acc[2][4];
        o_acc[0][0] = 0.0f; o_acc[0][1] = 0.0f; o_acc[0][2] = 0.0f; o_acc[0][3] = 0.0f;
        o_acc[1][0] = 0.0f; o_acc[1][1] = 0.0f; o_acc[1][2] = 0.0f; o_acc[1][3] = 0.0f;

        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
            f32x2_to_bf16x2_hi_lo(s[2 * kb][0],     s[2 * kb][1],     ah0, al0);
            f32x2_to_bf16x2_hi_lo(s[2 * kb][2],     s[2 * kb][3],     ah1, al1);
            f32x2_to_bf16x2_hi_lo(s[2 * kb + 1][0], s[2 * kb + 1][1], ah2, al2);
            f32x2_to_bf16x2_hi_lo(s[2 * kb + 1][2], s[2 * kb + 1][3], ah3, al3);
            const int kc = k0 + kb * 16;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[nt * 8 + g][kc + tr * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[nt * 8 + g][kc + 8 + tr * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[nt * 8 + g][kc + tr * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[nt * 8 + g][kc + 8 + tr * 2]);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], al0, al1, al2, al3, bh0, bh1);
            }
        }
        if (warp_k == 0) {
            #pragma unroll
            for (int ks = 0; ks < CL; ks += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[v0 + g][ks + tr * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[v0 + g + 8][ks + tr * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[v0 + g][ks + 8 + tr * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[v0 + g + 8][ks + 8 + tr * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[v0 + g][ks + tr * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[v0 + g + 8][ks + tr * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[v0 + g][ks + 8 + tr * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[v0 + g + 8][ks + 8 + tr * 2]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[16 + nt * 8 + g][ks + tr * 2]);
                    const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[16 + nt * 8 + g][ks + 8 + tr * 2]);
                    const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[16 + nt * 8 + g][ks + tr * 2]);
                    const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[16 + nt * 8 + g][ks + 8 + tr * 2]);
                    mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bh0, bh1);
                    mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bl0, bl1);
                    mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], al0, al1, al2, al3, bh0, bh1);
                }
            }
        }

        float* sh_O = &sh_part[0][0]; // 1,024 floats <= 1,536 floats in sh_part!
        if (warp_k == 0) {
            const int r0 = v0 + g, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int tok0 = nt * 8 + tr * 2;
                sh_O[(tok0 + 0) * DV + r0] = o_acc[nt][0];
                sh_O[(tok0 + 1) * DV + r0] = o_acc[nt][1];
                sh_O[(tok0 + 0) * DV + r1] = o_acc[nt][2];
                sh_O[(tok0 + 1) * DV + r1] = o_acc[nt][3];
            }
        }
        __syncthreads();
        if (warp_k == 1) {
            const int r0 = v0 + g, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int tok0 = nt * 8 + tr * 2;
                sh_O[(tok0 + 0) * DV + r0] += o_acc[nt][0];
                sh_O[(tok0 + 1) * DV + r0] += o_acc[nt][1];
                sh_O[(tok0 + 0) * DV + r1] += o_acc[nt][2];
                sh_O[(tok0 + 1) * DV + r1] += o_acc[nt][3];
            }
        }
        // Load Ks[48, 128] transposed into sh_Ks_hi/lo[128][50] (aliasing sh_mat_hi/lo: ZERO extra SMEM, bank-conflict-free!)
        auto sh_Ks_hi = reinterpret_cast<__nv_bfloat16(*)[50]>(&sh_mat_hi[0][0]);
        auto sh_Ks_lo = reinterpret_cast<__nv_bfloat16(*)[50]>(&sh_mat_lo[0][0]);
        for (int idx4 = tid; idx4 < (CL * DK) / 4; idx4 += 256) {
            const int row = (idx4 * 4) >> 7;
            const int col = (idx4 * 4) & 127;
            if (row < L) {
                const float4 f4 = *reinterpret_cast<const float4*>(Ks_src + idx4 * 4);
                uint32_t bh0, bl0, bh1, bl1;
                f32x2_to_bf16x2_hi_lo(f4.x, f4.y, bh0, bl0);
                f32x2_to_bf16x2_hi_lo(f4.z, f4.w, bh1, bl1);
                const auto* h0 = reinterpret_cast<const __nv_bfloat16*>(&bh0);
                const auto* l0 = reinterpret_cast<const __nv_bfloat16*>(&bl0);
                const auto* h1 = reinterpret_cast<const __nv_bfloat16*>(&bh1);
                const auto* l1 = reinterpret_cast<const __nv_bfloat16*>(&bl1);
                sh_Ks_hi[col + 0][row] = h0[0]; sh_Ks_hi[col + 1][row] = h0[1];
                sh_Ks_hi[col + 2][row] = h1[0]; sh_Ks_hi[col + 3][row] = h1[1];
                sh_Ks_lo[col + 0][row] = l0[0]; sh_Ks_lo[col + 1][row] = l0[1];
                sh_Ks_lo[col + 2][row] = l1[0]; sh_Ks_lo[col + 3][row] = l1[1];
            } else {
                const __nv_bfloat16 z = __float2bfloat16(0.0f);
                sh_Ks_hi[col + 0][row] = z; sh_Ks_hi[col + 1][row] = z;
                sh_Ks_hi[col + 2][row] = z; sh_Ks_hi[col + 3][row] = z;
                sh_Ks_lo[col + 0][row] = z; sh_Ks_lo[col + 1][row] = z;
                sh_Ks_lo[col + 2][row] = z; sh_Ks_lo[col + 3][row] = z;
            }
        }
        __syncthreads();

        // 5) Zero-barrier parallel gate-first per-head RMSNorm across ALL L_tok <= 16 tokens!
        const float ow0 = o_norm_w[static_cast<size_t>(h) * DV + lane];
        const float ow1 = o_norm_w[static_cast<size_t>(h) * DV + lane + 32];
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = warp + pass * 8;
            if (r < L_tok) {
                const size_t tok_h_off = (static_cast<size_t>(t0 + r) * H + h) * DV;
                const float z0 = to_f32(z_gate[tok_h_off + lane]);
                const float z1 = to_f32(z_gate[tok_h_off + lane + 32]);
                const float u0 = sh_O[r * DV + lane]      * silu_f32(z0);
                const float u1 = sh_O[r * DV + lane + 32] * silu_f32(z1);
                float ss = fmaf(u0, u0, u1 * u1);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float inv = rsqrtf(ss * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
                out[tok_h_off + lane]      = from_f32<OutT>(u0 * inv * ow0);
                out[tok_h_off + lane + 32] = from_f32<OutT>(u1 * inv * ow1);
            }
        }

        // 6) Update persistent FP32 state S = decay_chunk * S + Delta^T @ Ks via 2-term BF16 TC!
        const float decay_chunk = expf(ws_G_last[ch_idx]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] *= decay_chunk; s[nt][1] *= decay_chunk;
            s[nt][2] *= decay_chunk; s[nt][3] *= decay_chunk;
        }
        #pragma unroll
        for (int ks = 0; ks < CL; ks += 16) {
            const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[v0 + g][ks + tr * 2]);
            const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[v0 + g + 8][ks + tr * 2]);
            const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[v0 + g][ks + 8 + tr * 2]);
            const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[v0 + g + 8][ks + 8 + tr * 2]);
            const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[v0 + g][ks + tr * 2]);
            const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[v0 + g + 8][ks + tr * 2]);
            const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[v0 + g][ks + 8 + tr * 2]);
            const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[v0 + g + 8][ks + 8 + tr * 2]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d_col = k0 + nt * 8 + g;
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_Ks_hi[d_col][ks + tr * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_Ks_hi[d_col][ks + 8 + tr * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_Ks_lo[d_col][ks + tr * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_Ks_lo[d_col][ks + 8 + tr * 2]);
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], al0, al1, al2, al3, bh0, bh1);
            }
        }
        if (chunk + 1 < num_chunks) __syncthreads();
    }

    if (S_out != nullptr) {
        float* s_head = S_out + static_cast<size_t>(h) * DV * DK;
        const int r0 = v0 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = k0 + nt * 8 + tr * 2;
            *reinterpret_cast<float2*>(s_head + r0 * DK + c0) = make_float2(s[nt][0], s[nt][1]);
            *reinterpret_cast<float2*>(s_head + r1 * DK + c0) = make_float2(s[nt][2], s[nt][3]);
        }
    }
}

// Wave N2 Lever #6b: 4-CTA Cluster Dv-Split GDP WY Stage 2 (`96` CTAs on H=24 = 4x GPU occupancy!).
// Each cluster of 4 CTAs owns one head (`16` Dv rows/CTA), `256` threads (`8` warps x `16` Dk cols = ONLY 8 state regs/thread!),
// ~64 regs/thread (2x lower than 127-reg legacy!), 2x faster cooperative W/Qs/QK/Ks loads, 2x faster Step 6 (`Delta^T@Ks`),
// 3-warp parallel `Delta^T@QK^T`, and double-buffered `cluster.barrier_arrive/wait` overlapped with Step 6 Tensor Cores!
// Static SMEM = 43,136 B (<= 48 KB), 0B spills!
template <typename GateT, typename OutT>
__global__ __cluster_dims__(4, 1, 1) __launch_bounds__(256, 2)
void gdp_prefill_wy_stage2_dvsplit_cluster_kernel(
    const float* __restrict__ ws_U,       // [nc, H, 48, 64]
    const float* __restrict__ ws_W,       // [nc, H, 48, 128]
    const float* __restrict__ ws_Ks,      // [nc, H, 48, 128]
    const float* __restrict__ ws_Qs,      // [nc, H, 16, 128]
    const float* __restrict__ ws_QK,      // [nc, H, 16, 48]
    const float* __restrict__ ws_G_last,  // [nc, H]
    const GateT* __restrict__ z_gate,     // [T, H, 64]
    const float* __restrict__ o_norm_w,   // [H, 64]
    const float* __restrict__ S_in,       // [H, 64, 128] or nullptr
    float* __restrict__ S_out,            // [H, 64, 128] or nullptr
    OutT* __restrict__ out,               // [T, H, 64]
    int T, int H, int num_chunks,
    float rms_norm_eps
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int CT       = 16;
    constexpr int CL       = 48;
    constexpr int DK       = 128;
    constexpr int DV       = 64;
    constexpr int DV_SLICE = 16;
    constexpr int P        = 3;
    constexpr int DK_PAD   = 136; // 68 u32 words -> 0 bank conflicts
    constexpr int CL_PAD   = 56;  // 28 u32 words -> 0 bank conflicts

    const int v_slice = static_cast<int>(blockIdx.x); // 0..3
    const int h       = static_cast<int>(blockIdx.y); // 0..H-1
    if (h >= H) return;
    const int v_base  = v_slice * DV_SLICE;

    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int warp   = tid >> 5;                      // 0..7 (warp_k: 16 cols of Dk each!)
    const int lane   = tid & 31;                      // 0..31
    const int g      = lane >> 2;                     // 0..7
    const int tr     = lane & 3;                      // 0..3
    const int k0     = warp * 16;
    const int tok_t  = tid >> 4;                      // 0..15 (exact 1:1 mapping for 16 tokens x 16 Dv!)
    const int dv_loc = tid & 15;                      // 0..15

    // Persistent register-resident FP32 state slice S[16, 16] per warp = ONLY 8 FP32 regs!
    float s[2][4];
    s[0][0] = 0.0f; s[0][1] = 0.0f; s[0][2] = 0.0f; s[0][3] = 0.0f;
    s[1][0] = 0.0f; s[1][1] = 0.0f; s[1][2] = 0.0f; s[1][3] = 0.0f;

    if (S_in != nullptr) {
        const float* s_head = S_in + static_cast<size_t>(h) * DV * DK;
        const int r0 = v_base + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = k0 + nt * 8 + tr * 2;
            const float2 lo = *reinterpret_cast<const float2*>(s_head + r0 * DK + c0);
            const float2 hi = *reinterpret_cast<const float2*>(s_head + r1 * DK + c0);
            s[nt][0] = lo.x; s[nt][1] = lo.y;
            s[nt][2] = hi.x; s[nt][3] = hi.y;
        }
    }

    const float my_ow = o_norm_w[static_cast<size_t>(h) * DV + v_base + dv_loc];

    // Total SMEM = 13,056*2 + 1,792*2 + 13,056 + 1,024 + 128 = 43,904 B (<= 48 KB!)
    // Pad middle dim of `sh_part` to 17 (17*24 = 408 floats, 408 % 32 == 24 -> 0 bank conflicts across warps 0..7!)
    __shared__ __nv_bfloat16 sh_mat_hi[CL][DK_PAD];        // 13,056 B
    __shared__ __nv_bfloat16 sh_mat_lo[CL][DK_PAD];        // 13,056 B
    __shared__ __nv_bfloat16 sh_delta_hi[DV_SLICE][CL_PAD];//  1,792 B
    __shared__ __nv_bfloat16 sh_delta_lo[DV_SLICE][CL_PAD];//  1,792 B
    __shared__ float         sh_part[8][DV_SLICE + 1][24]; // 13,056 B (bank-conflict-free 8-warp reduction!)
    __shared__ float         sh_u[CT][DV_SLICE];           //  1,024 B
    __shared__ float         sh_ssq[2][CT];                //    128 B

    auto load_f32_to_hi_lo = [](const float* src, __nv_bfloat16* dst_hi, __nv_bfloat16* dst_lo) {
        const float4 f4 = *reinterpret_cast<const float4*>(src);
        uint2 bh, bl;
        f32x2_to_bf16x2_hi_lo(f4.x, f4.y, bh.x, bl.x);
        f32x2_to_bf16x2_hi_lo(f4.z, f4.w, bh.y, bl.y);
        *reinterpret_cast<uint2*>(dst_hi) = bh;
        *reinterpret_cast<uint2*>(dst_lo) = bl;
    };

    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();

    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        const int t0    = chunk * CT;
        const int L_tok = min(CT, T - t0);
        const int L     = L_tok * P;
        const size_t ch_idx = static_cast<size_t>(chunk) * H + h;

        const float* U_src  = ws_U  + ch_idx * CL * DV;
        const float* W_src  = ws_W  + ch_idx * CL * DK;
        const float* Qs_src = ws_Qs + ch_idx * CT * DK;
        const float* QK_src = ws_QK + ch_idx * CT * CL;
        const float* Ks_src = ws_Ks + ch_idx * CL * DK;

        // 1) Load W[48, 128] -> sh_mat_hi/lo (256 threads x 6 float4s/thread!)
        for (int idx4 = tid; idx4 < (CL * DK) / 4; idx4 += 256) {
            const int row = (idx4 * 4) >> 7;
            const int col = (idx4 * 4) & 127;
            if (row < L) {
                load_f32_to_hi_lo(W_src + idx4 * 4, &sh_mat_hi[row][col], &sh_mat_lo[row][col]);
            } else {
                *reinterpret_cast<uint2*>(&sh_mat_hi[row][col]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sh_mat_lo[row][col]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // Pre-pack S[16, 16] hi/lo ONCE per chunk (reused across both S@W^T sub-passes AND S@Qs^T!)
        uint32_t s_ah0, s_ah1, s_ah2, s_ah3, s_al0, s_al1, s_al2, s_al3;
        f32x2_to_bf16x2_hi_lo(s[0][0], s[0][1], s_ah0, s_al0);
        f32x2_to_bf16x2_hi_lo(s[0][2], s[0][3], s_ah1, s_al1);
        f32x2_to_bf16x2_hi_lo(s[1][0], s[1][1], s_ah2, s_al2);
        f32x2_to_bf16x2_hi_lo(s[1][2], s[1][3], s_ah3, s_al3);

        // 2) Delta^T[16, 48] = U^T - S @ W^T in 2 low-reg sub-passes of 24 cols (3 N8 tiles, 0 kb loop!)
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int n_sub = sub * 24;
            float ws_acc[3][4];
            #pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                ws_acc[nt][0] = 0.0f; ws_acc[nt][1] = 0.0f; ws_acc[nt][2] = 0.0f; ws_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int row_w = n_sub + nt * 8 + g;
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[row_w][k0 + tr * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[row_w][k0 + 8 + tr * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[row_w][k0 + tr * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[row_w][k0 + 8 + tr * 2]);
                mma_m16n8k16_bf16(ws_acc[nt][0], ws_acc[nt][1], ws_acc[nt][2], ws_acc[nt][3], s_ah0, s_ah1, s_ah2, s_ah3, bh0, bh1);
                mma_m16n8k16_bf16(ws_acc[nt][0], ws_acc[nt][1], ws_acc[nt][2], ws_acc[nt][3], s_ah0, s_ah1, s_ah2, s_ah3, bl0, bl1);
                mma_m16n8k16_bf16(ws_acc[nt][0], ws_acc[nt][1], ws_acc[nt][2], ws_acc[nt][3], s_al0, s_al1, s_al2, s_al3, bh0, bh1);
            }
            #pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int lc0 = nt * 8 + tr * 2;
                sh_part[warp][g][lc0 + 0]     = ws_acc[nt][0];
                sh_part[warp][g][lc0 + 1]     = ws_acc[nt][1];
                sh_part[warp][g + 8][lc0 + 0] = ws_acc[nt][2];
                sh_part[warp][g + 8][lc0 + 1] = ws_acc[nt][3];
            }
            __syncthreads();

            // 192 threads reduce 16 x 12 pairs in ONE step (0 loops, 0 int div!)
            if (tid < 192) {
                const int r   = tid & 15;           // 0..15 (coalesced along U_src!)
                const int lc0 = (tid >> 4) * 2;     // 0, 2, ..., 22
                const int lc1 = lc0 + 1;
                const int c0  = n_sub + lc0;
                const int c1  = c0 + 1;
                float sw0 = 0.0f, sw1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    sw0 += sh_part[w][r][lc0];
                    sw1 += sh_part[w][r][lc1];
                }
                const float d0 = (c0 < L) ? (U_src[c0 * DV + v_base + r] - sw0) : 0.0f;
                const float d1 = (c1 < L) ? (U_src[c1 * DV + v_base + r] - sw1) : 0.0f;
                uint32_t h01, l01;
                f32x2_to_bf16x2_hi_lo(d0, d1, h01, l01);
                *reinterpret_cast<uint32_t*>(&sh_delta_hi[r][c0]) = h01;
                *reinterpret_cast<uint32_t*>(&sh_delta_lo[r][c0]) = l01;
            }
            __syncthreads();
        }

        // 3) Load Qs[16, 128] into sh_mat_hi/lo[0..15] AND QK[16, 48] into sh_mat_hi/lo[16..31][0..47]
        for (int idx4 = tid; idx4 < (CT * DK) / 4; idx4 += 256) {
            const int row = (idx4 * 4) >> 7;
            const int col = (idx4 * 4) & 127;
            if (row < L_tok) {
                load_f32_to_hi_lo(Qs_src + idx4 * 4, &sh_mat_hi[row][col], &sh_mat_lo[row][col]);
            } else {
                *reinterpret_cast<uint2*>(&sh_mat_hi[row][col]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sh_mat_lo[row][col]) = make_uint2(0u, 0u);
            }
        }
        if (tid < (CT * CL) / 4) {
            const int row = (tid * 4) / CL;
            const int col = (tid * 4) - row * CL;
            if (row < L_tok) {
                load_f32_to_hi_lo(QK_src + tid * 4, &sh_mat_hi[16 + row][col], &sh_mat_lo[16 + row][col]);
            } else {
                *reinterpret_cast<uint2*>(&sh_mat_hi[16 + row][col]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sh_mat_lo[16 + row][col]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // 4) Compute O[16_dv, 16_tok] = S @ Qs^T + Delta^T @ QK^T (all 8 warps on S@Qs^T, warps 0..2 on Delta^T@QK^T!)
        float o_acc[2][4];
        o_acc[0][0] = 0.0f; o_acc[0][1] = 0.0f; o_acc[0][2] = 0.0f; o_acc[0][3] = 0.0f;
        o_acc[1][0] = 0.0f; o_acc[1][1] = 0.0f; o_acc[1][2] = 0.0f; o_acc[1][3] = 0.0f;

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[nt * 8 + g][k0 + tr * 2]);
            const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[nt * 8 + g][k0 + 8 + tr * 2]);
            const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[nt * 8 + g][k0 + tr * 2]);
            const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[nt * 8 + g][k0 + 8 + tr * 2]);
            mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], s_ah0, s_ah1, s_ah2, s_ah3, bh0, bh1);
            mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], s_ah0, s_ah1, s_ah2, s_ah3, bl0, bl1);
            mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], s_al0, s_al1, s_al2, s_al3, bh0, bh1);
        }
        if (warp < 3) {
            const int ks = warp * 16;
            const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[g][ks + tr * 2]);
            const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[g + 8][ks + tr * 2]);
            const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[g][ks + 8 + tr * 2]);
            const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[g + 8][ks + 8 + tr * 2]);
            const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[g][ks + tr * 2]);
            const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[g + 8][ks + tr * 2]);
            const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[g][ks + 8 + tr * 2]);
            const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[g + 8][ks + 8 + tr * 2]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[16 + nt * 8 + g][ks + tr * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_mat_hi[16 + nt * 8 + g][ks + 8 + tr * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[16 + nt * 8 + g][ks + tr * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_mat_lo[16 + nt * 8 + g][ks + 8 + tr * 2]);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], al0, al1, al2, al3, bh0, bh1);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int tok0 = nt * 8 + tr * 2;
            sh_part[warp][g][tok0 + 0]     = o_acc[nt][0];
            sh_part[warp][g][tok0 + 1]     = o_acc[nt][1];
            sh_part[warp][g + 8][tok0 + 0] = o_acc[nt][2];
            sh_part[warp][g + 8][tok0 + 1] = o_acc[nt][3];
        }
        __syncthreads();

        // 5) Reduce O + gate + partial `sh_ssq[buf]` (all 256 threads = 16x16 in ONE step!) AND load Ks[48, 128]!
        const int buf = chunk & 1;
        {
            float u = 0.0f;
            if (tok_t < L_tok) {
                float ov = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) ov += sh_part[w][dv_loc][tok_t];
                const float zv = to_f32(z_gate[(static_cast<size_t>(t0 + tok_t) * H + h) * DV + v_base + dv_loc]);
                u = ov * silu_f32(zv);
            }
            sh_u[tok_t][dv_loc] = u;
            float ss = u * u;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (dv_loc == 0) sh_ssq[buf][tok_t] = ss;
        }

        auto sh_Ks_hi = reinterpret_cast<__nv_bfloat16(*)[50]>(&sh_mat_hi[0][0]);
        auto sh_Ks_lo = reinterpret_cast<__nv_bfloat16(*)[50]>(&sh_mat_lo[0][0]);
        for (int idx4 = tid; idx4 < (CL * DK) / 4; idx4 += 256) {
            const int row = (idx4 * 4) >> 7;
            const int col = (idx4 * 4) & 127;
            if (row < L) {
                const float4 f4 = *reinterpret_cast<const float4*>(Ks_src + idx4 * 4);
                uint32_t bh0, bl0, bh1, bl1;
                f32x2_to_bf16x2_hi_lo(f4.x, f4.y, bh0, bl0);
                f32x2_to_bf16x2_hi_lo(f4.z, f4.w, bh1, bl1);
                const auto* h0 = reinterpret_cast<const __nv_bfloat16*>(&bh0);
                const auto* l0 = reinterpret_cast<const __nv_bfloat16*>(&bl0);
                const auto* h1 = reinterpret_cast<const __nv_bfloat16*>(&bh1);
                const auto* l1 = reinterpret_cast<const __nv_bfloat16*>(&bl1);
                sh_Ks_hi[col + 0][row] = h0[0]; sh_Ks_hi[col + 1][row] = h0[1];
                sh_Ks_hi[col + 2][row] = h1[0]; sh_Ks_hi[col + 3][row] = h1[1];
                sh_Ks_lo[col + 0][row] = l0[0]; sh_Ks_lo[col + 1][row] = l0[1];
                sh_Ks_lo[col + 2][row] = l1[0]; sh_Ks_lo[col + 3][row] = l1[1];
            } else {
                const __nv_bfloat16 z = __float2bfloat16(0.0f);
                sh_Ks_hi[col + 0][row] = z; sh_Ks_hi[col + 1][row] = z;
                sh_Ks_hi[col + 2][row] = z; sh_Ks_hi[col + 3][row] = z;
                sh_Ks_lo[col + 0][row] = z; sh_Ks_lo[col + 1][row] = z;
                sh_Ks_lo[col + 2][row] = z; sh_Ks_lo[col + 3][row] = z;
            }
        }
        __syncthreads();

        // Launch DSMEM cluster barrier asynchronously while Step 6 runs Tensor Cores!
        auto arr_tok = cluster.barrier_arrive();

        // 6) Update persistent FP32 state S = decay_chunk * S + Delta^T @ Ks via 2-term BF16 TC (ONLY 2 N8 tiles/warp!)
        const float decay_chunk = expf(ws_G_last[ch_idx]);
        s[0][0] *= decay_chunk; s[0][1] *= decay_chunk; s[0][2] *= decay_chunk; s[0][3] *= decay_chunk;
        s[1][0] *= decay_chunk; s[1][1] *= decay_chunk; s[1][2] *= decay_chunk; s[1][3] *= decay_chunk;
        #pragma unroll
        for (int ks = 0; ks < CL; ks += 16) {
            const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[g][ks + tr * 2]);
            const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[g + 8][ks + tr * 2]);
            const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[g][ks + 8 + tr * 2]);
            const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_delta_hi[g + 8][ks + 8 + tr * 2]);
            const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[g][ks + tr * 2]);
            const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[g + 8][ks + tr * 2]);
            const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[g][ks + 8 + tr * 2]);
            const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_delta_lo[g + 8][ks + 8 + tr * 2]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int d_col = k0 + nt * 8 + g;
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_Ks_hi[d_col][ks + tr * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_Ks_hi[d_col][ks + 8 + tr * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_Ks_lo[d_col][ks + tr * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_Ks_lo[d_col][ks + 8 + tr * 2]);
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], al0, al1, al2, al3, bh0, bh1);
            }
        }

        // 7) Complete overlapped cluster barrier & emit normalized `out[t0..t0+L_tok-1, h, v_base..+15]`!
        cluster.barrier_wait(std::move(arr_tok));
        if (tok_t < L_tok) {
            float tot_ssq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                tot_ssq += cluster.map_shared_rank(sh_ssq[buf], r)[tok_t];
            }
            const float inv = rsqrtf(tot_ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
            out[(static_cast<size_t>(t0 + tok_t) * H + h) * DV + v_base + dv_loc] =
                from_f32<OutT>(sh_u[tok_t][dv_loc] * inv * my_ow);
        }
        if (chunk + 1 < num_chunks) __syncthreads();
    }

    if (S_out != nullptr) {
        float* s_head = S_out + static_cast<size_t>(h) * DV * DK;
        const int r0 = v_base + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = k0 + nt * 8 + tr * 2;
            *reinterpret_cast<float2*>(s_head + r0 * DK + c0) = make_float2(s[nt][0], s[nt][1]);
            *reinterpret_cast<float2*>(s_head + r1 * DK + c0) = make_float2(s[nt][2], s[nt][3]);
        }
    }
    cluster.sync();
#endif
}

template <typename QkvT = float, typename GateT = __half, typename OutT = __half>
inline void gdp_prefill_chunked(
    const QkvT* q_tilde, const QkvT* k_tilde, const QkvT* v_tilde,
    const GateT* z_gate, const GateT* b_raw, const GateT* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in, float* S_out,
    OutT* out,
    void* workspace,
    int T, int H = 24,
    float rms_norm_eps = 1e-5f,
    bool has_decay_lower_bound = false,
    float decay_lower_bound = 0.0f,
    cudaStream_t stream = nullptr
) {
    const int num_chunks = (T + kGdpPrefillChunkT - 1) / kGdpPrefillChunkT;
    const GdpPrefillWorkspace ws = gdp_bind_prefill_workspace(workspace, T, H, 128, 64, 3);
    dim3 g1(num_chunks, H);
    gdp_prefill_wy_stage1_kernel<QkvT, GateT><<<g1, 256, 0, stream>>>(
        q_tilde, k_tilde, v_tilde, b_raw, a_raw, A_log, dt_bias,
        ws.U, ws.W, ws.Ks, ws.Qs, ws.QK, ws.G_last,
        T, H, has_decay_lower_bound, decay_lower_bound);
    dim3 g2(4, H);
    gdp_prefill_wy_stage2_dvsplit_cluster_kernel<GateT, OutT><<<g2, 256, 0, stream>>>(
        ws.U, ws.W, ws.Ks, ws.Qs, ws.QK, ws.G_last,
        z_gate, o_norm_w, S_in, S_out, out,
        T, H, num_chunks, rms_norm_eps);
}

// ============================================================================
// 3. Clamped ReLU^2 (`relu(c * tanh(x / c))^2`, `c=16.0`) & Latent-MoE RMSNorm
// ============================================================================
template <typename InT, typename OutT>
__global__ __launch_bounds__(256)
void clamped_relu2_kernel(
    const InT* __restrict__ x_in,
    OutT* __restrict__ y_out,
    size_t n_elems,
    float clamp_scale,
    float inv_clamp_scale
) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
    auto eval_one = [&](float x) -> float {
        if (x > 0.0f) {
            const float t = clamp_scale * tanh_approx_f32(x * inv_clamp_scale);
            return t * t;
        }
        return 0.0f;
    };

    if (idx + 4 <= n_elems) {
        float x0, x1, x2, x3;
        if constexpr (std::is_same_v<InT, __half>) {
            const uint2 raw = *reinterpret_cast<const uint2*>(x_in + idx);
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            x0 = f0.x; x1 = f0.y; x2 = f1.x; x3 = f1.y;
        } else if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
            const uint2 raw = *reinterpret_cast<const uint2*>(x_in + idx);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(b2[0]);
            const float2 f1 = __bfloat1622float2(b2[1]);
            x0 = f0.x; x1 = f0.y; x2 = f1.x; x3 = f1.y;
        } else {
            const float4 f4 = *reinterpret_cast<const float4*>(x_in + idx);
            x0 = f4.x; x1 = f4.y; x2 = f4.z; x3 = f4.w;
        }

        const float y0 = eval_one(x0);
        const float y1 = eval_one(x1);
        const float y2 = eval_one(x2);
        const float y3 = eval_one(x3);

        if constexpr (std::is_same_v<OutT, __half>) {
            uint2 out_raw;
            auto* h2 = reinterpret_cast<__half2*>(&out_raw);
            h2[0] = __floats2half2_rn(y0, y1);
            h2[1] = __floats2half2_rn(y2, y3);
            *reinterpret_cast<uint2*>(y_out + idx) = out_raw;
        } else if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            uint2 out_raw;
            auto* b2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
            b2[0] = __floats2bfloat162_rn(y0, y1);
            b2[1] = __floats2bfloat162_rn(y2, y3);
            *reinterpret_cast<uint2*>(y_out + idx) = out_raw;
        } else {
            *reinterpret_cast<float4*>(y_out + idx) = make_float4(y0, y1, y2, y3);
        }
    } else {
        for (size_t i = idx; i < n_elems; ++i) {
            y_out[i] = from_f32<OutT>(eval_one(to_f32(x_in[i])));
        }
    }
}

template <typename InT = __half, typename OutT = __half>
inline void clamped_relu2(
    const InT* x_in, OutT* y_out,
    size_t n_elems,
    float clamp_scale = 16.0f,
    cudaStream_t stream = nullptr
) {
    const size_t n4 = (n_elems + 3) / 4;
    const unsigned int grid = static_cast<unsigned int>((n4 + 255) / 256);
    clamped_relu2_kernel<InT, OutT><<<grid, 256, 0, stream>>>(
        x_in, y_out, n_elems, clamp_scale, 1.0f / clamp_scale);
}

// Standalone Latent-MoE `routed_expert_norm` (RMSNorm on `D_lat = 768`, `eps = 1e-5`)
template <typename InT, typename OutT>
__global__ __launch_bounds__(256)
void routed_expert_norm_kernel(
    const InT* __restrict__ x_in,       // [T, D]
    const float* __restrict__ weight,   // [D] FP32
    OutT* __restrict__ y_out,           // [T, D]
    int T, int D, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const InT* row_in = x_in + static_cast<size_t>(t) * D;
    OutT* row_out     = y_out + static_cast<size_t>(t) * D;
    __shared__ float sh_red[8];

    // Fast 1-pass register path for exact Nano latent_dim == 768 (3 elements/thread!)
    if (D == 768) {
        const float x0 = to_f32(row_in[tid]);
        const float x1 = to_f32(row_in[tid + 256]);
        const float x2 = to_f32(row_in[tid + 512]);
        float ss = fmaf(x0, x0, fmaf(x1, x1, x2 * x2));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            if (lane == 0) sh_red[0] = rsqrtf(s * (1.0f / 768.0f) + eps);
        }
        __syncthreads();
        const float inv = sh_red[0];
        row_out[tid]       = from_f32<OutT>(x0 * inv * weight[tid]);
        row_out[tid + 256] = from_f32<OutT>(x1 * inv * weight[tid + 256]);
        row_out[tid + 512] = from_f32<OutT>(x2 * inv * weight[tid + 512]);
        return;
    }

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = to_f32(row_in[d]);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh_red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sh_red[0];
    for (int d = tid; d < D; d += 256) {
        row_out[d] = from_f32<OutT>(to_f32(row_in[d]) * inv * weight[d]);
    }
}

template <typename InT = float, typename OutT = __half>
inline void routed_expert_norm(
    const InT* x_in, const float* weight, OutT* y_out,
    int T, int D = 768, float eps = 1e-5f,
    cudaStream_t stream = nullptr
) {
    routed_expert_norm_kernel<InT, OutT><<<T, 256, 0, stream>>>(x_in, weight, y_out, T, D, eps);
}

// Fused CSR weighted expert reduction + `routed_expert_norm` in latent space (`D_lat = 768`)
template <typename ExpOutT, typename OutT>
__global__ __launch_bounds__(256)
void latent_moe_reduce_rmsnorm_kernel(
    const ExpOutT* __restrict__ expert_out,    // [T * K, D] (in CSR order if tok_slot_map != nullptr)
    const float* __restrict__ raw_w,           // [T * K] routing weights
    const int32_t* __restrict__ tok_slot_map,  // optional [T * K] (t*K+k -> CSR dst)
    const float* __restrict__ norm_weight,     // [D] FP32
    OutT* __restrict__ y_out,                  // [T, D]
    int T, int K, int D, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_red[8];
    __shared__ int32_t sh_slot[16];
    __shared__ float   sh_w[16];

    if (tid < K) {
        const int idx = t * K + tid;
        sh_slot[tid] = (tok_slot_map != nullptr) ? tok_slot_map[idx] : idx;
        sh_w[tid]    = raw_w[idx];
    }
    __syncthreads();

    OutT* row_out = y_out + static_cast<size_t>(t) * D;
    if (D == 768) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float w = sh_w[k];
            const ExpOutT* er = expert_out + static_cast<size_t>(sh_slot[k]) * 768;
            a0 = fmaf(w, to_f32(er[tid]),       a0);
            a1 = fmaf(w, to_f32(er[tid + 256]), a1);
            a2 = fmaf(w, to_f32(er[tid + 512]), a2);
        }
        float ss = fmaf(a0, a0, fmaf(a1, a1, a2 * a2));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            if (lane == 0) sh_red[0] = rsqrtf(s * (1.0f / 768.0f) + eps);
        }
        __syncthreads();
        const float inv = sh_red[0];
        row_out[tid]       = from_f32<OutT>(a0 * inv * norm_weight[tid]);
        row_out[tid + 256] = from_f32<OutT>(a1 * inv * norm_weight[tid + 256]);
        row_out[tid + 512] = from_f32<OutT>(a2 * inv * norm_weight[tid + 512]);
        return;
    }

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fmaf(sh_w[k], to_f32(expert_out[static_cast<size_t>(sh_slot[k]) * D + d]), acc);
        }
        ss = fmaf(acc, acc, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh_red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sh_red[0];
    for (int d = tid; d < D; d += 256) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fmaf(sh_w[k], to_f32(expert_out[static_cast<size_t>(sh_slot[k]) * D + d]), acc);
        }
        row_out[d] = from_f32<OutT>(acc * inv * norm_weight[d]);
    }
}

template <typename ExpOutT = float, typename OutT = __half>
inline void latent_moe_reduce_rmsnorm(
    const ExpOutT* expert_out, const float* raw_w, const int32_t* tok_slot_map,
    const float* norm_weight, OutT* y_out,
    int T, int K = 10, int D = 768, float eps = 1e-5f,
    cudaStream_t stream = nullptr
) {
    latent_moe_reduce_rmsnorm_kernel<ExpOutT, OutT><<<T, 256, 0, stream>>>(
        expert_out, raw_w, tok_slot_map, norm_weight, y_out, T, K, D, eps);
}

// ============================================================================
// 4. GPU-Resident E<=512, Top-10 Router + CSR Compactor (`nemochonk_router_topk_csr`)
//    Supports BOTH:
//      - `RouterMode::DS3_SIGMOID_SCORE_BIAS` (Mistral 5 Nano: sigmoid + router_biases + scale 3.16)
//      - `RouterMode::SOFTMAX_TOPK`           (Qwen 3.8 Flash-Next: softmax top-10)
//    Zero CPU-GPU sync, CUDA-Graph capturable for decode (T=1..16) and prefill (T>16)!
// ============================================================================
enum class RouterMode : int {
    DS3_SIGMOID_SCORE_BIAS = 0,
    SOFTMAX_TOPK           = 1,
};

// Stage A (Decode T <= 4): Cooperative multi-warp coalesced streaming GEMV (`X[T, H] @ W[N, H]^T -> Y[T, N]`).
// Eliminates tiny-N under-utilization (`N=4, 24, 72, 128` -> 8 warps/row = 1.5 uint4 iters at H=3072!),
// uses `__half22float2` / `__bfloat1622float2`, 0 atomics, 100% deterministic, 0B spills!
template <int ROWS_PER_CTA, int T_MAX, typename ActT, typename WeightT, typename OutT = float>
__global__ __launch_bounds__(256)
void small_proj_gemv_coop_kernel(
    const ActT* __restrict__ X,         // [T, H]
    const WeightT* __restrict__ W,      // [N, H]
    OutT* __restrict__ Y,               // [T, N]
    int T, int N, int H
) {
    static_assert(ROWS_PER_CTA == 1 || ROWS_PER_CTA == 2, "ROWS_PER_CTA must be 1 or 2");
    static_assert(T_MAX == 1 || T_MAX == 4, "T_MAX must be 1 or 4");
    constexpr int WARPS_PER_ROW = 8 / ROWS_PER_CTA; // 8 or 4
    constexpr int THREADS_PER_ROW = WARPS_PER_ROW * 32; // 256 or 128

    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int warp     = tid >> 5;                      // 0..7
    const int lane     = tid & 31;                      // 0..31
    const int row_in_b = (ROWS_PER_CTA == 1) ? 0 : (warp >> 2);
    const int w_in_row = (ROWS_PER_CTA == 1) ? warp : (warp & 3);
    const int t_in_row = w_in_row * 32 + lane;          // 0..THREADS_PER_ROW-1
    const int n        = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + row_in_b;

    const bool valid_row = (n < N);
    const WeightT* wr = valid_row ? (W + static_cast<size_t>(n) * H) : W;
    const uint64_t pol = optc_l2_evict_first_policy();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (valid_row) {
        if constexpr ((std::is_same_v<ActT, __half> || std::is_same_v<ActT, __nv_bfloat16>) &&
                      (std::is_same_v<WeightT, __half> || std::is_same_v<WeightT, __nv_bfloat16>)) {
            if ((H & 7) == 0) {
                auto decode8 = [](const uint4& raw, float& f0, float& f1, float& f2, float& f3,
                                  float& f4, float& f5, float& f6, float& f7, auto tag) {
                    using T = decltype(tag);
                    if constexpr (std::is_same_v<T, __half>) {
                        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
                        const float2 p0 = __half22float2(h2[0]);
                        const float2 p1 = __half22float2(h2[1]);
                        const float2 p2 = __half22float2(h2[2]);
                        const float2 p3 = __half22float2(h2[3]);
                        f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
                        f4 = p2.x; f5 = p2.y; f6 = p3.x; f7 = p3.y;
                    } else {
                        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                        const float2 p0 = __bfloat1622float2(b2[0]);
                        const float2 p1 = __bfloat1622float2(b2[1]);
                        const float2 p2 = __bfloat1622float2(b2[2]);
                        const float2 p3 = __bfloat1622float2(b2[3]);
                        f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
                        f4 = p2.x; f5 = p2.y; f6 = p3.x; f7 = p3.y;
                    }
                };
                for (int i = t_in_row * 8; i < H; i += THREADS_PER_ROW * 8) {
                    const uint4 wraw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + i), pol);
                    float wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7;
                    decode8(wraw, wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7, WeightT{});

                    auto dot8 = [&](int tk, float& acc) {
                        const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * H + i);
                        float xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7;
                        decode8(xraw, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, ActT{});
                        acc = fmaf(xf0, wf0, fmaf(xf1, wf1, fmaf(xf2, wf2, fmaf(xf3, wf3, acc))));
                        acc = fmaf(xf4, wf4, fmaf(xf5, wf5, fmaf(xf6, wf6, fmaf(xf7, wf7, acc))));
                    };
                    dot8(0, acc0);
                    if constexpr (T_MAX > 1) {
                        if (T > 1) dot8(1, acc1);
                        if (T > 2) dot8(2, acc2);
                        if (T > 3) dot8(3, acc3);
                    }
                }
            } else {
                for (int i = t_in_row; i < H; i += THREADS_PER_ROW) {
                    const float w = to_f32(wr[i]);
                    acc0 = fmaf(to_f32(X[i]), w, acc0);
                    if constexpr (T_MAX > 1) {
                        if (T > 1) acc1 = fmaf(to_f32(X[static_cast<size_t>(1) * H + i]), w, acc1);
                        if (T > 2) acc2 = fmaf(to_f32(X[static_cast<size_t>(2) * H + i]), w, acc2);
                        if (T > 3) acc3 = fmaf(to_f32(X[static_cast<size_t>(3) * H + i]), w, acc3);
                    }
                }
            }
        } else {
            for (int i = t_in_row; i < H; i += THREADS_PER_ROW) {
                const float w = to_f32(wr[i]);
                acc0 = fmaf(to_f32(X[i]), w, acc0);
                if constexpr (T_MAX > 1) {
                    if (T > 1) acc1 = fmaf(to_f32(X[static_cast<size_t>(1) * H + i]), w, acc1);
                    if (T > 2) acc2 = fmaf(to_f32(X[static_cast<size_t>(2) * H + i]), w, acc2);
                    if (T > 3) acc3 = fmaf(to_f32(X[static_cast<size_t>(3) * H + i]), w, acc3);
                }
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        if constexpr (T_MAX > 1) {
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            acc2 += __shfl_down_sync(0xffffffffu, acc2, o);
            acc3 += __shfl_down_sync(0xffffffffu, acc3, o);
        }
    }

    __shared__ float sh_red[ROWS_PER_CTA][WARPS_PER_ROW][T_MAX];
    if (lane == 0) {
        sh_red[row_in_b][w_in_row][0] = acc0;
        if constexpr (T_MAX > 1) {
            sh_red[row_in_b][w_in_row][1] = acc1;
            sh_red[row_in_b][w_in_row][2] = acc2;
            sh_red[row_in_b][w_in_row][3] = acc3;
        }
    }
    __syncthreads();

    if (valid_row && w_in_row == 0 && lane < T) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_ROW; ++w) {
            sum += sh_red[row_in_b][w][lane];
        }
        Y[static_cast<size_t>(lane) * N + n] = from_f32<OutT>(sum);
    }
}

// Stage A (Verify T=5..16 & Small-N Prefill N<=96): Blackwell Tensor Core Split-K-in-CTA GEMM
// Tile: BM=16, BN=8, BK=256 (8 warps x K=32), uint4 128-bit loads, ZERO int div, 16.4 KB SMEM, 0B spills!
// Reads W ONCE across all 16 rows (4x less W traffic at B=16!) and scales cleanly to N=4, 24, 72!
template <bool USE_BF16_MMA, typename ActT, typename WeightT, typename OutT = float>
__global__ __launch_bounds__(256)
void small_proj_tc_m16_n8_k256_kernel(
    const ActT* __restrict__ X,         // [T, H]
    const WeightT* __restrict__ W,      // [N, H]
    OutT* __restrict__ Y,               // [T, N]
    int T, int N, int H
) {
    using MmaT = std::conditional_t<USE_BF16_MMA, __nv_bfloat16, __half>;
    constexpr int BM     = 16;
    constexpr int BN     = 8;
    constexpr int BK     = 256;
    constexpr int BK_PAD = 264; // 16B aligned & 132 u32 words (132 % 32 == 4 -> 0 bank conflicts!)

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    if (m0 >= T || n0 >= N) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7 (each warp owns 32 of K!)
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    __shared__ MmaT  sh_A[BM][BK_PAD];   // 8,448 B
    __shared__ MmaT  sh_B[BN][BK_PAD];   // 4,224 B
    __shared__ float sh_C[8][BM][BN];    // 4,096 B (total 16,768 B <= 48 KB!)

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const bool fast_vec = ((H & 7) == 0);
    const int wk0 = warp * 32;

    for (int k0 = 0; k0 < H; k0 += BK) {
        if (fast_vec && (k0 + BK <= H)) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx8 = tid + p * 256;
                const int r = idx8 >> 5;        // 0..15
                const int c = (idx8 & 31) << 3; // 0..248
                const int gr = m0 + r;
                if (gr < T) {
                    if constexpr (std::is_same_v<ActT, MmaT>) {
                        *reinterpret_cast<uint4*>(&sh_A[r][c]) =
                            *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gr) * H + k0 + c);
                    } else {
                        const ActT* src = X + static_cast<size_t>(gr) * H + k0 + c;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) sh_A[r][c + u] = from_f32<MmaT>(to_f32(src[u]));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sh_A[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            {
                const int r = tid >> 5;        // 0..7
                const int c = (tid & 31) << 3; // 0..248
                const int gr = n0 + r;
                if (gr < N) {
                    if constexpr (std::is_same_v<WeightT, MmaT>) {
                        *reinterpret_cast<uint4*>(&sh_B[r][c]) =
                            *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gr) * H + k0 + c);
                    } else {
                        const WeightT* src = W + static_cast<size_t>(gr) * H + k0 + c;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) sh_B[r][c + u] = from_f32<MmaT>(to_f32(src[u]));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sh_B[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += 256) {
                const int r = idx >> 8;
                const int c = idx & 255;
                const int gr = m0 + r, gc = k0 + c;
                sh_A[r][c] = (gr < T && gc < H) ? from_f32<MmaT>(to_f32(X[static_cast<size_t>(gr) * H + gc]))
                                                : from_f32<MmaT>(0.0f);
            }
            for (int idx = tid; idx < BN * BK; idx += 256) {
                const int r = idx >> 8;
                const int c = idx & 255;
                const int gr = n0 + r, gc = k0 + c;
                sh_B[r][c] = (gr < N && gc < H) ? from_f32<MmaT>(to_f32(W[static_cast<size_t>(gr) * H + gc]))
                                                : from_f32<MmaT>(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk0 + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_A[g][kc + tr * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_A[g + 8][kc + tr * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_A[g][kc + 8 + tr * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_A[g + 8][kc + 8 + tr * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_B[g][kc + tr * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_B[g][kc + 8 + tr * 2]);
            if constexpr (USE_BF16_MMA) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    sh_C[warp][g][tr * 2 + 0]     = d0;
    sh_C[warp][g][tr * 2 + 1]     = d1;
    sh_C[warp][g + 8][tr * 2 + 0] = d2;
    sh_C[warp][g + 8][tr * 2 + 1] = d3;
    __syncthreads();

    if (tid < BM * BN) {
        const int r = tid >> 3;
        const int c = tid & 7;
        const int gr = m0 + r;
        const int gc = n0 + c;
        if (gr < T && gc < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh_C[w][r][c];
            Y[static_cast<size_t>(gr) * N + gc] = from_f32<OutT>(sum);
        }
    }
}

// Stage A (Prefill T > 16, N > 96): Blackwell Tensor Core GEMM `BM=32, BN=32, BK=128` (8 warps = 2M x 2N x 2K).
// Vectorized uint4 128-bit loads, ZERO int div, 21.5 KB SMEM (<= 48 KB), 0B spills!
template <bool USE_BF16_MMA, typename ActT, typename WeightT, typename OutT = float>
__global__ __launch_bounds__(256)
void small_proj_tc_m32_n32_k128_kernel(
    const ActT* __restrict__ X,         // [T, H]
    const WeightT* __restrict__ W,      // [N, H]
    OutT* __restrict__ Y,               // [T, N]
    int T, int N, int H
) {
    using MmaT = std::conditional_t<USE_BF16_MMA, __nv_bfloat16, __half>;
    constexpr int BM     = 32;
    constexpr int BN     = 32;
    constexpr int BK     = 128;
    constexpr int BK_PAD = 136; // 16B aligned & 68 u32 words (68 % 32 == 4 -> 0 bank conflicts!)

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    if (m0 >= T || n0 >= N) return;

    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int warp   = tid >> 5;                      // 0..7
    const int lane   = tid & 31;
    const int g      = lane >> 2;                     // 0..7
    const int tr     = lane & 3;                      // 0..3
    const int warp_m = (warp >> 2) & 1;               // 0..1 (16 rows each)
    const int warp_n = (warp >> 1) & 1;               // 0..1 (16 cols = 2 N8s each)
    const int warp_k = warp & 1;                      // 0..1 (64 of K each)

    __shared__ MmaT  sh_A[BM][BK_PAD];   // 8,704 B
    __shared__ MmaT  sh_B[BN][BK_PAD];   // 8,704 B
    __shared__ float sh_C[BM][BN];       // 4,096 B (total 21,504 B <= 48 KB!)

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool fast_vec = ((H & 7) == 0);
    const int wm = warp_m * 16;
    const int wn = warp_n * 16;
    const int wk = warp_k * 64;

    for (int k0 = 0; k0 < H; k0 += BK) {
        if (fast_vec && (k0 + BK <= H)) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx8 = tid + p * 256;
                const int r = idx8 >> 4;        // 0..31
                const int c = (idx8 & 15) << 3; // 0..120
                const int gr = m0 + r;
                if (gr < T) {
                    if constexpr (std::is_same_v<ActT, MmaT>) {
                        *reinterpret_cast<uint4*>(&sh_A[r][c]) =
                            *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gr) * H + k0 + c);
                    } else {
                        const ActT* src = X + static_cast<size_t>(gr) * H + k0 + c;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) sh_A[r][c + u] = from_f32<MmaT>(to_f32(src[u]));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sh_A[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx8 = tid + p * 256;
                const int r = idx8 >> 4;
                const int c = (idx8 & 15) << 3;
                const int gr = n0 + r;
                if (gr < N) {
                    if constexpr (std::is_same_v<WeightT, MmaT>) {
                        *reinterpret_cast<uint4*>(&sh_B[r][c]) =
                            *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gr) * H + k0 + c);
                    } else {
                        const WeightT* src = W + static_cast<size_t>(gr) * H + k0 + c;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) sh_B[r][c + u] = from_f32<MmaT>(to_f32(src[u]));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sh_B[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += 256) {
                const int r = idx >> 7;
                const int c = idx & 127;
                const int gr = m0 + r, gc = k0 + c;
                sh_A[r][c] = (gr < T && gc < H) ? from_f32<MmaT>(to_f32(X[static_cast<size_t>(gr) * H + gc]))
                                                : from_f32<MmaT>(0.0f);
            }
            for (int idx = tid; idx < BN * BK; idx += 256) {
                const int r = idx >> 7;
                const int c = idx & 127;
                const int gr = n0 + r, gc = k0 + c;
                sh_B[r][c] = (gr < N && gc < H) ? from_f32<MmaT>(to_f32(W[static_cast<size_t>(gr) * H + gc]))
                                                : from_f32<MmaT>(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_A[wm + g][kc + tr * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_A[wm + g + 8][kc + tr * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_A[wm + g][kc + 8 + tr * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_A[wm + g + 8][kc + 8 + tr * 2]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sh_B[wn + g][kc + tr * 2]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sh_B[wn + g][kc + 8 + tr * 2]);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sh_B[wn + 8 + g][kc + tr * 2]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sh_B[wn + 8 + g][kc + 8 + tr * 2]);
            if constexpr (USE_BF16_MMA) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
            } else {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
            }
        }
        __syncthreads();
    }

    const int r0 = wm + g;
    const int r1 = r0 + 8;
    const int c0 = wn + tr * 2;
    const int c1 = wn + 8 + tr * 2;
    if (warp_k == 0) {
        sh_C[r0][c0 + 0] = d0[0]; sh_C[r0][c0 + 1] = d0[1];
        sh_C[r1][c0 + 0] = d0[2]; sh_C[r1][c0 + 1] = d0[3];
        sh_C[r0][c1 + 0] = d1[0]; sh_C[r0][c1 + 1] = d1[1];
        sh_C[r1][c1 + 0] = d1[2]; sh_C[r1][c1 + 1] = d1[3];
    }
    __syncthreads();
    if (warp_k == 1) {
        const int gr0 = m0 + r0, gr1 = m0 + r1;
        const int gc0 = n0 + c0, gc1 = n0 + c1;
        if (gr0 < T && gc0 < N)     Y[static_cast<size_t>(gr0) * N + gc0]     = from_f32<OutT>(sh_C[r0][c0 + 0] + d0[0]);
        if (gr0 < T && gc0 + 1 < N) Y[static_cast<size_t>(gr0) * N + gc0 + 1] = from_f32<OutT>(sh_C[r0][c0 + 1] + d0[1]);
        if (gr1 < T && gc0 < N)     Y[static_cast<size_t>(gr1) * N + gc0]     = from_f32<OutT>(sh_C[r1][c0 + 0] + d0[2]);
        if (gr1 < T && gc0 + 1 < N) Y[static_cast<size_t>(gr1) * N + gc0 + 1] = from_f32<OutT>(sh_C[r1][c0 + 1] + d0[3]);
        if (gr0 < T && gc1 < N)     Y[static_cast<size_t>(gr0) * N + gc1]     = from_f32<OutT>(sh_C[r0][c1 + 0] + d1[0]);
        if (gr0 < T && gc1 + 1 < N) Y[static_cast<size_t>(gr0) * N + gc1 + 1] = from_f32<OutT>(sh_C[r0][c1 + 1] + d1[1]);
        if (gr1 < T && gc1 < N)     Y[static_cast<size_t>(gr1) * N + gc1]     = from_f32<OutT>(sh_C[r1][c1 + 0] + d1[2]);
        if (gr1 < T && gc1 + 1 < N) Y[static_cast<size_t>(gr1) * N + gc1 + 1] = from_f32<OutT>(sh_C[r1][c1 + 1] + d1[3]);
    }
}

// Wave N2 Lever #5a: Blackwell DSMEM Cluster Split-K TC GEMM (`BM=16, BN=8, BK in {128,256}`, `SK in {1,2,4,8}`)
// Uses `BK=256` for `SK in {1,2,4}` (halves K-loop barriers vs BK=128!) and `BK=128` for `SK=8` (3 exact tiles at H=3072!).
// Supports P_OUT in {1, 2, 3} horizontally fused projections sharing input `X` (e.g. `beta+decay`, `idx_wq_b+wk+w`)!
// Static SMEM <= 16.8 KB (<= 48 KB), ZERO workspace, ZERO atomics, 100% deterministic, CUDA-Graph safe!
template <int P_OUT, int SK, int BK, bool USE_BF16_MMA, typename ActT, typename WeightT, typename OutT>
__device__ __forceinline__ void small_proj_tc_m16_n8_splitk_body(
    const ActT* __restrict__ X,
    const WeightT* __restrict__ W0, OutT* __restrict__ Y0, int N0,
    const WeightT* __restrict__ W1, OutT* __restrict__ Y1, int N1,
    const WeightT* __restrict__ W2, OutT* __restrict__ Y2, int N2,
    int T, int H
) {
    static_assert(BK == 128 || BK == 256, "BK must be 128 or 256");
    using MmaT = std::conditional_t<USE_BF16_MMA, __nv_bfloat16, __half>;
    constexpr int BM      = 16;
    constexpr int BN      = 8;
    constexpr int BK_PAD  = BK + 8; // 16B aligned & bank-conflict-free
    constexpr int WK_STEP = BK / 8; // 16 or 32

    const int nt0    = (N0 + BN - 1) / BN;
    const int nt1    = (P_OUT >= 2) ? ((N1 + BN - 1) / BN) : 0;
    const int tile_n = static_cast<int>(blockIdx.x) / SK;
    const int sk     = static_cast<int>(blockIdx.x) - tile_n * SK;
    const int m0     = static_cast<int>(blockIdx.y) * BM;
    if (m0 >= T) return;

    const WeightT* W = W0;
    OutT*          Y = Y0;
    int            N = N0;
    int            n0 = tile_n * BN;
    if constexpr (P_OUT >= 2) {
        if (tile_n >= nt0) {
            if constexpr (P_OUT == 3) {
                if (tile_n >= nt0 + nt1) {
                    W  = W2; Y = Y2; N = N2;
                    n0 = (tile_n - nt0 - nt1) * BN;
                } else {
                    W  = W1; Y = Y1; N = N1;
                    n0 = (tile_n - nt0) * BN;
                }
            } else {
                W  = W1; Y = Y1; N = N1;
                n0 = (tile_n - nt0) * BN;
            }
        }
    }
    if (n0 >= N) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    __shared__ MmaT  sh_A[BM][BK_PAD];   // 4,352 B (BK=128) or 8,448 B (BK=256)
    __shared__ MmaT  sh_B[BN][BK_PAD];   // 2,176 B (BK=128) or 4,224 B (BK=256)
    __shared__ float sh_C[8][BM][BN];    // 4,096 B (total <= 16,768 B <= 48 KB!)

    const int k_tiles = (H + BK - 1) / BK;
    const int kt_beg  = (k_tiles * sk) / SK;
    const int kt_end  = (k_tiles * (sk + 1)) / SK;
    const bool fast_vec = ((H & 7) == 0);
    const int wk0 = warp * WK_STEP;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const int k0 = kt * BK;
        if (fast_vec && (k0 + BK <= H)) {
            if constexpr (BK == 256) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx8 = tid + p * 256;
                    const int r = idx8 >> 5;        // 0..15
                    const int c = (idx8 & 31) << 3; // 0..248
                    const int gr = m0 + r;
                    if (gr < T) {
                        if constexpr (std::is_same_v<ActT, MmaT>) {
                            *reinterpret_cast<uint4*>(&sh_A[r][c]) =
                                *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gr) * H + k0 + c);
                        } else {
                            const ActT* src = X + static_cast<size_t>(gr) * H + k0 + c;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) sh_A[r][c + u] = from_f32<MmaT>(to_f32(src[u]));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sh_A[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                {
                    const int r = tid >> 5;        // 0..7
                    const int c = (tid & 31) << 3; // 0..248
                    const int gr = n0 + r;
                    if (gr < N) {
                        if constexpr (std::is_same_v<WeightT, MmaT>) {
                            *reinterpret_cast<uint4*>(&sh_B[r][c]) =
                                *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gr) * H + k0 + c);
                        } else {
                            const WeightT* src = W + static_cast<size_t>(gr) * H + k0 + c;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) sh_B[r][c + u] = from_f32<MmaT>(to_f32(src[u]));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sh_B[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                {
                    const int r  = tid >> 4;        // 0..15
                    const int c  = (tid & 15) << 3; // 0..120
                    const int gr = m0 + r;
                    if (gr < T) {
                        if constexpr (std::is_same_v<ActT, MmaT>) {
                            *reinterpret_cast<uint4*>(&sh_A[r][c]) =
                                *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gr) * H + k0 + c);
                        } else {
                            const ActT* src = X + static_cast<size_t>(gr) * H + k0 + c;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) sh_A[r][c + u] = from_f32<MmaT>(to_f32(src[u]));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sh_A[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < 128) {
                    const int r  = tid >> 4;        // 0..7
                    const int c  = (tid & 15) << 3; // 0..120
                    const int gr = n0 + r;
                    if (gr < N) {
                        if constexpr (std::is_same_v<WeightT, MmaT>) {
                            *reinterpret_cast<uint4*>(&sh_B[r][c]) =
                                *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gr) * H + k0 + c);
                        } else {
                            const WeightT* src = W + static_cast<size_t>(gr) * H + k0 + c;
                            #pragma unroll
                            for (int u = 0; u < 8; ++u) sh_B[r][c + u] = from_f32<MmaT>(to_f32(src[u]));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sh_B[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        } else {
            constexpr int K_SHIFT = (BK == 256) ? 8 : 7;
            constexpr int K_MASK  = BK - 1;
            for (int idx = tid; idx < BM * BK; idx += 256) {
                const int r  = idx >> K_SHIFT;
                const int c  = idx & K_MASK;
                const int gr = m0 + r, gc = k0 + c;
                sh_A[r][c] = (gr < T && gc < H) ? from_f32<MmaT>(to_f32(X[static_cast<size_t>(gr) * H + gc]))
                                                : from_f32<MmaT>(0.0f);
            }
            for (int idx = tid; idx < BN * BK; idx += 256) {
                const int r  = idx >> K_SHIFT;
                const int c  = idx & K_MASK;
                const int gr = n0 + r, gc = k0 + c;
                sh_B[r][c] = (gr < N && gc < H) ? from_f32<MmaT>(to_f32(W[static_cast<size_t>(gr) * H + gc]))
                                                : from_f32<MmaT>(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < WK_STEP; ks += 16) {
            const int kc = wk0 + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_A[g][kc + tr * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_A[g + 8][kc + tr * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_A[g][kc + 8 + tr * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_A[g + 8][kc + 8 + tr * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_B[g][kc + tr * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_B[g][kc + 8 + tr * 2]);
            if constexpr (USE_BF16_MMA) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            } else {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    sh_C[warp][g][tr * 2 + 0]     = d0;
    sh_C[warp][g][tr * 2 + 1]     = d1;
    sh_C[warp][g + 8][tr * 2 + 0] = d2;
    sh_C[warp][g + 8][tr * 2 + 1] = d3;
    __syncthreads();

    float cta_sum = 0.0f;
    if (tid < BM * BN) {
        const int r = tid >> 3;
        const int c = tid & 7;
        #pragma unroll
        for (int w = 0; w < 8; ++w) cta_sum += sh_C[w][r][c];
        if constexpr (SK > 1) {
            sh_C[0][r][c] = cta_sum;
        } else {
            const int gr = m0 + r;
            const int gc = n0 + c;
            if (gr < T && gc < N) {
                Y[static_cast<size_t>(gr) * N + gc] = from_f32<OutT>(cta_sum);
            }
        }
    }

    if constexpr (SK > 1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        __syncthreads();
        cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
        cluster.sync();
        if (sk == 0 && tid < BM * BN) {
            const int r  = tid >> 3;
            const int c  = tid & 7;
            const int gr = m0 + r;
            const int gc = n0 + c;
            if (gr < T && gc < N) {
                float sum = cta_sum;
                #pragma unroll
                for (int rank = 1; rank < SK; ++rank) {
                    const float* peer = cluster.map_shared_rank(&sh_C[0][0][0], rank);
                    sum += peer[tid];
                }
                Y[static_cast<size_t>(gr) * N + gc] = from_f32<OutT>(sum);
            }
        }
        cluster.sync();
#endif
    }
}

template <int P_OUT, bool USE_BF16_MMA, typename ActT, typename WeightT, typename OutT>
__global__ __launch_bounds__(256)
void small_proj_tc_m16_n8_sk1_kernel(
    const ActT* __restrict__ X,
    const WeightT* __restrict__ W0, OutT* __restrict__ Y0, int N0,
    const WeightT* __restrict__ W1, OutT* __restrict__ Y1, int N1,
    const WeightT* __restrict__ W2, OutT* __restrict__ Y2, int N2,
    int T, int H
) {
    small_proj_tc_m16_n8_splitk_body<P_OUT, 1, 256, USE_BF16_MMA, ActT, WeightT, OutT>(
        X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
}

template <int P_OUT, int SK, int BK, bool USE_BF16_MMA, typename ActT, typename WeightT, typename OutT>
__global__ __cluster_dims__(SK, 1, 1) __launch_bounds__(256)
void small_proj_tc_m16_n8_sk_cluster_kernel(
    const ActT* __restrict__ X,
    const WeightT* __restrict__ W0, OutT* __restrict__ Y0, int N0,
    const WeightT* __restrict__ W1, OutT* __restrict__ Y1, int N1,
    const WeightT* __restrict__ W2, OutT* __restrict__ Y2, int N2,
    int T, int H
) {
    small_proj_tc_m16_n8_splitk_body<P_OUT, SK, BK, USE_BF16_MMA, ActT, WeightT, OutT>(
        X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
}

// Wave N2 Lever #5b: Multi-Output Cooperative GEMV (`T <= 4`, `P_OUT in {2, 3}`, shared input `X`!).
// Eliminates separate launches for `beta+decay` (32L) & `idx_wq_b+wk+w` (8L) with 0B spills & 100% determinism!
template <int P_OUT, int ROWS_PER_CTA, int T_MAX, typename ActT, typename WeightT, typename OutT>
__global__ __launch_bounds__(256, 4)
void small_proj_gemv_coop_multi_kernel(
    const ActT* __restrict__ X,
    const WeightT* __restrict__ W0, OutT* __restrict__ Y0, int N0,
    const WeightT* __restrict__ W1, OutT* __restrict__ Y1, int N1,
    const WeightT* __restrict__ W2, OutT* __restrict__ Y2, int N2,
    int T, int H
) {
    static_assert(P_OUT == 2 || P_OUT == 3, "P_OUT must be 2 or 3");
    static_assert(ROWS_PER_CTA == 1 || ROWS_PER_CTA == 2, "ROWS_PER_CTA must be 1 or 2");
    static_assert(T_MAX == 1 || T_MAX == 4, "T_MAX must be 1 or 4");
    constexpr int WARPS_PER_ROW   = 8 / ROWS_PER_CTA;
    constexpr int THREADS_PER_ROW = WARPS_PER_ROW * 32;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row_in_b = (ROWS_PER_CTA == 1) ? 0 : (warp >> 2);
    const int w_in_row = (ROWS_PER_CTA == 1) ? warp : (warp & 3);
    const int t_in_row = w_in_row * 32 + lane;
    const int g_row    = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + row_in_b;
    const int N_tot    = (P_OUT == 2) ? (N0 + N1) : (N0 + N1 + N2);

    const bool valid_row = (g_row < N_tot);
    const WeightT* W_sel = W0;
    OutT*          Y_sel = Y0;
    int            N_sel = N0;
    int            n_loc = g_row;
    if (g_row >= N0) {
        if constexpr (P_OUT == 3) {
            if (g_row >= N0 + N1) {
                W_sel = W2; Y_sel = Y2; N_sel = N2; n_loc = g_row - N0 - N1;
            } else {
                W_sel = W1; Y_sel = Y1; N_sel = N1; n_loc = g_row - N0;
            }
        } else {
            W_sel = W1; Y_sel = Y1; N_sel = N1; n_loc = g_row - N0;
        }
    }

    const WeightT* wr = valid_row ? (W_sel + static_cast<size_t>(n_loc) * H) : W0;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (valid_row) {
        if constexpr ((std::is_same_v<ActT, __half> || std::is_same_v<ActT, __nv_bfloat16>) &&
                      (std::is_same_v<WeightT, __half> || std::is_same_v<WeightT, __nv_bfloat16>)) {
            if ((H & 7) == 0) {
                auto decode8 = [](const uint4& raw, float& f0, float& f1, float& f2, float& f3,
                                  float& f4, float& f5, float& f6, float& f7, auto tag) {
                    using TTag = decltype(tag);
                    if constexpr (std::is_same_v<TTag, __half>) {
                        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
                        const float2 p0 = __half22float2(h2[0]);
                        const float2 p1 = __half22float2(h2[1]);
                        const float2 p2 = __half22float2(h2[2]);
                        const float2 p3 = __half22float2(h2[3]);
                        f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
                        f4 = p2.x; f5 = p2.y; f6 = p3.x; f7 = p3.y;
                    } else {
                        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                        const float2 p0 = __bfloat1622float2(b2[0]);
                        const float2 p1 = __bfloat1622float2(b2[1]);
                        const float2 p2 = __bfloat1622float2(b2[2]);
                        const float2 p3 = __bfloat1622float2(b2[3]);
                        f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
                        f4 = p2.x; f5 = p2.y; f6 = p3.x; f7 = p3.y;
                    }
                };
                for (int i = t_in_row * 8; i < H; i += THREADS_PER_ROW * 8) {
                    const uint4 wraw = *reinterpret_cast<const uint4*>(wr + i);
                    float wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7;
                    decode8(wraw, wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7, WeightT{});
                    auto dot8 = [&](int tk, float& acc) {
                        const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * H + i);
                        float xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7;
                        decode8(xraw, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7, ActT{});
                        acc = fmaf(xf0, wf0, fmaf(xf1, wf1, fmaf(xf2, wf2, fmaf(xf3, wf3, acc))));
                        acc = fmaf(xf4, wf4, fmaf(xf5, wf5, fmaf(xf6, wf6, fmaf(xf7, wf7, acc))));
                    };
                    dot8(0, acc0);
                    if constexpr (T_MAX > 1) {
                        if (T > 1) dot8(1, acc1);
                        if (T > 2) dot8(2, acc2);
                        if (T > 3) dot8(3, acc3);
                    }
                }
            } else {
                for (int i = t_in_row; i < H; i += THREADS_PER_ROW) {
                    const float w = to_f32(wr[i]);
                    acc0 = fmaf(to_f32(X[i]), w, acc0);
                    if constexpr (T_MAX > 1) {
                        if (T > 1) acc1 = fmaf(to_f32(X[static_cast<size_t>(1) * H + i]), w, acc1);
                        if (T > 2) acc2 = fmaf(to_f32(X[static_cast<size_t>(2) * H + i]), w, acc2);
                        if (T > 3) acc3 = fmaf(to_f32(X[static_cast<size_t>(3) * H + i]), w, acc3);
                    }
                }
            }
        } else {
            for (int i = t_in_row; i < H; i += THREADS_PER_ROW) {
                const float w = to_f32(wr[i]);
                acc0 = fmaf(to_f32(X[i]), w, acc0);
                if constexpr (T_MAX > 1) {
                    if (T > 1) acc1 = fmaf(to_f32(X[static_cast<size_t>(1) * H + i]), w, acc1);
                    if (T > 2) acc2 = fmaf(to_f32(X[static_cast<size_t>(2) * H + i]), w, acc2);
                    if (T > 3) acc3 = fmaf(to_f32(X[static_cast<size_t>(3) * H + i]), w, acc3);
                }
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        if constexpr (T_MAX > 1) {
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            acc2 += __shfl_down_sync(0xffffffffu, acc2, o);
            acc3 += __shfl_down_sync(0xffffffffu, acc3, o);
        }
    }

    __shared__ float sh_red[ROWS_PER_CTA][WARPS_PER_ROW][T_MAX];
    if (lane == 0) {
        sh_red[row_in_b][w_in_row][0] = acc0;
        if constexpr (T_MAX > 1) {
            sh_red[row_in_b][w_in_row][1] = acc1;
            sh_red[row_in_b][w_in_row][2] = acc2;
            sh_red[row_in_b][w_in_row][3] = acc3;
        }
    }
    __syncthreads();

    if (valid_row && w_in_row == 0 && lane < T) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_PER_ROW; ++w) sum += sh_red[row_in_b][w][lane];
        Y_sel[static_cast<size_t>(lane) * N_sel + n_loc] = from_f32<OutT>(sum);
    }
}

// Wave N2 Lever #5c: Multi-Output Prefill TC GEMM (`BM=32, BN=32, BK=128`, `P_OUT in {2, 3}`, `T > 16`)
template <int P_OUT, bool USE_BF16_MMA, typename ActT, typename WeightT, typename OutT>
__global__ __launch_bounds__(256)
void small_proj_tc_m32_n32_multi_kernel(
    const ActT* __restrict__ X,
    const WeightT* __restrict__ W0, OutT* __restrict__ Y0, int N0,
    const WeightT* __restrict__ W1, OutT* __restrict__ Y1, int N1,
    const WeightT* __restrict__ W2, OutT* __restrict__ Y2, int N2,
    int T, int H
) {
    using MmaT = std::conditional_t<USE_BF16_MMA, __nv_bfloat16, __half>;
    constexpr int BM     = 32;
    constexpr int BN     = 32;
    constexpr int BK     = 128;
    constexpr int BK_PAD = 136;

    const int nt0    = (N0 + BN - 1) / BN;
    const int nt1    = (N1 + BN - 1) / BN;
    const int tile_n = static_cast<int>(blockIdx.x);
    const int m0     = static_cast<int>(blockIdx.y) * BM;
    if (m0 >= T) return;

    const WeightT* W = W0;
    OutT*          Y = Y0;
    int            N = N0;
    int            n0 = tile_n * BN;
    if (tile_n >= nt0) {
        if constexpr (P_OUT == 3) {
            if (tile_n >= nt0 + nt1) {
                W = W2; Y = Y2; N = N2; n0 = (tile_n - nt0 - nt1) * BN;
            } else {
                W = W1; Y = Y1; N = N1; n0 = (tile_n - nt0) * BN;
            }
        } else {
            W = W1; Y = Y1; N = N1; n0 = (tile_n - nt0) * BN;
        }
    }
    if (n0 >= N) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tr     = lane & 3;
    const int warp_m = (warp >> 2) & 1;
    const int warp_n = (warp >> 1) & 1;
    const int warp_k = warp & 1;

    __shared__ MmaT  sh_A[BM][BK_PAD];
    __shared__ MmaT  sh_B[BN][BK_PAD];
    __shared__ float sh_C[BM][BN];

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool fast_vec = ((H & 7) == 0);
    const int wm = warp_m * 16;
    const int wn = warp_n * 16;
    const int wk = warp_k * 64;

    for (int k0 = 0; k0 < H; k0 += BK) {
        if (fast_vec && (k0 + BK <= H)) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx8 = tid + p * 256;
                const int r = idx8 >> 4;
                const int c = (idx8 & 15) << 3;
                const int gr = m0 + r;
                if (gr < T) {
                    if constexpr (std::is_same_v<ActT, MmaT>) {
                        *reinterpret_cast<uint4*>(&sh_A[r][c]) =
                            *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gr) * H + k0 + c);
                    } else {
                        const ActT* src = X + static_cast<size_t>(gr) * H + k0 + c;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) sh_A[r][c + u] = from_f32<MmaT>(to_f32(src[u]));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sh_A[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx8 = tid + p * 256;
                const int r = idx8 >> 4;
                const int c = (idx8 & 15) << 3;
                const int gr = n0 + r;
                if (gr < N) {
                    if constexpr (std::is_same_v<WeightT, MmaT>) {
                        *reinterpret_cast<uint4*>(&sh_B[r][c]) =
                            *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gr) * H + k0 + c);
                    } else {
                        const WeightT* src = W + static_cast<size_t>(gr) * H + k0 + c;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) sh_B[r][c + u] = from_f32<MmaT>(to_f32(src[u]));
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sh_B[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += 256) {
                const int r = idx >> 7;
                const int c = idx & 127;
                const int gr = m0 + r, gc = k0 + c;
                sh_A[r][c] = (gr < T && gc < H) ? from_f32<MmaT>(to_f32(X[static_cast<size_t>(gr) * H + gc]))
                                                : from_f32<MmaT>(0.0f);
            }
            for (int idx = tid; idx < BN * BK; idx += 256) {
                const int r = idx >> 7;
                const int c = idx & 127;
                const int gr = n0 + r, gc = k0 + c;
                sh_B[r][c] = (gr < N && gc < H) ? from_f32<MmaT>(to_f32(W[static_cast<size_t>(gr) * H + gc]))
                                                : from_f32<MmaT>(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&sh_A[wm + g][kc + tr * 2]);
            const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&sh_A[wm + g + 8][kc + tr * 2]);
            const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&sh_A[wm + g][kc + 8 + tr * 2]);
            const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&sh_A[wm + g + 8][kc + 8 + tr * 2]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sh_B[wn + g][kc + tr * 2]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sh_B[wn + g][kc + 8 + tr * 2]);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sh_B[wn + 8 + g][kc + tr * 2]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sh_B[wn + 8 + g][kc + 8 + tr * 2]);
            if constexpr (USE_BF16_MMA) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
            } else {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
            }
        }
        __syncthreads();
    }

    const int r0 = wm + g;
    const int r1 = r0 + 8;
    const int c0 = wn + tr * 2;
    const int c1 = wn + 8 + tr * 2;
    if (warp_k == 0) {
        sh_C[r0][c0 + 0] = d0[0]; sh_C[r0][c0 + 1] = d0[1];
        sh_C[r1][c0 + 0] = d0[2]; sh_C[r1][c0 + 1] = d0[3];
        sh_C[r0][c1 + 0] = d1[0]; sh_C[r0][c1 + 1] = d1[1];
        sh_C[r1][c1 + 0] = d1[2]; sh_C[r1][c1 + 1] = d1[3];
    }
    __syncthreads();
    if (warp_k == 1) {
        const int gr0 = m0 + r0, gr1 = m0 + r1;
        const int gc0 = n0 + c0, gc1 = n0 + c1;
        if (gr0 < T && gc0 < N)     Y[static_cast<size_t>(gr0) * N + gc0]     = from_f32<OutT>(sh_C[r0][c0 + 0] + d0[0]);
        if (gr0 < T && gc0 + 1 < N) Y[static_cast<size_t>(gr0) * N + gc0 + 1] = from_f32<OutT>(sh_C[r0][c0 + 1] + d0[1]);
        if (gr1 < T && gc0 < N)     Y[static_cast<size_t>(gr1) * N + gc0]     = from_f32<OutT>(sh_C[r1][c0 + 0] + d0[2]);
        if (gr1 < T && gc0 + 1 < N) Y[static_cast<size_t>(gr1) * N + gc0 + 1] = from_f32<OutT>(sh_C[r1][c0 + 1] + d0[3]);
        if (gr0 < T && gc1 < N)     Y[static_cast<size_t>(gr0) * N + gc1]     = from_f32<OutT>(sh_C[r0][c1 + 0] + d1[0]);
        if (gr0 < T && gc1 + 1 < N) Y[static_cast<size_t>(gr0) * N + gc1 + 1] = from_f32<OutT>(sh_C[r0][c1 + 1] + d1[1]);
        if (gr1 < T && gc1 < N)     Y[static_cast<size_t>(gr1) * N + gc1]     = from_f32<OutT>(sh_C[r1][c1 + 0] + d1[2]);
        if (gr1 < T && gc1 + 1 < N) Y[static_cast<size_t>(gr1) * N + gc1 + 1] = from_f32<OutT>(sh_C[r1][c1 + 1] + d1[3]);
    }
}

template <int P_OUT, bool USE_BF16_MMA, typename ActT, typename WeightT, typename OutT>
inline void launch_small_proj_tc_m16_n8_splitk(
    const ActT* X,
    const WeightT* W0, OutT* Y0, int N0,
    const WeightT* W1, OutT* Y1, int N1,
    const WeightT* W2, OutT* Y2, int N2,
    int T, int H, cudaStream_t stream
) {
    const int nt_tot = ((N0 + 7) / 8)
                     + ((P_OUT >= 2) ? ((N1 + 7) / 8) : 0)
                     + ((P_OUT == 3) ? ((N2 + 7) / 8) : 0);
    const int mt     = (T + 15) / 16;
    const int base_ctas = nt_tot * mt;
    const int k_tiles128 = (H + 127) / 128;
    const int k_tiles256 = (H + 255) / 256;

    // GPC-aware Blackwell cluster Split-K schedule (12 GPCs / 170 SMs on RTX 5090):
    //   - base_ctas <= 12 (N<=96 @ T<=16, incl. fused beta+decay 12 tiles!): SK=8, BK=128 -> <=12 clusters (3 tiles/CTA!)
    //   - base_ctas <= 40 (N=128..320 @ T<=16): SK=4, BK=256 -> 64..160 CTAs (3 tiles/CTA, 0 GPC waste!)
    //   - base_ctas <= 96 (N=512 router or fused idx_qkw 81 tiles @ T<=16): SK=2, BK=256 -> 128..162 CTAs (6 tiles/CTA!)
    //   - base_ctas >  96: SK=1, BK=256 (already saturates SMs!)
    if (base_ctas <= 12 && k_tiles128 >= 8) {
        dim3 grid(nt_tot * 8, mt);
        small_proj_tc_m16_n8_sk_cluster_kernel<P_OUT, 8, 128, USE_BF16_MMA, ActT, WeightT, OutT><<<grid, 256, 0, stream>>>(
            X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
    } else if (base_ctas <= 40 && k_tiles256 >= 4) {
        dim3 grid(nt_tot * 4, mt);
        small_proj_tc_m16_n8_sk_cluster_kernel<P_OUT, 4, 256, USE_BF16_MMA, ActT, WeightT, OutT><<<grid, 256, 0, stream>>>(
            X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
    } else if (base_ctas <= 96 && k_tiles256 >= 2) {
        dim3 grid(nt_tot * 2, mt);
        small_proj_tc_m16_n8_sk_cluster_kernel<P_OUT, 2, 256, USE_BF16_MMA, ActT, WeightT, OutT><<<grid, 256, 0, stream>>>(
            X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
    } else if constexpr (P_OUT == 1) {
        dim3 grid(nt_tot, mt);
        small_proj_tc_m16_n8_k256_kernel<USE_BF16_MMA, ActT, WeightT, OutT><<<grid, 256, 0, stream>>>(
            X, W0, Y0, T, N0, H);
    } else {
        dim3 grid(nt_tot, mt);
        small_proj_tc_m16_n8_sk1_kernel<P_OUT, USE_BF16_MMA, ActT, WeightT, OutT><<<grid, 256, 0, stream>>>(
            X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
    }
}

template <typename ActT = __half, typename WeightT = __half, typename OutT = float>
inline void small_fp16_proj_gemm(
    const ActT* X, const WeightT* W, OutT* Y,
    int T, int N, int H, cudaStream_t stream = nullptr
) {
    if (T <= 0 || N <= 0) return;
    constexpr bool kUseBf16 = std::is_same_v<ActT, __nv_bfloat16> || std::is_same_v<WeightT, __nv_bfloat16>;
    if (T == 1) {
        if (N <= 96) {
            small_proj_gemv_coop_kernel<1, 1, ActT, WeightT, OutT><<<N, 256, 0, stream>>>(X, W, Y, T, N, H);
        } else {
            small_proj_gemv_coop_kernel<2, 1, ActT, WeightT, OutT><<<(N + 1) / 2, 256, 0, stream>>>(X, W, Y, T, N, H);
        }
    } else if (T <= 4) {
        if (N <= 96) {
            small_proj_gemv_coop_kernel<1, 4, ActT, WeightT, OutT><<<N, 256, 0, stream>>>(X, W, Y, T, N, H);
        } else {
            small_proj_gemv_coop_kernel<2, 4, ActT, WeightT, OutT><<<(N + 1) / 2, 256, 0, stream>>>(X, W, Y, T, N, H);
        }
    } else if (T <= 16 || N <= 96) {
        launch_small_proj_tc_m16_n8_splitk<1, kUseBf16, ActT, WeightT, OutT>(
            X, W, Y, N, nullptr, nullptr, 0, nullptr, nullptr, 0, T, H, stream);
    } else {
        dim3 grid((N + 31) / 32, (T + 31) / 32);
        small_proj_tc_m32_n32_k128_kernel<kUseBf16, ActT, WeightT, OutT><<<grid, 256, 0, stream>>>(X, W, Y, T, N, H);
    }
}

// Horizontally Fused 2-Output Small FP16 Projection sharing `X` (e.g., GDP `beta_proj` + `decay_proj` in 1 launch!)
template <typename ActT = __half, typename WeightT = __half, typename OutT = __half>
inline void small_fp16_proj_dual(
    const ActT* X,
    const WeightT* W0, OutT* Y0, int N0,
    const WeightT* W1, OutT* Y1, int N1,
    int T, int H, cudaStream_t stream = nullptr
) {
    if (T <= 0 || (N0 <= 0 && N1 <= 0)) return;
    if (N1 <= 0) { small_fp16_proj_gemm<ActT, WeightT, OutT>(X, W0, Y0, T, N0, H, stream); return; }
    if (N0 <= 0) { small_fp16_proj_gemm<ActT, WeightT, OutT>(X, W1, Y1, T, N1, H, stream); return; }
    constexpr bool kUseBf16 = std::is_same_v<ActT, __nv_bfloat16> || std::is_same_v<WeightT, __nv_bfloat16>;
    const int N_tot = N0 + N1;
    if (T == 1) {
        if (N_tot <= 170) {
            small_proj_gemv_coop_multi_kernel<2, 1, 1, ActT, WeightT, OutT><<<N_tot, 256, 0, stream>>>(
                X, W0, Y0, N0, W1, Y1, N1, nullptr, nullptr, 0, T, H);
        } else {
            small_proj_gemv_coop_multi_kernel<2, 2, 1, ActT, WeightT, OutT><<<(N_tot + 1) / 2, 256, 0, stream>>>(
                X, W0, Y0, N0, W1, Y1, N1, nullptr, nullptr, 0, T, H);
        }
    } else if (T <= 4) {
        if (N_tot <= 170) {
            small_proj_gemv_coop_multi_kernel<2, 1, 4, ActT, WeightT, OutT><<<N_tot, 256, 0, stream>>>(
                X, W0, Y0, N0, W1, Y1, N1, nullptr, nullptr, 0, T, H);
        } else {
            small_proj_gemv_coop_multi_kernel<2, 2, 4, ActT, WeightT, OutT><<<(N_tot + 1) / 2, 256, 0, stream>>>(
                X, W0, Y0, N0, W1, Y1, N1, nullptr, nullptr, 0, T, H);
        }
    } else if (T <= 16 || (N0 <= 96 && N1 <= 96)) {
        launch_small_proj_tc_m16_n8_splitk<2, kUseBf16, ActT, WeightT, OutT>(
            X, W0, Y0, N0, W1, Y1, N1, nullptr, nullptr, 0, T, H, stream);
    } else {
        dim3 grid((N0 + 31) / 32 + (N1 + 31) / 32, (T + 31) / 32);
        small_proj_tc_m32_n32_multi_kernel<2, kUseBf16, ActT, WeightT, OutT><<<grid, 256, 0, stream>>>(
            X, W0, Y0, N0, W1, Y1, N1, nullptr, nullptr, 0, T, H);
    }
}

// Horizontally Fused 3-Output Small FP16 Projection sharing `X` (e.g., DSA `idx_wq_b + idx_wk + idx_weights` in 1 launch!)
template <typename ActT = __half, typename WeightT = __half, typename OutT = __half>
inline void small_fp16_proj_triple(
    const ActT* X,
    const WeightT* W0, OutT* Y0, int N0,
    const WeightT* W1, OutT* Y1, int N1,
    const WeightT* W2, OutT* Y2, int N2,
    int T, int H, cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    if (N2 <= 0) { small_fp16_proj_dual<ActT, WeightT, OutT>(X, W0, Y0, N0, W1, Y1, N1, T, H, stream); return; }
    constexpr bool kUseBf16 = std::is_same_v<ActT, __nv_bfloat16> || std::is_same_v<WeightT, __nv_bfloat16>;
    const int N_tot = N0 + N1 + N2;
    if (T == 1) {
        if (N_tot <= 170) {
            small_proj_gemv_coop_multi_kernel<3, 1, 1, ActT, WeightT, OutT><<<N_tot, 256, 0, stream>>>(
                X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
        } else {
            small_proj_gemv_coop_multi_kernel<3, 2, 1, ActT, WeightT, OutT><<<(N_tot + 1) / 2, 256, 0, stream>>>(
                X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
        }
    } else if (T <= 4) {
        if (N_tot <= 170) {
            small_proj_gemv_coop_multi_kernel<3, 1, 4, ActT, WeightT, OutT><<<N_tot, 256, 0, stream>>>(
                X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
        } else {
            small_proj_gemv_coop_multi_kernel<3, 2, 4, ActT, WeightT, OutT><<<(N_tot + 1) / 2, 256, 0, stream>>>(
                X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
        }
    } else if (T <= 16) {
        launch_small_proj_tc_m16_n8_splitk<3, kUseBf16, ActT, WeightT, OutT>(
            X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H, stream);
    } else {
        dim3 grid((N0 + 31) / 32 + (N1 + 31) / 32 + (N2 + 31) / 32, (T + 31) / 32);
        small_proj_tc_m32_n32_multi_kernel<3, kUseBf16, ActT, WeightT, OutT><<<grid, 256, 0, stream>>>(
            X, W0, Y0, N0, W1, Y1, N1, W2, Y2, N2, T, H);
    }
}

// Warp-level Top-K helper for E <= 512, K <= 16 (cached per-lane max: only 1 winning lane rescans per step!)
template <RouterMode MODE>
__device__ __forceinline__ void router_warp_select_topk_e512(
    const float* __restrict__ lrow,          // [E] FP32
    const float* __restrict__ router_biases, // optional [E] FP32 (DS3 score bias)
    int E, int K, float routed_scale,
    int lane,
    int32_t& out_my_e,                       // valid for lane < K
    float& out_my_w                          // valid for lane < K
) {
    float sel[16];
    float mx = -1e30f;

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int e = lane + r * 32;
        float lv = (e < E) ? lrow[e] : -1e30f;
        if (!isfinite(lv)) lv = -1e30f;
        if constexpr (MODE == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
            if (e < E) {
                const float sc = sigmoid_f32(lv);
                const float b  = (router_biases != nullptr) ? router_biases[e] : 0.0f;
                sel[r] = sc + b;
            } else {
                sel[r] = -1e30f;
            }
        } else {
            sel[r] = lv;
            mx = fmaxf(mx, lv);
        }
    }

    if constexpr (MODE == RouterMode::SOFTMAX_TOPK) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int e = lane + r * 32;
            const float p = (e < E) ? expf(sel[r] - mx) : 0.0f;
            sel[r] = p;
            sum += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv_s = 1.0f / fmaxf(sum, 1e-20f);
        #pragma unroll
        for (int r = 0; r < 16; ++r) sel[r] *= inv_s;
    }

    // Divergence-free compile-time-indexed Top-K selection across 16 register elements/lane
    int32_t my_e = 0;
    float   my_w = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int   be = 1000000;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int e = lane + r * 32;
            if (e < E) {
                if (sel[r] > bv || (sel[r] == bv && e < be)) {
                    bv = sel[r];
                    be = e;
                }
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int   oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
            }
        }
        if (be >= E) be = 0;
        if (lane == k) {
            my_e = be;
            my_w = bv;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (lane + r * 32 == be) sel[r] = -1e31f;
        }
    }

    // For DS3: weights use UNBIASED sigmoid(logits[my_e]), normalized + scaled by routed_scale!
    float w_unnorm = 0.0f;
    if (lane < K) {
        if constexpr (MODE == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
            w_unnorm = sigmoid_f32(lrow[my_e]);
        } else {
            w_unnorm = my_w;
        }
    }
    float w_sum = w_unnorm;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) w_sum += __shfl_xor_sync(0xffffffffu, w_sum, o);

    out_my_e = my_e;
    out_my_w = (lane < K) ? ((w_unnorm / (w_sum + 1e-20f)) * routed_scale) : 0.0f;
}

// Stage B (Decode T == 1): 512-thread (1-expert-per-thread) Parallel Top-K + 10-Shuffle Register Rank-Sort CSR!
// 1 coalesced load + 1 sigmoid per thread across all 512 experts -> 0 sel[16] array, 16x less load latency!
template <RouterMode MODE>
__global__ __launch_bounds__(512)
void nemochonk_router_topk_csr_t1_kernel(
    const float* __restrict__ logits,        // [1, E] FP32
    const float* __restrict__ router_biases, // optional [E] FP32
    int32_t* __restrict__ raw_exp,           // [K]
    float* __restrict__ raw_w,               // [K]
    int32_t* __restrict__ d_U_active,        // [1]
    int32_t* __restrict__ active_exp,        // [K]
    int32_t* __restrict__ tok_offsets,       // [K + 1]
    int32_t* __restrict__ tok_ids,           // [K]
    float* __restrict__ tok_weights,         // [K]
    int32_t* __restrict__ tok_slot_map,      // [K]
    int E, int K, float routed_scale
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..511 (1 thread per expert!)
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    __shared__ float   sh_wv[16];
    __shared__ int32_t sh_we[16];
    __shared__ int32_t sh_win_e;
    __shared__ float   sh_top_w[16];
    __shared__ int32_t sh_top_e[16];

    float lv = (tid < E) ? logits[tid] : -1e30f;
    if (!isfinite(lv)) lv = -1e30f;
    float my_sel = -1e30f;
    float my_score = 0.0f;

    if constexpr (MODE == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
        if (tid < E) {
            my_score = sigmoid_f32(lv);
            const float b = (router_biases != nullptr) ? router_biases[tid] : 0.0f;
            my_sel = my_score + b;
        }
    } else {
        float mx = lv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sh_wv[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 16) ? sh_wv[lane] : -1e30f;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (lane == 0) sh_wv[0] = m;
        }
        __syncthreads();
        const float gmax = sh_wv[0];
        const float p = (tid < E) ? expf(lv - gmax) : 0.0f;
        float sm = p;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) sh_wv[warp] = sm;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 16) ? sh_wv[lane] : 0.0f;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) sh_wv[0] = 1.0f / fmaxf(s, 1e-20f);
        }
        __syncthreads();
        my_score = p * sh_wv[0];
        my_sel   = (tid < E) ? my_score : -1e30f;
    }

    // Initial warp max across all 16 warps in parallel!
    float bv = my_sel;
    int   be = (tid < E) ? tid : 1000000;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int   oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
    }
    if (lane == 0) { sh_wv[warp] = bv; sh_we[warp] = be; }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        if (warp == 0) {
            float gv = (lane < 16) ? sh_wv[lane] : -1e30f;
            int   ge = (lane < 16) ? sh_we[lane] : 1000000;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
                const int   oe = __shfl_xor_sync(0xffffffffu, ge, o);
                if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
            }
            if (lane == 0) {
                if (ge >= E) ge = 0;
                sh_win_e    = ge;
                sh_top_e[k] = ge;
            }
        }
        __syncthreads();
        const int win_e = sh_win_e;
        if (tid == win_e) {
            sh_top_w[k] = my_score;
            my_sel = -1e31f;
        }
        // Only the 1 winning warp refreshes its warp max!
        if ((win_e >> 5) == warp && k + 1 < K) {
            float nbv = my_sel;
            int   nbe = (tid < E) ? tid : 1000000;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, nbv, o);
                const int   oe = __shfl_xor_sync(0xffffffffu, nbe, o);
                if (ov > nbv || (ov == nbv && oe < nbe)) { nbv = ov; nbe = oe; }
            }
            if (lane == 0) { sh_wv[warp] = nbv; sh_we[warp] = nbe; }
        }
        __syncthreads();
    }

    // Warp 0 normalizes weights + register rank-sorts all K distinct experts into CSR!
    if (warp == 0) {
        const int32_t my_e = (lane < K) ? sh_top_e[lane] : 0;
        const float   w_u  = (lane < K) ? sh_top_w[lane] : 0.0f;
        float w_sum = w_u;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) w_sum += __shfl_xor_sync(0xffffffffu, w_sum, o);
        const float my_w = (lane < K) ? ((w_u / (w_sum + 1e-20f)) * routed_scale) : 0.0f;

        int32_t rank = 0;
        for (int j = 0; j < K; ++j) {
            const int32_t ej = __shfl_sync(0xffffffffu, my_e, j);
            if (ej < my_e || (ej == my_e && j < lane)) ++rank;
        }
        if (lane < K) {
            if (raw_exp != nullptr) raw_exp[lane] = my_e;
            if (raw_w   != nullptr) raw_w[lane]   = my_w;
            active_exp[rank]   = my_e;
            tok_offsets[rank]  = rank;
            tok_ids[rank]      = 0;
            tok_weights[rank]  = my_w;
            tok_slot_map[lane] = rank;
        }
        if (lane == 0) {
            *d_U_active    = K;
            tok_offsets[K] = K;
        }
    }
}

// Stage B (Decode T = 2..16): Single 512-thread CTA (16 warps) performs Top-K + Fast SMEM-Histogram CSR!
template <RouterMode MODE>
__global__ __launch_bounds__(512)
void nemochonk_router_topk_csr_decode_kernel(
    const float* __restrict__ logits,        // [T, E] FP32
    const float* __restrict__ router_biases, // optional [E] FP32
    int32_t* __restrict__ raw_exp,           // [T * K]
    float* __restrict__ raw_w,               // [T * K]
    int32_t* __restrict__ d_U_active,        // [1]
    int32_t* __restrict__ active_exp,        // [max_U]
    int32_t* __restrict__ tok_offsets,       // [max_U + 1]
    int32_t* __restrict__ tok_ids,           // [T * K]
    float* __restrict__ tok_weights,         // [T * K]
    int32_t* __restrict__ tok_slot_map,      // [T * K]
    int T, int E, int K, float routed_scale
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    __shared__ int32_t sh_raw_e[256]; // 16 * 16 max
    __shared__ float   sh_raw_w[256];
    __shared__ int32_t sh_cnt[512];
    __shared__ int32_t sh_cur[512];
    __shared__ int32_t sh_warp_u[16];
    __shared__ int32_t sh_warp_s[16];

    sh_cnt[tid] = 0;
    if (warp < T) {
        int32_t my_e = 0;
        float   my_w = 0.0f;
        router_warp_select_topk_e512<MODE>(
            logits + static_cast<size_t>(warp) * E, router_biases, E, K, routed_scale, lane, my_e, my_w);
        if (lane < K) {
            const int idx = warp * K + lane;
            sh_raw_e[idx] = my_e;
            sh_raw_w[idx] = my_w;
            if (raw_exp != nullptr) raw_exp[idx] = my_e;
            if (raw_w   != nullptr) raw_w[idx]   = my_w;
        }
    }
    __syncthreads();

    // O(1) per-slot SMEM histogram instead of O(T*K) linear scan per expert!
    const int total = T * K;
    if (tid < total) {
        atomicAdd(&sh_cnt[sh_raw_e[tid]], 1);
    }
    __syncthreads();

    const int32_t cnt = (tid < E) ? sh_cnt[tid] : 0;
    const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t warp_u_cnt   = __popc(active_mask);
    const int32_t lane_u_off   = __popc(active_mask & ((1u << lane) - 1u));

    int32_t scan_c = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, scan_c, o);
        if (lane >= o) scan_c += up;
    }
    const int32_t lane_s_off = scan_c - cnt;

    if (lane == 31) {
        sh_warp_u[warp] = warp_u_cnt;
        sh_warp_s[warp] = scan_c;
    }
    __syncthreads();

    if (warp == 0) {
        const int32_t wu = (lane < 16) ? sh_warp_u[lane] : 0;
        const int32_t ws = (lane < 16) ? sh_warp_s[lane] : 0;
        int32_t wu_s = wu, ws_s = ws;
        #pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int32_t up_u = __shfl_up_sync(0xffffffffu, wu_s, o);
            const int32_t up_s = __shfl_up_sync(0xffffffffu, ws_s, o);
            if (lane >= o) { wu_s += up_u; ws_s += up_s; }
        }
        if (lane < 16) {
            sh_warp_u[lane] = wu_s - wu;
            sh_warp_s[lane] = ws_s - ws;
        }
        if (lane == 15) {
            *d_U_active = wu_s;
            tok_offsets[wu_s] = ws_s;
        }
    }
    __syncthreads();

    if (cnt > 0) {
        const int32_t u_idx = sh_warp_u[warp] + lane_u_off;
        const int32_t s_off = sh_warp_s[warp] + lane_s_off;
        active_exp[u_idx]  = tid;
        tok_offsets[u_idx] = s_off;
        sh_cur[tid]        = s_off;
    }
    __syncthreads();

    // Deterministic parallel rank scatter (O(1) fast path when sh_cnt[ej] == 1!)
    if (tid < total) {
        const int ej = sh_raw_e[tid];
        int rank = 0;
        if (sh_cnt[ej] > 1) {
            for (int j = 0; j < tid; ++j) rank += (sh_raw_e[j] == ej);
        }
        const int dst = sh_cur[ej] + rank;
        tok_ids[dst]      = tid / K;
        tok_weights[dst]  = sh_raw_w[tid];
        tok_slot_map[tid] = dst;
    }
}

// Stage B (Prefill T > 16): Zero-sync 3-kernel Top-K + CSR Compaction
template <RouterMode MODE>
__global__ __launch_bounds__(256)
void nemochonk_router_topk_prefill_kernel(
    const float* __restrict__ logits,        // [T, E] FP32
    const float* __restrict__ router_biases, // optional [E] FP32
    int32_t* __restrict__ raw_exp,           // [T * K]
    float* __restrict__ raw_w,               // [T * K]
    int32_t* __restrict__ expert_counts,     // [E] zero-initialized
    int T, int E, int K, float routed_scale
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (t >= T) return;

    int32_t my_e = 0;
    float   my_w = 0.0f;
    router_warp_select_topk_e512<MODE>(
        logits + static_cast<size_t>(t) * E, router_biases, E, K, routed_scale, lane, my_e, my_w);

    if (lane < K) {
        const int idx = t * K + lane;
        raw_exp[idx] = my_e;
        raw_w[idx]   = my_w;
        atomicAdd(&expert_counts[my_e], 1);
    }
}

__global__ __launch_bounds__(512)
void nemochonk_router_csr_scan_kernel(
    const int32_t* __restrict__ expert_counts, // [E]
    int32_t* __restrict__ d_U_active,          // [1]
    int32_t* __restrict__ active_exp,          // [E]
    int32_t* __restrict__ tok_offsets,         // [E + 1]
    int32_t* __restrict__ expert_cursor,       // [E]
    int E
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;

    __shared__ int32_t sh_warp_u[16];
    __shared__ int32_t sh_warp_s[16];

    const int32_t cnt = (tid < E) ? expert_counts[tid] : 0;
    const uint32_t active_mask = __ballot_sync(0xffffffffu, cnt > 0);
    const int32_t warp_u_cnt   = __popc(active_mask);
    const int32_t lane_u_off   = __popc(active_mask & ((1u << lane) - 1u));

    int32_t scan_c = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, scan_c, o);
        if (lane >= o) scan_c += up;
    }
    const int32_t lane_s_off = scan_c - cnt;

    if (lane == 31) {
        sh_warp_u[warp] = warp_u_cnt;
        sh_warp_s[warp] = scan_c;
    }
    __syncthreads();

    if (warp == 0) {
        const int32_t wu = (lane < 16) ? sh_warp_u[lane] : 0;
        const int32_t ws = (lane < 16) ? sh_warp_s[lane] : 0;
        int32_t wu_s = wu, ws_s = ws;
        #pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int32_t up_u = __shfl_up_sync(0xffffffffu, wu_s, o);
            const int32_t up_s = __shfl_up_sync(0xffffffffu, ws_s, o);
            if (lane >= o) { wu_s += up_u; ws_s += up_s; }
        }
        if (lane < 16) {
            sh_warp_u[lane] = wu_s - wu;
            sh_warp_s[lane] = ws_s - ws;
        }
        if (lane == 15) {
            *d_U_active = wu_s;
            tok_offsets[wu_s] = ws_s;
        }
    }
    __syncthreads();

    if (cnt > 0) {
        const int32_t u_idx = sh_warp_u[warp] + lane_u_off;
        const int32_t s_off = sh_warp_s[warp] + lane_s_off;
        active_exp[u_idx]   = tid;
        tok_offsets[u_idx]  = s_off;
        expert_cursor[tid]  = s_off;
    }
}

__global__ __launch_bounds__(256)
void nemochonk_router_csr_scatter_kernel(
    const int32_t* __restrict__ raw_exp,    // [T * K]
    const float* __restrict__ raw_w,        // [T * K]
    int32_t* __restrict__ expert_cursor,    // [E]
    int32_t* __restrict__ tok_ids,          // [T * K]
    float* __restrict__ tok_weights,        // [T * K]
    int32_t* __restrict__ tok_slot_map,     // [T * K]
    int total, int K
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int e   = raw_exp[idx];
    const int dst = atomicAdd(&expert_cursor[e], 1);
    tok_ids[dst]      = idx / K;
    tok_weights[dst]  = raw_w[idx];
    tok_slot_map[idx] = dst;
}

struct RouterWorkspace {
    float*   logits;        // [T, E] FP32
    int32_t* expert_counts; // [E] (only used for T > 16)
    int32_t* expert_cursor; // [E] (only used for T > 16)
};

inline size_t nemochonk_router_workspace_bytes(int T, int E = 512) {
    const size_t bytes = (static_cast<size_t>(T) * E * sizeof(float)) +
                         (static_cast<size_t>(2) * E * sizeof(int32_t));
    return (bytes + 255) & ~size_t(255);
}

template <typename ActT = __half, typename WeightT = __half>
inline void nemochonk_router_topk_csr(
    const ActT* X,                   // [T, H]
    const WeightT* W_gate,           // [E, H]
    const float* router_biases,      // [E] FP32 (nullptr for Softmax or unbiased DS3)
    void* workspace,                 // >= nemochonk_router_workspace_bytes(T, E)
    int32_t* raw_exp,                // [T * K]
    float* raw_w,                    // [T * K]
    int32_t* d_U_active,             // [1]
    int32_t* active_exp,             // [min(E, T*K)]
    int32_t* tok_offsets,            // [min(E, T*K) + 1]
    int32_t* tok_ids,                // [T * K]
    float* tok_weights,              // [T * K]
    int32_t* tok_slot_map,           // [T * K]
    int T, int H, int E, int K,
    RouterMode mode = RouterMode::DS3_SIGMOID_SCORE_BIAS,
    float routed_scale = 3.16f,
    cudaStream_t stream = nullptr
) {
    float* logits = reinterpret_cast<float*>(workspace);
    int32_t* counts = reinterpret_cast<int32_t*>(logits + static_cast<size_t>(T) * E);
    int32_t* cursor = counts + E;

    small_fp16_proj_gemm<ActT, WeightT, float>(X, W_gate, logits, T, E, H, stream);

    if (T == 1) {
        if (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
            nemochonk_router_topk_csr_t1_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS><<<1, 512, 0, stream>>>(
                logits, router_biases, raw_exp, raw_w, d_U_active, active_exp,
                tok_offsets, tok_ids, tok_weights, tok_slot_map, E, K, routed_scale);
        } else {
            nemochonk_router_topk_csr_t1_kernel<RouterMode::SOFTMAX_TOPK><<<1, 512, 0, stream>>>(
                logits, nullptr, raw_exp, raw_w, d_U_active, active_exp,
                tok_offsets, tok_ids, tok_weights, tok_slot_map, E, K, routed_scale);
        }
    } else if (T <= 16) {
        if (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
            nemochonk_router_topk_csr_decode_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS><<<1, 512, 0, stream>>>(
                logits, router_biases, raw_exp, raw_w, d_U_active, active_exp,
                tok_offsets, tok_ids, tok_weights, tok_slot_map, T, E, K, routed_scale);
        } else {
            nemochonk_router_topk_csr_decode_kernel<RouterMode::SOFTMAX_TOPK><<<1, 512, 0, stream>>>(
                logits, nullptr, raw_exp, raw_w, d_U_active, active_exp,
                tok_offsets, tok_ids, tok_weights, tok_slot_map, T, E, K, routed_scale);
        }
    } else {
        cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t), stream);
        const int g_topk = (T + 7) / 8;
        if (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
            nemochonk_router_topk_prefill_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS><<<g_topk, 256, 0, stream>>>(
                logits, router_biases, raw_exp, raw_w, counts, T, E, K, routed_scale);
        } else {
            nemochonk_router_topk_prefill_kernel<RouterMode::SOFTMAX_TOPK><<<g_topk, 256, 0, stream>>>(
                logits, nullptr, raw_exp, raw_w, counts, T, E, K, routed_scale);
        }
        nemochonk_router_csr_scan_kernel<<<1, 512, 0, stream>>>(
            counts, d_U_active, active_exp, tok_offsets, cursor, E);
        const int total = T * K;
        nemochonk_router_csr_scatter_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            raw_exp, raw_w, cursor, tok_ids, tok_weights, tok_slot_map, total, K);
    }
}

// ============================================================================
// 5. NoPE Sparse MQA (`16Q/1KV, HD=256`) + DSA Lightning Indexer (`4H, HD=128, topk=2048, eps=1e-6`)
// ============================================================================
static constexpr int kKvPageSize = 512;

// 5a) LayerNorm (with weight + bias, `eps=1e-6`) for DSA `indexer_q_input_norm` (D=3072) & `indexer_k_norm` (D=128)
template <typename InT, typename OutT>
__global__ __launch_bounds__(256)
void dsa_layernorm_kernel(
    const InT* __restrict__ x_in,     // [T, D]
    const float* __restrict__ weight, // [D] FP32
    const float* __restrict__ bias,   // [D] FP32 (optional)
    OutT* __restrict__ y_out,         // [T, D]
    int T, int D, float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const InT* row_in = x_in + static_cast<size_t>(t) * D;
    OutT* row_out     = y_out + static_cast<size_t>(t) * D;
    __shared__ float sh_sum[8];
    __shared__ float sh_sq[8];

    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) sum += to_f32(row_in[d]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) sh_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh_sum[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh_sum[0] = s / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = sh_sum[0];

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float df = to_f32(row_in[d]) - mean;
        sq = fmaf(df, df, sq);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, o);
    if (lane == 0) sh_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sh_sq[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh_sq[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = sh_sq[0];

    for (int d = tid; d < D; d += 256) {
        const float b = (bias != nullptr) ? bias[d] : 0.0f;
        const float y = fmaf((to_f32(row_in[d]) - mean) * inv_std, weight[d], b);
        row_out[d] = from_f32<OutT>(y);
    }
}

template <typename InT = __half, typename OutT = __half>
inline void dsa_layernorm(
    const InT* x_in, const float* weight, const float* bias, OutT* y_out,
    int T, int D, float eps = 1e-6f, cudaStream_t stream = nullptr
) {
    dsa_layernorm_kernel<InT, OutT><<<T, 256, 0, stream>>>(x_in, weight, bias, y_out, T, D, eps);
}

// Fused `indexer_k_norm` (D=128 LayerNorm) + 512-token paged `K_idx_pages` scatter!
template <typename InT>
__global__ __launch_bounds__(128)
void dsa_knorm_scatter_kernel(
    const InT* __restrict__ k_raw,         // [T, 128]
    const float* __restrict__ weight,      // [128] FP32
    const float* __restrict__ bias,        // [128] FP32
    __half* __restrict__ K_idx_pages,      // [num_pages, 512, 128] FP16
    const int32_t* __restrict__ page_table,// [max_pages]
    const int32_t* __restrict__ pos_ids,   // [T]
    int T, float eps
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..127 (1 thread/dim)
    if (t >= T) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh_red[4];

    const float v = to_f32(k_raw[static_cast<size_t>(t) * 128 + tid]);
    float s = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) sh_red[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 4) ? sh_red[lane] : 0.0f;
        m += __shfl_down_sync(0xffffffffu, m, 2);
        m += __shfl_down_sync(0xffffffffu, m, 1);
        if (lane == 0) sh_red[0] = m * (1.0f / 128.0f);
    }
    __syncthreads();
    const float mean = sh_red[0];

    const float df = v - mean;
    float sq = df * df;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, o);
    if (lane == 0) sh_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 4) ? sh_red[lane] : 0.0f;
        m += __shfl_down_sync(0xffffffffu, m, 2);
        m += __shfl_down_sync(0xffffffffu, m, 1);
        if (lane == 0) sh_red[0] = rsqrtf(m * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    const float b = (bias != nullptr) ? bias[tid] : 0.0f;
    const float y = fmaf(df * sh_red[0], weight[tid], b);

    const int pos = pos_ids[t];
    const int page_id = page_table[pos >> 9];
    const int slot    = pos & 511;
    K_idx_pages[(static_cast<size_t>(page_id) * 512 + slot) * 128 + tid] = __float2half_rn(y);
}

template <typename InT = __half>
inline void dsa_knorm_scatter(
    const InT* k_raw, const float* weight, const float* bias,
    __half* K_idx_pages, const int32_t* page_table, const int32_t* pos_ids,
    int T, float eps = 1e-6f, cudaStream_t stream = nullptr
) {
    dsa_knorm_scatter_kernel<InT><<<T, 128, 0, stream>>>(
        k_raw, weight, bias, K_idx_pages, page_table, pos_ids, T, eps);
}

// Fused `indexer_k_norm` (D=128 LayerNorm) + upward power-of-two UE8M0 FP8 E4M3 quant + 512-token paged scatter!
// Storage: 128 B/tok FP8 E4M3 + 1 B/tok UE8M0 exponent = 129 B/tok/layer (-1.0 GiB @ 1M vs FP16!).
// Warp-per-token (4 warps/CTA): 0 B SMEM, 0 CTA barriers, 0 B spills, 100% coalesced 128 B cache-line writes!
template <typename InT>
__global__ __launch_bounds__(128)
void dsa_k_ln_quant_scatter_fp8_kernel(
    const InT* __restrict__ k_raw,            // [T, 128]
    const float* __restrict__ weight,         // [128] FP32
    const float* __restrict__ bias,           // [128] FP32 (optional)
    uint8_t* __restrict__ K_idx_pages_fp8,    // [num_pages, 512, 128] FP8 E4M3
    uint8_t* __restrict__ K_idx_scales_ue8m0, // [num_pages, 512] UE8M0 exponent byte
    const int32_t* __restrict__ page_table,   // [max_pages]
    const int32_t* __restrict__ pos_ids,      // [T]
    int T, float eps
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * 4 + warp;
    if (t >= T) return;

    const int d0 = lane * 4;
    const InT* row = k_raw + static_cast<size_t>(t) * 128 + d0;
    const float v0 = to_f32(row[0]);
    const float v1 = to_f32(row[1]);
    const float v2 = to_f32(row[2]);
    const float v3 = to_f32(row[3]);

    float s = (v0 + v1) + (v2 + v3);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s * (1.0f / 128.0f);

    const float df0 = v0 - mean;
    const float df1 = v1 - mean;
    const float df2 = v2 - mean;
    const float df3 = v3 - mean;
    float sq = fmaf(df0, df0, fmaf(df1, df1, fmaf(df2, df2, df3 * df3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv_std = rsqrtf(sq * (1.0f / 128.0f) + eps);

    const float4 w4 = *reinterpret_cast<const float4*>(weight + d0);
    const float4 b4 = (bias != nullptr) ? *reinterpret_cast<const float4*>(bias + d0)
                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float y0 = fmaf(df0 * inv_std, w4.x, b4.x);
    const float y1 = fmaf(df1 * inv_std, w4.y, b4.y);
    const float y2 = fmaf(df2 * inv_std, w4.z, b4.z);
    const float y3 = fmaf(df3 * inv_std, w4.w, b4.w);

    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

    const uint8_t exp_u8 = ue8m0_ceil_exp_from_amax_e4m3(amax);
    const float inv_sc   = ue8m0_inv_to_f32(exp_u8);
    const uint32_t q4    = f32x4_to_e4m3x4_u32(y0 * inv_sc, y1 * inv_sc, y2 * inv_sc, y3 * inv_sc);

    const int pos = pos_ids[t];
    const int page_id = page_table[pos >> 9];
    const int slot    = pos & 511;
    const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
    *reinterpret_cast<uint32_t*>(K_idx_pages_fp8 + tok_idx * 128 + d0) = q4;
    if (lane == 0) {
        K_idx_scales_ue8m0[tok_idx] = exp_u8;
    }
}

template <typename InT = __half>
inline void dsa_k_ln_quant_scatter_fp8(
    const InT* k_raw, const float* weight, const float* bias,
    uint8_t* K_idx_pages_fp8, uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, float eps = 1e-6f, cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    dsa_k_ln_quant_scatter_fp8_kernel<InT><<<(T + 3) / 4, 128, 0, stream>>>(
        k_raw, weight, bias, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table, pos_ids, T, eps);
}

// Fast short-context bypass identity index emitter (`kv_len <= topk` -> emit `0..pos_q` + `-1` padding, zero scoring!)
__global__ __launch_bounds__(256)
void dsa_identity_topk_kernel(
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t* __restrict__ topk_indices,  // [T, topk]
    int T, int kv_len, int topk
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int causal_len = (kv_len >= 0) ? min(kv_len, pos_ids[t] + 1) : (pos_ids[t] + 1);
    int32_t* out_row = topk_indices + static_cast<size_t>(t) * topk;
    if ((topk & 3) == 0) {
        for (int i = tid * 4; i < topk; i += 256 * 4) {
            const int4 v = make_int4(
                (i + 0 < causal_len) ? (i + 0) : -1,
                (i + 1 < causal_len) ? (i + 1) : -1,
                (i + 2 < causal_len) ? (i + 2) : -1,
                (i + 3 < causal_len) ? (i + 3) : -1);
            *reinterpret_cast<int4*>(out_row + i) = v;
        }
    } else {
        for (int i = tid; i < topk; i += 256) {
            out_row[i] = (i < causal_len) ? i : -1;
        }
    }
}

// Blackwell FP8 Tensor-Core Tiled DSA Lightning Indexer Scorer (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`)
//   - Reads native 129 B/tok/layer FP8 E4M3 + UE8M0 paged K_idx (2x less HBM traffic than FP16!)
//   - Quantizes Q[BQ, 4, 128] on-the-fly to FP8 E4M3 with upward pow2 UE8M0 scale folded into `eff_w`
//   - Warp-shuffle 4-head ReLU reduction (ZERO score-reduction SMEM!)
//   - Causal CTA pruning: skips entire key tiles where `k_beg > q_max_pos` before loading Q or K!
//   - Short-context bypass: exits immediately when `topk > 0 && q_max_pos + 1 <= topk`!
//   - BQ=32, BK=64 (27.9 KB SMEM) for prefill (`T > 8`); BQ=4, BK=128 (20.8 KB SMEM) for decode (`T <= 8`).
template <int BQ, int BK, bool DEV_POS_ONLY, typename QIdxT, typename WIdxT>
__global__ __launch_bounds__(256)
void dsa_indexer_score_fp8_tc_kernel(
    const QIdxT* __restrict__ q_idx,              // [T, 4, 128]
    const WIdxT* __restrict__ w_idx,              // [T, 4]
    const uint8_t* __restrict__ K_idx_pages_fp8,  // [num_pages, 512, 128] FP8 E4M3
    const uint8_t* __restrict__ K_idx_scales_ue8m0, // [num_pages, 512] UE8M0
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [T]
    float* __restrict__ scores,                   // [T, score_stride] FP32
    int T, int kv_len, int score_stride, int topk_bypass,
    float weight_scale
) {
    static_assert((BQ == 32 && BK == 64) || (BQ == 4 && BK == 128), "Unsupported DSA FP8 TC tile config");
    constexpr int HI     = 4;
    constexpr int DI     = 128;
    constexpr int DI_PAD = 144; // 36 u32 words -> 16B aligned & 0 bank conflicts!
    constexpr int Q_ROWS = BQ * HI;

    const int q_beg = static_cast<int>(blockIdx.y) * BQ;
    if (q_beg >= T) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    __shared__ alignas(16) uint8_t sh_q_fp8[Q_ROWS][DI_PAD];
    __shared__ alignas(16) uint8_t sh_k_fp8[BK][DI_PAD];
    __shared__ float   sh_eff_w[Q_ROWS];
    __shared__ float   sh_k_scale[BK];
    __shared__ int32_t sh_pos_q[BQ];
    __shared__ int32_t sh_q_max_pos;

    // 1) Load pos_ids for this Q tile & check short-context bypass + causal CTA pruning FIRST!
    if (warp == 0) {
        int32_t p = -1;
        if (lane < BQ) {
            const int t = q_beg + lane;
            p = (t < T) ? pos_ids[t] : -1;
            sh_pos_q[lane] = p;
        }
        int32_t mx = p;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sh_q_max_pos = mx;
    }
    __syncthreads();

    const int q_max_pos = sh_q_max_pos;
    if (q_max_pos < 0) return;
    if (topk_bypass > 0 && (q_max_pos + 1) <= topk_bypass) return;

    const int k_limit = DEV_POS_ONLY ? (q_max_pos + 1) : min(kv_len, q_max_pos + 1);
    const int k_start = static_cast<int>(blockIdx.x) * BK;
    if (k_start >= k_limit) return;

    // 2) Load & FP8-quantize Q[BQ, 4, 128] ONCE per CTA into sh_q_fp8 + sh_eff_w!
    for (int row = warp; row < Q_ROWS; row += 8) {
        const int t_local = row >> 2;
        const int hi      = row & 3;
        const int t       = q_beg + t_local;
        if (t < T) {
            const QIdxT* qptr = q_idx + (static_cast<size_t>(t) * HI + hi) * DI + lane * 4;
            const float v0 = to_f32(qptr[0]);
            const float v1 = to_f32(qptr[1]);
            const float v2 = to_f32(qptr[2]);
            const float v3 = to_f32(qptr[3]);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const uint8_t exp_u8 = ue8m0_ceil_exp_from_amax_e4m3(amax);
            const float inv_sc   = ue8m0_inv_to_f32(exp_u8);
            const uint32_t q4    = f32x4_to_e4m3x4_u32(v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc);
            *reinterpret_cast<uint32_t*>(&sh_q_fp8[row][lane * 4]) = q4;
            if (lane == 0) {
                sh_eff_w[row] = to_f32(w_idx[static_cast<size_t>(t) * HI + hi]) * weight_scale * ue8m0_to_f32(exp_u8);
            }
        } else {
            *reinterpret_cast<uint32_t*>(&sh_q_fp8[row][lane * 4]) = 0u;
            if (lane == 0) sh_eff_w[row] = 0.0f;
        }
    }
    __syncthreads();

    // Warp mapping:
    //   BQ==32, BK==64:  8 warps along M (each owns 4 tokens = 16 rows), all 64 keys in 2 sub-tiles of 32 (4 N8s)
    //   BQ==4,  BK==128: 1 M16 group, 8 warps split 128 keys (each owns 16 keys = 2 N8s)
    const int warp_m  = (BQ == 4) ? 0 : warp;
    const int m0      = warp_m * 16;
    const float ew_lo = sh_eff_w[m0 + g];
    const float ew_hi = sh_eff_w[m0 + g + 8];
    const int ql_lo   = warp_m * 4 + (g >> 2);
    const int ql_hi   = warp_m * 4 + 2 + (g >> 2);
    const int t_lo    = q_beg + ql_lo;
    const int t_hi    = q_beg + ql_hi;
    const int pos_lo  = sh_pos_q[ql_lo];
    const int pos_hi  = sh_pos_q[ql_hi];
    const int step_k  = static_cast<int>(gridDim.x) * BK;

    for (int k_beg = k_start; k_beg < k_limit; k_beg += step_k) {
        // 3) Cooperatively load BK FP8 keys (uint4 = 16 B, 8 threads/key -> 32 keys/pass)
        constexpr int K_PASSES = BK / 32;
        #pragma unroll
        for (int pass = 0; pass < K_PASSES; ++pass) {
            const int kj  = pass * 32 + (tid >> 3);
            const int col = (tid & 7) * 16;
            const int s   = k_beg + kj;
            if (s < k_limit) {
                const int page_id = __ldg(page_table + (s >> 9));
                const int slot    = s & 511;
                const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
                *reinterpret_cast<uint4*>(&sh_k_fp8[kj][col]) =
                    *reinterpret_cast<const uint4*>(K_idx_pages_fp8 + tok_idx * DI + col);
                if ((tid & 7) == 0) {
                    sh_k_scale[kj] = ue8m0_to_f32(__ldg(K_idx_scales_ue8m0 + tok_idx));
                }
            } else {
                *reinterpret_cast<uint4*>(&sh_k_fp8[kj][col]) = make_uint4(0u, 0u, 0u, 0u);
                if ((tid & 7) == 0) sh_k_scale[kj] = 0.0f;
            }
        }
        __syncthreads();

        // 4) Blackwell FP8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` + warp 4-head reduce!
        if constexpr (BQ == 32) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int n_sub = sub * 32;
                float d[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    d[nt][0] = 0.0f; d[nt][1] = 0.0f; d[nt][2] = 0.0f; d[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < DI; ks += 32) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[m0 + g][ks + tr * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[m0 + g + 8][ks + tr * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[m0 + g][ks + 16 + tr * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[m0 + g + 8][ks + 16 + tr * 4]);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int kn = n_sub + nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_k_fp8[kn][ks + tr * 4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_k_fp8[kn][ks + 16 + tr * 4]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                }
                const bool full_lo = (t_lo < T) && (k_beg + n_sub + 31 <= pos_lo) && (k_beg + n_sub + 32 <= k_limit);
                const bool full_hi = (t_hi < T) && (k_beg + n_sub + 31 <= pos_hi) && (k_beg + n_sub + 32 <= k_limit);
                const bool aligned_stride = ((score_stride & 1) == 0);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float v0 = ew_lo * fmaxf(d[nt][0], 0.0f);
                    float v1 = ew_lo * fmaxf(d[nt][1], 0.0f);
                    float v2 = ew_hi * fmaxf(d[nt][2], 0.0f);
                    float v3 = ew_hi * fmaxf(d[nt][3], 0.0f);
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                    v2 += __shfl_xor_sync(0xffffffffu, v2, 4); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
                    v3 += __shfl_xor_sync(0xffffffffu, v3, 4); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
                    if ((g & 3) == 0) {
                        const int kj0 = n_sub + nt * 8 + tr * 2;
                        const int s0  = k_beg + kj0;
                        const float ks0 = sh_k_scale[kj0];
                        const float ks1 = sh_k_scale[kj0 + 1];
                        if (full_lo && aligned_stride) {
                            *reinterpret_cast<float2*>(scores + static_cast<size_t>(t_lo) * score_stride + s0) =
                                make_float2(v0 * ks0, v1 * ks1);
                        } else if (t_lo < T) {
                            const int s1 = s0 + 1;
                            float* row_lo = scores + static_cast<size_t>(t_lo) * score_stride;
                            if (s0 <= pos_lo && s0 < k_limit) row_lo[s0] = v0 * ks0;
                            else if (!DEV_POS_ONLY && s0 < kv_len) row_lo[s0] = __uint_as_float(0xFF800000u);
                            if (s1 <= pos_lo && s1 < k_limit) row_lo[s1] = v1 * ks1;
                            else if (!DEV_POS_ONLY && s1 < kv_len) row_lo[s1] = __uint_as_float(0xFF800000u);
                        }
                        if (full_hi && aligned_stride) {
                            *reinterpret_cast<float2*>(scores + static_cast<size_t>(t_hi) * score_stride + s0) =
                                make_float2(v2 * ks0, v3 * ks1);
                        } else if (t_hi < T) {
                            const int s1 = s0 + 1;
                            float* row_hi = scores + static_cast<size_t>(t_hi) * score_stride;
                            if (s0 <= pos_hi && s0 < k_limit) row_hi[s0] = v2 * ks0;
                            else if (!DEV_POS_ONLY && s0 < kv_len) row_hi[s0] = __uint_as_float(0xFF800000u);
                            if (s1 <= pos_hi && s1 < k_limit) row_hi[s1] = v3 * ks1;
                            else if (!DEV_POS_ONLY && s1 < kv_len) row_hi[s1] = __uint_as_float(0xFF800000u);
                        }
                    }
                }
            }
        } else {
            // BQ == 4, BK == 128: each of 8 warps owns 16 keys (2 N8 tiles)!
            const int n_w = warp * 16;
            float d[2][4];
            d[0][0] = 0.0f; d[0][1] = 0.0f; d[0][2] = 0.0f; d[0][3] = 0.0f;
            d[1][0] = 0.0f; d[1][1] = 0.0f; d[1][2] = 0.0f; d[1][3] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < DI; ks += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[g][ks + tr * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[g + 8][ks + tr * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[g][ks + 16 + tr * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q_fp8[g + 8][ks + 16 + tr * 4]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int kn = n_w + nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_k_fp8[kn][ks + tr * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_k_fp8[kn][ks + 16 + tr * 4]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                float v0 = ew_lo * fmaxf(d[nt][0], 0.0f);
                float v1 = ew_lo * fmaxf(d[nt][1], 0.0f);
                float v2 = ew_hi * fmaxf(d[nt][2], 0.0f);
                float v3 = ew_hi * fmaxf(d[nt][3], 0.0f);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 4); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 4); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
                if ((g & 3) == 0) {
                    const int kj0 = n_w + nt * 8 + tr * 2;
                    const int s0  = k_beg + kj0;
                    const int s1  = s0 + 1;
                    const float ks0 = sh_k_scale[kj0];
                    const float ks1 = sh_k_scale[kj0 + 1];
                    if (t_lo < T) {
                        float* row_lo = scores + static_cast<size_t>(t_lo) * score_stride;
                        if (s0 <= pos_lo && s0 < k_limit) row_lo[s0] = v0 * ks0;
                        else if (!DEV_POS_ONLY && s0 < kv_len) row_lo[s0] = __uint_as_float(0xFF800000u);
                        if (s1 <= pos_lo && s1 < k_limit) row_lo[s1] = v1 * ks1;
                        else if (!DEV_POS_ONLY && s1 < kv_len) row_lo[s1] = __uint_as_float(0xFF800000u);
                    }
                    if (t_hi < T) {
                        float* row_hi = scores + static_cast<size_t>(t_hi) * score_stride;
                        if (s0 <= pos_hi && s0 < k_limit) row_hi[s0] = v2 * ks0;
                        else if (!DEV_POS_ONLY && s0 < kv_len) row_hi[s0] = __uint_as_float(0xFF800000u);
                        if (s1 <= pos_hi && s1 < k_limit) row_hi[s1] = v3 * ks1;
                        else if (!DEV_POS_ONLY && s1 < kv_len) row_hi[s1] = __uint_as_float(0xFF800000u);
                    }
                }
            }
        }
        if (k_beg + step_k < k_limit) __syncthreads();
    }
}

// Lightweight 1-barrier FP8 Decode Scorer (`T == 1`): 2 KB SMEM, ZERO K-SMEM staging, 2x less HBM than FP16!
// Loads 2x uint4 (32 FP8 bytes/thread, 4 threads/key = 64 keys/CTA) directly into registers with causal CTA pruning.
template <bool DEV_POS_ONLY, typename QIdxT, typename WIdxT>
__global__ __launch_bounds__(256)
void dsa_indexer_score_fp8_t1_kernel(
    const QIdxT* __restrict__ q_idx,              // [1, 4, 128]
    const WIdxT* __restrict__ w_idx,              // [1, 4]
    const uint8_t* __restrict__ K_idx_pages_fp8,  // [num_pages, 512, 128] E4M3
    const uint8_t* __restrict__ K_idx_scales_ue8, // [num_pages, 512] UE8M0
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ pos_ids,          // [1]
    float* __restrict__ scores,                   // [1, score_stride]
    int kv_len, int score_stride,
    int topk_bypass,
    float weight_scale
) {
    constexpr int HI = 4;
    constexpr int DI = 128;

    const int pos_q = pos_ids[0];
    if (topk_bypass > 0 && pos_q + 1 <= topk_bypass) return;

    const int k_beg   = static_cast<int>(blockIdx.x) * 64;
    const int k_limit = DEV_POS_ONLY ? (pos_q + 1) : kv_len;
    if (k_beg >= k_limit) return;
    if (DEV_POS_ONLY && k_beg > pos_q) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    __shared__ float sh_q[HI][DI]; // 2,048 B
    __shared__ float sh_w[HI];     // 16 B

    // Warps 0..3 quantize Q[0, warp, 0..127] to E4M3 + UE8M0 and cache dequantized E4M3 values in sh_q
    if (warp < HI) {
        const QIdxT* qptr = q_idx + static_cast<size_t>(warp) * DI;
        const int c = lane * 4;
        const float q0 = to_f32(qptr[c + 0]);
        const float q1 = to_f32(qptr[c + 1]);
        const float q2 = to_f32(qptr[c + 2]);
        const float q3 = to_f32(qptr[c + 3]);
        float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const uint8_t q_ue8 = ue8m0_ceil_exp_from_amax_e4m3(amax);
        const float q_inv   = ue8m0_inv_to_f32(q_ue8);
        const uint16_t p01  = f32x2_to_e4m3x2_u16(q0 * q_inv, q1 * q_inv);
        const uint16_t p23  = f32x2_to_e4m3x2_u16(q2 * q_inv, q3 * q_inv);
        const __half2 h01   = __half2(__nv_cvt_fp8x2_to_halfraw2(p01, __NV_E4M3));
        const __half2 h23   = __half2(__nv_cvt_fp8x2_to_halfraw2(p23, __NV_E4M3));
        const float2 f01    = __half22float2(h01);
        const float2 f23    = __half22float2(h23);
        *reinterpret_cast<float4*>(&sh_q[warp][c]) = make_float4(f01.x, f01.y, f23.x, f23.y);
        if (lane == 0) {
            sh_w[warp] = to_f32(w_idx[warp]) * weight_scale * ue8m0_to_f32(q_ue8);
        }
    }
    __syncthreads();

    const int k_local = tid >> 2; // 0..63
    const int grp     = tid & 3;  // 0..3 (32 FP8 dims/thread)
    const int s       = k_beg + k_local;
    if (s >= k_limit) return;

    if (s > pos_q) {
        if (!DEV_POS_ONLY && grp == 0) scores[s] = __uint_as_float(0xFF800000u);
        return;
    }

    const int page_id = __ldg(page_table + (s >> 9));
    const int slot    = s & 511;
    const size_t key_idx = static_cast<size_t>(page_id) * 512 + slot;
    const uint8_t* kptr  = K_idx_pages_fp8 + key_idx * DI + grp * 32;

    const uint4 kw[2] = {
        *reinterpret_cast<const uint4*>(kptr + 0),
        *reinterpret_cast<const uint4*>(kptr + 16)
    };
    const uint32_t* words = reinterpret_cast<const uint32_t*>(kw);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t w4 = words[w];
        const __half2 h01 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w4 & 0xFFFFu), __NV_E4M3));
        const __half2 h23 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w4 >> 16), __NV_E4M3));
        const float2 f01  = __half22float2(h01);
        const float2 f23  = __half22float2(h23);
        const int c = grp * 32 + w * 4;
        const float4 q0v = *reinterpret_cast<const float4*>(&sh_q[0][c]);
        const float4 q1v = *reinterpret_cast<const float4*>(&sh_q[1][c]);
        const float4 q2v = *reinterpret_cast<const float4*>(&sh_q[2][c]);
        const float4 q3v = *reinterpret_cast<const float4*>(&sh_q[3][c]);
        d0 = fmaf(f01.x, q0v.x, fmaf(f01.y, q0v.y, fmaf(f23.x, q0v.z, fmaf(f23.y, q0v.w, d0))));
        d1 = fmaf(f01.x, q1v.x, fmaf(f01.y, q1v.y, fmaf(f23.x, q1v.z, fmaf(f23.y, q1v.w, d1))));
        d2 = fmaf(f01.x, q2v.x, fmaf(f01.y, q2v.y, fmaf(f23.x, q2v.z, fmaf(f23.y, q2v.w, d2))));
        d3 = fmaf(f01.x, q3v.x, fmaf(f01.y, q3v.y, fmaf(f23.x, q3v.z, fmaf(f23.y, q3v.w, d3))));
    }

    d0 += __shfl_xor_sync(0xffffffffu, d0, 2); d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 2); d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
    d2 += __shfl_xor_sync(0xffffffffu, d2, 2); d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
    d3 += __shfl_xor_sync(0xffffffffu, d3, 2); d3 += __shfl_xor_sync(0xffffffffu, d3, 1);

    if (grp == 0) {
        const float k_sc = ue8m0_to_f32(__ldg(K_idx_scales_ue8 + key_idx));
        const float sc = k_sc * fmaf(sh_w[0], fmaxf(d0, 0.0f),
                                fmaf(sh_w[1], fmaxf(d1, 0.0f),
                                fmaf(sh_w[2], fmaxf(d2, 0.0f),
                                     sh_w[3] * fmaxf(d3, 0.0f))));
        scores[s] = sc;
    }
}

// Explicit-kv_len FP8 Tensor-Core DSA Scorer (with causal CTA pruning + optional `topk_bypass > 0` short-context skip!)
template <typename QIdxT = __half, typename WIdxT = __half>
inline void dsa_indexer_score_fp8(
    const QIdxT* q_idx, const WIdxT* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids,
    float* scores,
    int T, int kv_len, int score_stride,
    float weight_scale = 0.04419417382415922f, // (128 * 4)^-0.5
    int topk_bypass = 0,                        // >0 skips scoring completely when kv_len <= topk_bypass
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || kv_len <= 0) return;
    if (topk_bypass > 0 && kv_len <= topk_bypass) return;
    if (T == 1) {
        const int k_blocks = (kv_len + 63) / 64;
        dsa_indexer_score_fp8_t1_kernel<false, QIdxT, WIdxT><<<k_blocks, 256, 0, stream>>>(
            q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table, pos_ids,
            scores, kv_len, score_stride, topk_bypass, weight_scale);
    } else if (T <= 8) {
        const int q_blocks = (T + 3) / 4;
        const int k_tiles  = (kv_len + 127) / 128;
        const int k_blocks = (k_tiles < 170) ? k_tiles : 170;
        dsa_indexer_score_fp8_tc_kernel<4, 128, false, QIdxT, WIdxT><<<dim3(k_blocks, q_blocks), 256, 0, stream>>>(
            q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table, pos_ids,
            scores, T, kv_len, score_stride, topk_bypass, weight_scale);
    } else {
        const int q_blocks = (T + 31) / 32;
        const int k_tiles  = (kv_len + 63) / 64;
        int k_blocks = (680 + q_blocks - 1) / q_blocks;
        if (k_blocks < 8)   k_blocks = 8;
        if (k_blocks > 170) k_blocks = 170;
        if (k_blocks > k_tiles) k_blocks = k_tiles;
        dsa_indexer_score_fp8_tc_kernel<32, 64, false, QIdxT, WIdxT><<<dim3(k_blocks, q_blocks), 256, 0, stream>>>(
            q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table, pos_ids,
            scores, T, kv_len, score_stride, topk_bypass, weight_scale);
    }
}

// CUDA-Graph-Safe Device-Pos FP8 Tensor-Core DSA Scorer (reads `pos_ids[t]` directly on device;
// exits immediately when `q_max_pos + 1 <= topk` or `k_start > q_max_pos`!).
template <typename QIdxT = __half, typename WIdxT = __half>
inline void dsa_indexer_score_fp8_dev_pos(
    const QIdxT* q_idx, const WIdxT* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids,
    float* scores,
    int T, int max_ctx, int score_stride, int topk = 2048,
    float weight_scale = 0.04419417382415922f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || max_ctx <= 0) return;
    if (T == 1) {
        const int k_blocks = (max_ctx + 63) / 64;
        dsa_indexer_score_fp8_t1_kernel<true, QIdxT, WIdxT><<<k_blocks, 256, 0, stream>>>(
            q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table, pos_ids,
            scores, max_ctx, score_stride, topk, weight_scale);
    } else if (T <= 8) {
        const int q_blocks = (T + 3) / 4;
        const int k_tiles  = (max_ctx + 127) / 128;
        const int k_blocks = (k_tiles < 170) ? ((k_tiles > 0) ? k_tiles : 1) : 170;
        dsa_indexer_score_fp8_tc_kernel<4, 128, true, QIdxT, WIdxT><<<dim3(k_blocks, q_blocks), 256, 0, stream>>>(
            q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table, pos_ids,
            scores, T, max_ctx, score_stride, topk, weight_scale);
    } else {
        const int q_blocks = (T + 31) / 32;
        const int k_tiles  = (max_ctx + 63) / 64;
        int k_blocks = (680 + q_blocks - 1) / q_blocks;
        if (k_blocks < 8)   k_blocks = 8;
        if (k_blocks > 170) k_blocks = 170;
        if (k_blocks > k_tiles) k_blocks = k_tiles;
        if (k_blocks < 1) k_blocks = 1;
        dsa_indexer_score_fp8_tc_kernel<32, 64, true, QIdxT, WIdxT><<<dim3(k_blocks, q_blocks), 256, 0, stream>>>(
            q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table, pos_ids,
            scores, T, max_ctx, score_stride, topk, weight_scale);
    }
}

// 5b) DSA Lightning Indexer Scorer:
//     score[t, s] = sum_{h=0..3} (w_idx[t, h] * weight_scale) * max(0, dot(q_idx[t, h], k_idx[s]))
//     for s <= pos_ids[t], else -INFINITY.
template <typename QIdxT, typename WIdxT>
__global__ __launch_bounds__(256)
void dsa_indexer_score_kernel(
    const QIdxT* __restrict__ q_idx,       // [T, 4, 128]
    const WIdxT* __restrict__ w_idx,       // [T, 4]
    const __half* __restrict__ K_idx_pages,// [num_pages, 512, 128] FP16
    const int32_t* __restrict__ page_table,// [max_pages]
    const int32_t* __restrict__ pos_ids,   // [T]
    float* __restrict__ scores,            // [T, score_stride] FP32
    int T, int kv_len, int score_stride,
    float weight_scale
) {
    constexpr int HI = 4;
    constexpr int DI = 128;

    const int t     = static_cast<int>(blockIdx.y);
    const int k_beg = static_cast<int>(blockIdx.x) * 64; // 64 keys per CTA (4 threads/key x 256 threads)
    if (t >= T || k_beg >= kv_len) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int pos_q = pos_ids[t];

    __shared__ float sh_q[HI][DI]; // 2,048 B
    __shared__ float sh_w[HI];     // 16 B

    // Load q_idx[t, 0..3, 0..127] (512 elems across 256 threads = 2/thread)
    const QIdxT* qbase = q_idx + static_cast<size_t>(t) * HI * DI;
    sh_q[tid >> 7][tid & 127]           = to_f32(qbase[tid]);
    sh_q[(tid + 256) >> 7][(tid + 256) & 127] = to_f32(qbase[tid + 256]);
    if (tid < HI) {
        sh_w[tid] = to_f32(w_idx[static_cast<size_t>(t) * HI + tid]) * weight_scale;
    }
    __syncthreads();

    const int k_local = tid >> 2; // 0..63
    const int grp     = tid & 3;  // 0..3 (32 dims/thread)
    const int s       = k_beg + k_local;
    if (s >= kv_len) return;

    if (s > pos_q) {
        if (grp == 0) scores[static_cast<size_t>(t) * score_stride + s] = __uint_as_float(0xFF800000u);
        return;
    }

    const int page_id = __ldg(page_table + (s >> 9));
    const int slot    = s & 511;
    const __half* kptr = K_idx_pages + (static_cast<size_t>(page_id) * 512 + slot) * DI + grp * 32;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
        const uint4 kraw = *reinterpret_cast<const uint4*>(kptr + i);
        const __half2* kv = reinterpret_cast<const __half2*>(&kraw);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 kf = __half22float2(kv[u]);
            const int c = grp * 32 + i + u * 2;
            d0 = fmaf(kf.x, sh_q[0][c], fmaf(kf.y, sh_q[0][c + 1], d0));
            d1 = fmaf(kf.x, sh_q[1][c], fmaf(kf.y, sh_q[1][c + 1], d1));
            d2 = fmaf(kf.x, sh_q[2][c], fmaf(kf.y, sh_q[2][c + 1], d2));
            d3 = fmaf(kf.x, sh_q[3][c], fmaf(kf.y, sh_q[3][c + 1], d3));
        }
    }

    // Reduce across 4 threads (grp = 0..3)
    d0 += __shfl_xor_sync(0xffffffffu, d0, 2); d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 2); d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
    d2 += __shfl_xor_sync(0xffffffffu, d2, 2); d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
    d3 += __shfl_xor_sync(0xffffffffu, d3, 2); d3 += __shfl_xor_sync(0xffffffffu, d3, 1);

    if (grp == 0) {
        float sc = fmaf(sh_w[0], fmaxf(d0, 0.0f),
                   fmaf(sh_w[1], fmaxf(d1, 0.0f),
                   fmaf(sh_w[2], fmaxf(d2, 0.0f),
                        sh_w[3] * fmaxf(d3, 0.0f))));
        scores[static_cast<size_t>(t) * score_stride + s] = sc;
    }
}

template <typename QIdxT = __half, typename WIdxT = __half>
inline void dsa_indexer_score(
    const QIdxT* q_idx, const WIdxT* w_idx,
    const __half* K_idx_pages, const int32_t* page_table, const int32_t* pos_ids,
    float* scores,
    int T, int kv_len, int score_stride,
    float weight_scale = 0.04419417382415922f, // (128 * 4)^-0.5
    cudaStream_t stream = nullptr
) {
    dim3 grid((kv_len + 63) / 64, T);
    dsa_indexer_score_kernel<QIdxT, WIdxT><<<grid, 256, 0, stream>>>(
        q_idx, w_idx, K_idx_pages, page_table, pos_ids, scores, T, kv_len, score_stride, weight_scale);
}

// 5c) Exact DSA Top-K Selector (2-Global-Read 11-bit MSB Radix + SMEM Candidate Refinement + Lowest-Index Tie-Break!)
//     Works for any causal_len >= 1 and any topk (e.g., 2048); 41 KB SMEM (<= 48 KB), 0B spills, zero CPU-GPU sync!
__device__ __forceinline__ uint32_t float_to_sortable_u32(float v) {
    if (isnan(v)) return 0u;
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

template <int BINS>
__device__ __forceinline__ void dsa_radix_find_bin_desc(
    const uint32_t* __restrict__ sh_hist,
    int32_t target,
    int tid, int warp, int lane,
    int32_t* __restrict__ sh_warp_scan,
    uint32_t& sh_chosen_bin,
    int32_t& sh_chosen_gt,
    int32_t& sh_chosen_cnt,
    int32_t& sh_chosen_rem
) {
    constexpr int PER_T = BINS / 256;
    uint32_t my_sum = 0u;
    #pragma unroll
    for (int k = 0; k < PER_T; ++k) {
        my_sum += sh_hist[(BINS - 1) - (tid * PER_T + k)];
    }
    uint32_t scan = my_sum;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, scan, o);
        if (lane >= o) scan += up;
    }
    if (lane == 31) sh_warp_scan[warp] = static_cast<int32_t>(scan);
    __syncthreads();
    if (warp == 0) {
        const uint32_t wv = (lane < 8) ? static_cast<uint32_t>(sh_warp_scan[lane]) : 0u;
        uint32_t ws = wv;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, ws, o);
            if (lane >= o) ws += up;
        }
        if (lane < 8) sh_warp_scan[lane] = static_cast<int32_t>(ws - wv);
    }
    __syncthreads();

    const uint32_t excl = static_cast<uint32_t>(sh_warp_scan[warp]) + (scan - my_sum);
    const uint32_t targ = static_cast<uint32_t>(target);
    if (excl < targ && excl + my_sum >= targ) {
        uint32_t run = excl;
        for (int k = 0; k < PER_T; ++k) {
            const uint32_t b = static_cast<uint32_t>((BINS - 1) - (tid * PER_T + k));
            const uint32_t c = sh_hist[b];
            if (run + c >= targ) {
                sh_chosen_bin = b;
                sh_chosen_gt  = static_cast<int32_t>(run);
                sh_chosen_cnt = static_cast<int32_t>(c);
                sh_chosen_rem = static_cast<int32_t>(targ - run);
                break;
            }
            run += c;
        }
    }
    __syncthreads();
}

template <bool DEV_POS_SKIP_SHORT>
__global__ __launch_bounds__(256)
void dsa_topk_select_fast_kernel(
    const float* __restrict__ scores,    // [T, score_stride] FP32
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t* __restrict__ topk_indices,  // [T, topk] (-1 padded if causal_len < topk when !DEV_POS_SKIP_SHORT)
    int T, int kv_len, int score_stride, int topk
) {
    constexpr int kMaxCandSmem = 4096;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int causal_len = DEV_POS_SKIP_SHORT ? (pos_ids[t] + 1) : min(kv_len, pos_ids[t] + 1);
    int32_t* out_row = topk_indices + static_cast<size_t>(t) * topk;

    if (causal_len <= topk) {
        if constexpr (!DEV_POS_SKIP_SHORT) {
            for (int i = tid; i < topk; i += 256) {
                out_row[i] = (i < causal_len) ? i : -1;
            }
        }
        return;
    }

    const float* srow = scores + static_cast<size_t>(t) * score_stride;

    __shared__ uint32_t sh_hist[2048];             //  8,192 B
    __shared__ uint32_t sh_cand_key[kMaxCandSmem]; // 16,384 B
    __shared__ int32_t  sh_cand_idx[kMaxCandSmem]; // 16,384 B
    __shared__ uint32_t sh_bin;
    __shared__ int32_t  sh_gt;
    __shared__ int32_t  sh_cnt;
    __shared__ int32_t  sh_rem;
    __shared__ int32_t  sh_gt_base;
    __shared__ int32_t  sh_eq_base;
    __shared__ int32_t  sh_warp_gt[8];
    __shared__ int32_t  sh_warp_eq[8];             // total ~41,048 B <= 48 KB!

    // Pass 0: 11-bit MSB histogram (2048 bins) over srow[0..causal_len-1]
    #pragma unroll
    for (int i = 0; i < 8; ++i) sh_hist[tid + i * 256] = 0u;
    __syncthreads();

    const int n4 = causal_len >> 2;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    if (aligned16) {
        for (int s4 = tid; s4 < n4; s4 += 256) {
            const float4 v = *reinterpret_cast<const float4*>(srow + s4 * 4);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.x) >> 21], 1u);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.y) >> 21], 1u);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.z) >> 21], 1u);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.w) >> 21], 1u);
        }
        for (int s = (n4 << 2) + tid; s < causal_len; s += 256) {
            atomicAdd(&sh_hist[float_to_sortable_u32(srow[s]) >> 21], 1u);
        }
    } else {
        for (int s = tid; s < causal_len; s += 256) {
            atomicAdd(&sh_hist[float_to_sortable_u32(srow[s]) >> 21], 1u);
        }
    }
    __syncthreads();

    dsa_radix_find_bin_desc<2048>(sh_hist, topk, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
    const uint32_t bin0 = sh_bin;
    const int32_t  gt0  = sh_gt;
    const int32_t  c0   = sh_cnt;
    const int32_t  rem0 = sh_rem;

    if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
    __syncthreads();

    // Fast 2-Global-Read path: when the boundary 11-bit bin fits in SMEM (c0 <= 4096, >99.9% of cases!)
    if (c0 <= kMaxCandSmem) {
        // Single ordered global pass: emit `> bin0` directly to out_row[0..gt0-1] & cache `== bin0` in SMEM!
        for (int s0 = 0; s0 < causal_len; s0 += 256) {
            const int s = s0 + tid;
            uint32_t key = 0u;
            bool is_gt = false;
            bool is_eq = false;
            if (s < causal_len) {
                key = float_to_sortable_u32(srow[s]);
                const uint32_t b = key >> 21;
                is_gt = (b > bin0);
                is_eq = (b == bin0);
            }
            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
            const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
            if (lane == 0) {
                sh_warp_gt[warp] = __popc(m_gt);
                sh_warp_eq[warp] = __popc(m_eq);
            }
            __syncthreads();

            if (warp == 0) {
                const int32_t wg = (lane < 8) ? sh_warp_gt[lane] : 0;
                const int32_t we = (lane < 8) ? sh_warp_eq[lane] : 0;
                int32_t sg = wg, se = we;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                    const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                    if (lane >= o) { sg += ug; se += ue; }
                }
                if (lane < 8) {
                    sh_warp_gt[lane] = sg - wg;
                    sh_warp_eq[lane] = se - we;
                }
            }
            __syncthreads();

            const int32_t base_gt = sh_gt_base;
            const int32_t base_eq = sh_eq_base;
            if (is_gt) {
                const int32_t dst = base_gt + sh_warp_gt[warp] + l_gt;
                if (dst < gt0) out_row[dst] = s;
            } else if (is_eq) {
                const int32_t cpos = base_eq + sh_warp_eq[warp] + l_eq;
                if (cpos < c0) {
                    sh_cand_key[cpos] = key;
                    sh_cand_idx[cpos] = s;
                }
            }
            __syncthreads();
            if (tid == 255) {
                sh_gt_base = base_gt + sh_warp_gt[7] + __popc(m_gt);
                sh_eq_base = base_eq + sh_warp_eq[7] + __popc(m_eq);
            }
            __syncthreads();
        }

        if (rem0 == c0) {
            // Exact boundary: all c0 candidates belong in top-k!
            for (int i = tid; i < c0; i += 256) {
                out_row[gt0 + i] = sh_cand_idx[i];
            }
            return;
        }

        // SMEM Pass 1: 11-bit middle radix ((key >> 10) & 0x7FF) over c0 candidates
        #pragma unroll
        for (int i = 0; i < 8; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int i = tid; i < c0; i += 256) {
            atomicAdd(&sh_hist[(sh_cand_key[i] >> 10) & 0x7FFu], 1u);
        }
        __syncthreads();
        dsa_radix_find_bin_desc<2048>(sh_hist, rem0, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t prefix22 = (bin0 << 11) | sh_bin;
        const int32_t  rem1     = sh_rem;

        // SMEM Pass 2: 10-bit LSB radix (key & 0x3FF) over candidates matching prefix22
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int i = tid; i < c0; i += 256) {
            const uint32_t k = sh_cand_key[i];
            if ((k >> 10) == prefix22) {
                atomicAdd(&sh_hist[k & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem1, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t thresh = (prefix22 << 10) | sh_bin;
        const int32_t  rem_eq = sh_rem;
        const int32_t  gt1    = rem0 - rem_eq;

        if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
        __syncthreads();

        // SMEM ordered gather (sh_cand_idx is already strictly ascending in original s -> deterministic tie-break!)
        for (int i0 = 0; i0 < c0; i0 += 256) {
            const int i = i0 + tid;
            bool is_gt = false;
            bool is_eq = false;
            int32_t orig_s = 0;
            if (i < c0) {
                const uint32_t k = sh_cand_key[i];
                orig_s = sh_cand_idx[i];
                is_gt  = (k > thresh);
                is_eq  = (k == thresh);
            }
            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
            const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
            if (lane == 0) {
                sh_warp_gt[warp] = __popc(m_gt);
                sh_warp_eq[warp] = __popc(m_eq);
            }
            __syncthreads();
            if (warp == 0) {
                const int32_t wg = (lane < 8) ? sh_warp_gt[lane] : 0;
                const int32_t we = (lane < 8) ? sh_warp_eq[lane] : 0;
                int32_t sg = wg, se = we;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                    const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                    if (lane >= o) { sg += ug; se += ue; }
                }
                if (lane < 8) {
                    sh_warp_gt[lane] = sg - wg;
                    sh_warp_eq[lane] = se - we;
                }
            }
            __syncthreads();
            const int32_t base_gt = sh_gt_base;
            const int32_t base_eq = sh_eq_base;
            if (is_gt) {
                const int32_t dst = base_gt + sh_warp_gt[warp] + l_gt;
                if (dst < gt1) out_row[gt0 + dst] = orig_s;
            } else if (is_eq) {
                const int32_t epos = base_eq + sh_warp_eq[warp] + l_eq;
                if (epos < rem_eq) out_row[gt0 + gt1 + epos] = orig_s;
            }
            __syncthreads();
            if (tid == 255) {
                sh_gt_base = base_gt + sh_warp_gt[7] + __popc(m_gt);
                sh_eq_base = base_eq + sh_warp_eq[7] + __popc(m_eq);
            }
            __syncthreads();
        }
        return;
    }

    // Fallback global refinement when boundary bin has > 4096 entries (e.g. pathological all-equal scores)
    #pragma unroll
    for (int i = 0; i < 8; ++i) sh_hist[tid + i * 256] = 0u;
    __syncthreads();
    for (int s = tid; s < causal_len; s += 256) {
        const uint32_t key = float_to_sortable_u32(srow[s]);
        if ((key >> 21) == bin0) atomicAdd(&sh_hist[(key >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    dsa_radix_find_bin_desc<2048>(sh_hist, rem0, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
    const uint32_t prefix22 = (bin0 << 11) | sh_bin;
    const int32_t  rem1     = sh_rem;

    #pragma unroll
    for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
    __syncthreads();
    for (int s = tid; s < causal_len; s += 256) {
        const uint32_t key = float_to_sortable_u32(srow[s]);
        if ((key >> 10) == prefix22) atomicAdd(&sh_hist[key & 0x3FFu], 1u);
    }
    __syncthreads();
    dsa_radix_find_bin_desc<1024>(sh_hist, rem1, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);

    const uint32_t thresh = (prefix22 << 10) | sh_bin;
    const int32_t  rem_eq = sh_rem;
    const int32_t  gt_cnt = topk - rem_eq;

    if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
    __syncthreads();

    for (int s0 = 0; s0 < causal_len; s0 += 256) {
        const int s = s0 + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (s < causal_len) {
            const uint32_t key = float_to_sortable_u32(srow[s]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
        const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
        if (lane == 0) {
            sh_warp_gt[warp] = __popc(m_gt);
            sh_warp_eq[warp] = __popc(m_eq);
        }
        __syncthreads();

        if (warp == 0) {
            const int32_t wg = (lane < 8) ? sh_warp_gt[lane] : 0;
            const int32_t we = (lane < 8) ? sh_warp_eq[lane] : 0;
            int32_t sg = wg, se = we;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                if (lane >= o) { sg += ug; se += ue; }
            }
            if (lane < 8) {
                sh_warp_gt[lane] = sg - wg;
                sh_warp_eq[lane] = se - we;
            }
        }
        __syncthreads();

        const int32_t base_gt = sh_gt_base;
        const int32_t base_eq = sh_eq_base;
        if (is_gt) {
            const int32_t dst = base_gt + sh_warp_gt[warp] + l_gt;
            if (dst < gt_cnt) out_row[dst] = s;
        } else if (is_eq) {
            const int32_t eq_pos = base_eq + sh_warp_eq[warp] + l_eq;
            if (eq_pos < rem_eq) out_row[gt_cnt + eq_pos] = s;
        }
        __syncthreads();
        if (tid == 255) {
            sh_gt_base = base_gt + sh_warp_gt[7] + __popc(m_gt);
            sh_eq_base = base_eq + sh_warp_eq[7] + __popc(m_eq);
        }
        __syncthreads();
    }
}

// Ascending radix bin finder (for exact smallest-index tie-breaking in multi-CTA DSA Top-K)
template <int BINS>
__device__ __forceinline__ void dsa_radix_find_bin_asc(
    const uint32_t* __restrict__ sh_hist,
    int32_t target,
    int tid, int warp, int lane,
    int32_t* __restrict__ sh_warp_scan,
    uint32_t& sh_chosen_bin,
    int32_t& sh_chosen_lt,
    int32_t& sh_chosen_cnt,
    int32_t& sh_chosen_rem
) {
    constexpr int PER_T = BINS / 256;
    uint32_t my_sum = 0u;
    #pragma unroll
    for (int k = 0; k < PER_T; ++k) {
        my_sum += sh_hist[tid * PER_T + k];
    }
    uint32_t scan = my_sum;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, scan, o);
        if (lane >= o) scan += up;
    }
    if (lane == 31) sh_warp_scan[warp] = static_cast<int32_t>(scan);
    __syncthreads();
    if (warp == 0) {
        const uint32_t wv = (lane < 8) ? static_cast<uint32_t>(sh_warp_scan[lane]) : 0u;
        uint32_t ws = wv;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, ws, o);
            if (lane >= o) ws += up;
        }
        if (lane < 8) sh_warp_scan[lane] = static_cast<int32_t>(ws - wv);
    }
    __syncthreads();

    const uint32_t excl = static_cast<uint32_t>(sh_warp_scan[warp]) + (scan - my_sum);
    const uint32_t targ = static_cast<uint32_t>(target);
    if (excl < targ && excl + my_sum >= targ) {
        uint32_t run = excl;
        for (int k = 0; k < PER_T; ++k) {
            const uint32_t b = static_cast<uint32_t>(tid * PER_T + k);
            const uint32_t c = sh_hist[b];
            if (run + c >= targ) {
                sh_chosen_bin = b;
                sh_chosen_lt  = static_cast<int32_t>(run);
                sh_chosen_cnt = static_cast<int32_t>(c);
                sh_chosen_rem = static_cast<int32_t>(targ - run);
                break;
            }
            run += c;
        }
    }
    __syncthreads();
}

// Vectorized 1-CTA-per-token 12-bit+10-bit+10-bit radix Top-K for large prefill batches (`T > 64`):
// 12-bit MSB (4096 bins) cuts boundary bin size 2x (avoids fallback at 64K!), and processes
// 1,024 floats/iter (`float4` loads) with 2 barriers/1024 floats (8x fewer barriers than legacy!).
template <bool DEV_POS_SKIP_SHORT>
__global__ __launch_bounds__(256)
void dsa_topk_select_fast_vec_kernel(
    const float* __restrict__ scores,    // [T, score_stride] FP32
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t* __restrict__ topk_indices,  // [T, topk]
    int T, int kv_len, int score_stride, int topk
) {
    constexpr int kMaxCandSmem = 3584;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int causal_len = DEV_POS_SKIP_SHORT ? (pos_ids[t] + 1) : min(kv_len, pos_ids[t] + 1);
    int32_t* out_row = topk_indices + static_cast<size_t>(t) * topk;

    if (causal_len <= topk) {
        if constexpr (!DEV_POS_SKIP_SHORT) {
            for (int i = tid; i < topk; i += 256) {
                out_row[i] = (i < causal_len) ? i : -1;
            }
        }
        return;
    }

    const float* srow = scores + static_cast<size_t>(t) * score_stride;

    __shared__ uint32_t sh_hist[4096];             // 16,384 B (12-bit MSB!)
    __shared__ uint32_t sh_cand_key[kMaxCandSmem]; // 14,336 B
    __shared__ int32_t  sh_cand_idx[kMaxCandSmem]; // 14,336 B
    __shared__ uint32_t sh_bin;
    __shared__ int32_t  sh_gt;
    __shared__ int32_t  sh_cnt;
    __shared__ int32_t  sh_rem;
    __shared__ int32_t  sh_gt_base;
    __shared__ int32_t  sh_eq_base;
    __shared__ int32_t  sh_warp_gt[2][8];
    __shared__ int32_t  sh_warp_eq[2][8];          // total ~45,208 B <= 48 KB!

    // Pass 0: 12-bit MSB histogram (4096 bins)
    #pragma unroll
    for (int i = 0; i < 16; ++i) sh_hist[tid + i * 256] = 0u;
    __syncthreads();

    const int n4 = causal_len >> 2;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    if (aligned16) {
        for (int s4 = tid; s4 < n4; s4 += 256) {
            const float4 v = *reinterpret_cast<const float4*>(srow + s4 * 4);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.x) >> 20], 1u);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.y) >> 20], 1u);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.z) >> 20], 1u);
            atomicAdd(&sh_hist[float_to_sortable_u32(v.w) >> 20], 1u);
        }
        for (int s = (n4 << 2) + tid; s < causal_len; s += 256) {
            atomicAdd(&sh_hist[float_to_sortable_u32(srow[s]) >> 20], 1u);
        }
    } else {
        for (int s = tid; s < causal_len; s += 256) {
            atomicAdd(&sh_hist[float_to_sortable_u32(srow[s]) >> 20], 1u);
        }
    }
    __syncthreads();

    dsa_radix_find_bin_desc<4096>(sh_hist, topk, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);
    const uint32_t bin0 = sh_bin;
    const int32_t  gt0  = sh_gt;
    const int32_t  c0   = sh_cnt;
    const int32_t  rem0 = sh_rem;

    if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
    __syncthreads();

    if (c0 <= kMaxCandSmem) {
        // Vectorized 1,024-float/iter Pass 1: ONLY 2 __syncthreads() per 1,024 floats (8x fewer barriers!)
        int iter = 0;
        for (int s0 = 0; s0 < causal_len; s0 += 1024, ++iter) {
            const int buf = iter & 1;
            const int sb  = s0 + tid * 4;
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            uint32_t m_gt = 0u, m_eq = 0u;
            if (aligned16 && sb + 4 <= causal_len) {
                const float4 v = *reinterpret_cast<const float4*>(srow + sb);
                k0 = float_to_sortable_u32(v.x);
                k1 = float_to_sortable_u32(v.y);
                k2 = float_to_sortable_u32(v.z);
                k3 = float_to_sortable_u32(v.w);
                const uint32_t b0 = k0 >> 20, b1 = k1 >> 20, b2 = k2 >> 20, b3 = k3 >> 20;
                m_gt = ((b0 > bin0) ? 1u : 0u) | ((b1 > bin0) ? 2u : 0u) |
                       ((b2 > bin0) ? 4u : 0u) | ((b3 > bin0) ? 8u : 0u);
                m_eq = ((b0 == bin0) ? 1u : 0u) | ((b1 == bin0) ? 2u : 0u) |
                       ((b2 == bin0) ? 4u : 0u) | ((b3 == bin0) ? 8u : 0u);
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (sb + u < causal_len) {
                        const uint32_t ku = float_to_sortable_u32(srow[sb + u]);
                        if (u == 0) k0 = ku; else if (u == 1) k1 = ku; else if (u == 2) k2 = ku; else k3 = ku;
                        const uint32_t bu = ku >> 20;
                        if (bu > bin0) m_gt |= (1u << u);
                        else if (bu == bin0) m_eq |= (1u << u);
                    }
                }
            }
            const int32_t my_gt = __popc(m_gt);
            const int32_t my_eq = __popc(m_eq);
            int32_t w_gt = my_gt, w_eq = my_eq;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int32_t ug = __shfl_up_sync(0xffffffffu, w_gt, o);
                const int32_t ue = __shfl_up_sync(0xffffffffu, w_eq, o);
                if (lane >= o) { w_gt += ug; w_eq += ue; }
            }
            const int32_t base_gt = sh_gt_base;
            const int32_t base_eq = sh_eq_base;
            if (lane == 31) {
                sh_warp_gt[buf][warp] = w_gt;
                sh_warp_eq[buf][warp] = w_eq;
            }
            __syncthreads();
            if (warp == 0) {
                const int32_t wg = (lane < 8) ? sh_warp_gt[buf][lane] : 0;
                const int32_t we = (lane < 8) ? sh_warp_eq[buf][lane] : 0;
                int32_t sg = wg, se = we;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                    const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                    if (lane >= o) { sg += ug; se += ue; }
                }
                if (lane < 8) {
                    sh_warp_gt[buf][lane] = sg - wg;
                    sh_warp_eq[buf][lane] = se - we;
                }
                if (lane == 7) {
                    sh_gt_base = base_gt + sg;
                    sh_eq_base = base_eq + se;
                }
            }
            __syncthreads();

            if (m_gt | m_eq) {
                int32_t dst_gt = base_gt + sh_warp_gt[buf][warp] + (w_gt - my_gt);
                int32_t dst_eq = base_eq + sh_warp_eq[buf][warp] + (w_eq - my_eq);
                auto emit = [&](int u, uint32_t ku) {
                    if (m_gt & (1u << u)) {
                        if (dst_gt < gt0) out_row[dst_gt] = sb + u;
                        ++dst_gt;
                    } else if (m_eq & (1u << u)) {
                        if (dst_eq < c0) {
                            sh_cand_key[dst_eq] = ku;
                            sh_cand_idx[dst_eq] = sb + u;
                        }
                        ++dst_eq;
                    }
                };
                emit(0, k0); emit(1, k1); emit(2, k2); emit(3, k3);
            }
        }
        __syncthreads();

        if (rem0 == c0) {
            for (int i = tid; i < c0; i += 256) out_row[gt0 + i] = sh_cand_idx[i];
            return;
        }

        // SMEM Pass 1: 10-bit middle radix ((key >> 10) & 0x3FF)
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int i = tid; i < c0; i += 256) atomicAdd(&sh_hist[(sh_cand_key[i] >> 10) & 0x3FFu], 1u);
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem0, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t prefix22 = (bin0 << 10) | sh_bin;
        const int32_t  rem1     = sh_rem;

        // SMEM Pass 2: 10-bit LSB radix (key & 0x3FF)
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int i = tid; i < c0; i += 256) {
            const uint32_t k = sh_cand_key[i];
            if ((k >> 10) == prefix22) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
        }
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem1, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t thresh = (prefix22 << 10) | sh_bin;
        const int32_t  rem_eq = sh_rem;
        const int32_t  gt1    = rem0 - rem_eq;

        if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
        __syncthreads();

        int c_iter = 0;
        for (int i0 = 0; i0 < c0; i0 += 256, ++c_iter) {
            const int buf = c_iter & 1;
            const int i = i0 + tid;
            bool is_gt = false, is_eq = false;
            int32_t orig_s = 0;
            if (i < c0) {
                const uint32_t k = sh_cand_key[i];
                orig_s = sh_cand_idx[i];
                is_gt  = (k > thresh);
                is_eq  = (k == thresh);
            }
            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
            const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
            const int32_t base_gt = sh_gt_base;
            const int32_t base_eq = sh_eq_base;
            if (lane == 0) {
                sh_warp_gt[buf][warp] = __popc(m_gt);
                sh_warp_eq[buf][warp] = __popc(m_eq);
            }
            __syncthreads();
            if (warp == 0) {
                const int32_t wg = (lane < 8) ? sh_warp_gt[buf][lane] : 0;
                const int32_t we = (lane < 8) ? sh_warp_eq[buf][lane] : 0;
                int32_t sg = wg, se = we;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                    const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                    if (lane >= o) { sg += ug; se += ue; }
                }
                if (lane < 8) {
                    sh_warp_gt[buf][lane] = sg - wg;
                    sh_warp_eq[buf][lane] = se - we;
                }
                if (lane == 7) {
                    sh_gt_base = base_gt + sg;
                    sh_eq_base = base_eq + se;
                }
            }
            __syncthreads();
            if (is_gt) {
                const int32_t dst = base_gt + sh_warp_gt[buf][warp] + l_gt;
                if (dst < gt1) out_row[gt0 + dst] = orig_s;
            } else if (is_eq) {
                const int32_t epos = base_eq + sh_warp_eq[buf][warp] + l_eq;
                if (epos < rem_eq) out_row[gt0 + gt1 + epos] = orig_s;
            }
        }
        return;
    }

    // Fallback when boundary bin has > 3584 entries (e.g. pathological all-equal scores)
    #pragma unroll
    for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
    __syncthreads();
    for (int s = tid; s < causal_len; s += 256) {
        const uint32_t key = float_to_sortable_u32(srow[s]);
        if ((key >> 20) == bin0) atomicAdd(&sh_hist[(key >> 10) & 0x3FFu], 1u);
    }
    __syncthreads();
    dsa_radix_find_bin_desc<1024>(sh_hist, rem0, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);
    const uint32_t prefix22 = (bin0 << 10) | sh_bin;
    const int32_t  rem1     = sh_rem;

    #pragma unroll
    for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
    __syncthreads();
    for (int s = tid; s < causal_len; s += 256) {
        const uint32_t key = float_to_sortable_u32(srow[s]);
        if ((key >> 10) == prefix22) atomicAdd(&sh_hist[key & 0x3FFu], 1u);
    }
    __syncthreads();
    dsa_radix_find_bin_desc<1024>(sh_hist, rem1, tid, warp, lane, sh_warp_gt[0], sh_bin, sh_gt, sh_cnt, sh_rem);

    const uint32_t thresh = (prefix22 << 10) | sh_bin;
    const int32_t  rem_eq = sh_rem;
    const int32_t  gt_cnt = topk - rem_eq;

    if (tid == 0) { sh_gt_base = 0; sh_eq_base = 0; }
    __syncthreads();

    int f_iter = 0;
    for (int s0 = 0; s0 < causal_len; s0 += 256, ++f_iter) {
        const int buf = f_iter & 1;
        const int s = s0 + tid;
        bool is_gt = false, is_eq = false;
        if (s < causal_len) {
            const uint32_t key = float_to_sortable_u32(srow[s]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
        const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
        const int32_t base_gt = sh_gt_base;
        const int32_t base_eq = sh_eq_base;
        if (lane == 0) {
            sh_warp_gt[buf][warp] = __popc(m_gt);
            sh_warp_eq[buf][warp] = __popc(m_eq);
        }
        __syncthreads();
        if (warp == 0) {
            const int32_t wg = (lane < 8) ? sh_warp_gt[buf][lane] : 0;
            const int32_t we = (lane < 8) ? sh_warp_eq[buf][lane] : 0;
            int32_t sg = wg, se = we;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                if (lane >= o) { sg += ug; se += ue; }
            }
            if (lane < 8) {
                sh_warp_gt[buf][lane] = sg - wg;
                sh_warp_eq[buf][lane] = se - we;
            }
            if (lane == 7) {
                sh_gt_base = base_gt + sg;
                sh_eq_base = base_eq + se;
            }
        }
        __syncthreads();
        if (is_gt) {
            const int32_t dst = base_gt + sh_warp_gt[buf][warp] + l_gt;
            if (dst < gt_cnt) out_row[dst] = s;
        } else if (is_eq) {
            const int32_t eq_pos = base_eq + sh_warp_eq[buf][warp] + l_eq;
            if (eq_pos < rem_eq) out_row[gt_cnt + eq_pos] = s;
        }
    }
}

// Warp-shuffle accelerated in-SMEM bitonic sort (`pow2 <= 2048`, `pow2 >= 32`, power of 2, 256 threads).
// Executes all `j <= 16` steps inside warp registers (`__shfl_xor_sync`) with ZERO barriers (cuts 66 -> 27 barriers!).
__device__ __forceinline__ void dsa_smem_bitonic_sort_asc(
    int32_t* __restrict__ sh_sort, int pow2, int tid, int warp, int lane
) {
    const int n_segs = pow2 >> 5;
    // Phase 1: sort every 32-element segment in warp registers (k = 2, 4, 8, 16, 32)
    for (int seg = warp; seg < n_segs; seg += 8) {
        int32_t v = sh_sort[seg * 32 + lane];
        #pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool asc = (k == 32) ? ((seg & 1) == 0) : ((lane & k) == 0);
            #pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_hi  = (asc == ((lane & j) != 0));
                v = keep_hi ? max(v, other) : min(v, other);
            }
        }
        sh_sort[seg * 32 + lane] = v;
    }
    __syncthreads();

    // Phase 2: outer stages k = 64 .. pow2
    const int half_n = pow2 >> 1;
    for (int k = 64; k <= pow2; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            const int j_mask = j - 1;
            for (int i = tid; i < half_n; i += 256) {
                const int idx0  = ((i & ~j_mask) << 1) | (i & j_mask);
                const int idx1  = idx0 + j;
                const bool asc  = ((idx0 & k) == 0);
                const int32_t a = sh_sort[idx0];
                const int32_t b = sh_sort[idx1];
                if (asc ? (a > b) : (a < b)) {
                    sh_sort[idx0] = b;
                    sh_sort[idx1] = a;
                }
            }
            __syncthreads();
        }
        // Finish j = 16, 8, 4, 2, 1 in warp registers (ZERO barriers!)
        for (int seg = warp; seg < n_segs; seg += 8) {
            int32_t v = sh_sort[seg * 32 + lane];
            const bool asc = (((seg << 5) & k) == 0);
            #pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, v, j);
                const bool keep_hi  = (asc == ((lane & j) != 0));
                v = keep_hi ? max(v, other) : min(v, other);
            }
            sh_sort[seg * 32 + lane] = v;
        }
        __syncthreads();
    }
}

// ============================================================================
// Wave N2 Lever #7: Multi-CTA Parallel 2-Pass 12+10+10-bit Radix Top-K (`grid=(G, T)`)
// Eliminates the 1-CTA 64K decode bottleneck (`760.4 us -> ~120-160 us` across 8L)!
// 12-bit MSB (4096 bins = 16 KB SMEM in Pass 1) halves hist traffic vs 8192 bins while
// keeping boundary bin c0 ~ 2,621 << 4,096 on continuous 64K scores (>99.99% 2-pass hit rate!).
// Uses static zero-initialized device BSS (zero cudaMalloc, 100% CUDA-Graph safe,
// zero spin-wait deadlock via last-CTA completion, 100% deterministic ascending-sorted
// output via warp-shuffle SMEM bitonic sort & exact smallest-index tie-breaking!).
// ============================================================================
static constexpr int kDsaTopkMultiMaxT   = 64;
static constexpr int kDsaTopkMultiMaxC0  = 4096;

struct alignas(16) DsaTopkMultiSlot {
    uint32_t hist[4096];
    uint32_t bin0;
    int32_t  gt0;
    int32_t  c0;
    int32_t  rem0;
    int32_t  fallback;
    uint32_t done_p1;
    uint32_t done_p2;
    int32_t  gt_cursor;
    int32_t  eq_cursor;
    uint32_t pad_[3];
    uint32_t cand_key[kDsaTopkMultiMaxC0];
    int32_t  cand_idx[kDsaTopkMultiMaxC0];
};

static __device__ DsaTopkMultiSlot g_dsa_topk_multi_ws[kDsaTopkMultiMaxT];

template <bool DEV_POS_SKIP_SHORT>
__global__ __launch_bounds__(256)
void dsa_topk_multi_pass1_kernel(
    const float* __restrict__ scores,    // [T, score_stride]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t* __restrict__ topk_indices,  // [T, topk]
    int T, int kv_len, int score_stride, int topk, int G
) {
    const int b = static_cast<int>(blockIdx.x); // 0..G-1
    const int t = static_cast<int>(blockIdx.y); // 0..T-1
    if (t >= T || b >= G) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int causal_len = DEV_POS_SKIP_SHORT ? (pos_ids[t] + 1) : min(kv_len, pos_ids[t] + 1);
    if (causal_len <= topk) {
        if constexpr (!DEV_POS_SKIP_SHORT) {
            if (b == 0) {
                int32_t* out_row = topk_indices + static_cast<size_t>(t) * topk;
                for (int i = tid; i < topk; i += 256) {
                    out_row[i] = (i < causal_len) ? i : -1;
                }
            }
        }
        return;
    }

    __shared__ uint32_t sh_hist[4096]; // 16,384 B (<= 48 KB!)
    __shared__ int32_t  sh_warp_scan[8];
    __shared__ uint32_t sh_bin;
    __shared__ int32_t  sh_gt;
    __shared__ int32_t  sh_cnt;
    __shared__ int32_t  sh_rem;
    __shared__ int32_t  sh_is_last;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        reinterpret_cast<uint4*>(sh_hist)[tid + i * 256] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const float* srow = scores + static_cast<size_t>(t) * score_stride;
    const int chunk   = (((causal_len + G - 1) / G) + 3) & ~3;
    const int s_beg   = b * chunk;
    const int s_end   = min(causal_len, s_beg + chunk);

    if (s_beg < s_end) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(srow + s_beg) & 15u) == 0u);
        const int len = s_end - s_beg;
        const int n4  = len >> 2;
        if (aligned16) {
            for (int s4 = tid; s4 < n4; s4 += 256) {
                const float4 v = *reinterpret_cast<const float4*>(srow + s_beg + s4 * 4);
                atomicAdd(&sh_hist[float_to_sortable_u32(v.x) >> 20], 1u);
                atomicAdd(&sh_hist[float_to_sortable_u32(v.y) >> 20], 1u);
                atomicAdd(&sh_hist[float_to_sortable_u32(v.z) >> 20], 1u);
                atomicAdd(&sh_hist[float_to_sortable_u32(v.w) >> 20], 1u);
            }
            for (int s = s_beg + (n4 << 2) + tid; s < s_end; s += 256) {
                atomicAdd(&sh_hist[float_to_sortable_u32(srow[s]) >> 20], 1u);
            }
        } else {
            for (int s = s_beg + tid; s < s_end; s += 256) {
                atomicAdd(&sh_hist[float_to_sortable_u32(srow[s]) >> 20], 1u);
            }
        }
    }
    __syncthreads();

    DsaTopkMultiSlot& slot = g_dsa_topk_multi_ws[t];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = tid + i * 256;
        const uint32_t c = sh_hist[idx];
        if (c != 0u) atomicAdd(&slot.hist[idx], c);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&slot.done_p1, 1u);
        sh_is_last = (prev == static_cast<uint32_t>(G - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA: load global 4096-bin histogram via __ldcg (L2-coherent), immediately zero slot.hist for next call!
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx4 = tid + i * 256;
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(slot.hist) + idx4);
        reinterpret_cast<uint4*>(sh_hist)[idx4] = v;
        reinterpret_cast<uint4*>(slot.hist)[idx4] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    dsa_radix_find_bin_desc<4096>(sh_hist, topk, tid, warp, lane, sh_warp_scan, sh_bin, sh_gt, sh_cnt, sh_rem);
    if (tid == 0) {
        slot.bin0      = sh_bin;
        slot.gt0       = sh_gt;
        slot.c0        = sh_cnt;
        slot.rem0      = sh_rem;
        slot.fallback  = (sh_cnt > kDsaTopkMultiMaxC0) ? 1 : 0;
        slot.gt_cursor = 0;
        slot.eq_cursor = 0;
        slot.done_p1   = 0u;
        slot.done_p2   = 0u;
    }
}

template <bool DEV_POS_SKIP_SHORT>
__global__ __launch_bounds__(256)
void dsa_topk_multi_pass2_kernel(
    const float* __restrict__ scores,    // [T, score_stride]
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t* __restrict__ topk_indices,  // [T, topk]
    int T, int kv_len, int score_stride, int topk, int G
) {
    const int b = static_cast<int>(blockIdx.x); // 0..G-1
    const int t = static_cast<int>(blockIdx.y); // 0..T-1
    if (t >= T || b >= G) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int causal_len = DEV_POS_SKIP_SHORT ? (pos_ids[t] + 1) : min(kv_len, pos_ids[t] + 1);
    if (causal_len <= topk) return;

    DsaTopkMultiSlot& slot = g_dsa_topk_multi_ws[t];
    const uint32_t bin0     = __ldcg(&slot.bin0);
    const int32_t  gt0      = __ldcg(&slot.gt0);
    const int32_t  c0       = __ldcg(&slot.c0);
    const int32_t  rem0     = __ldcg(&slot.rem0);
    const int32_t  fallback = __ldcg(&slot.fallback);

    const float* srow = scores + static_cast<size_t>(t) * score_stride;
    int32_t* out_row  = topk_indices + static_cast<size_t>(t) * topk;

    __shared__ uint32_t sh_hist[2048];                   //  8,192 B (aliased with sh_sort[2048] at end!)
    __shared__ uint32_t sh_cand_key[kDsaTopkMultiMaxC0]; // 16,384 B
    __shared__ int32_t  sh_cand_idx[kDsaTopkMultiMaxC0]; // 16,384 B
    __shared__ int32_t  sh_warp_gt[8];
    __shared__ int32_t  sh_warp_eq[8];
    __shared__ int32_t  sh_base_gt;
    __shared__ int32_t  sh_base_eq;
    __shared__ uint32_t sh_bin;
    __shared__ int32_t  sh_gt;
    __shared__ int32_t  sh_cnt;
    __shared__ int32_t  sh_rem;
    __shared__ int32_t  sh_is_last;                      // total ~41,064 B <= 48 KB!

    // Rare fallback when boundary 12-bit bin has > 4096 items (e.g. pathological all-equal scores)
    if (fallback != 0) {
        if (b != 0) return;
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int s = tid; s < causal_len; s += 256) {
            const uint32_t key = float_to_sortable_u32(srow[s]);
            if ((key >> 20) == bin0) atomicAdd(&sh_hist[(key >> 10) & 0x3FFu], 1u);
        }
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem0, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t prefix22 = (bin0 << 10) | sh_bin;
        const int32_t  rem1     = sh_rem;

        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int s = tid; s < causal_len; s += 256) {
            const uint32_t key = float_to_sortable_u32(srow[s]);
            if ((key >> 10) == prefix22) atomicAdd(&sh_hist[key & 0x3FFu], 1u);
        }
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem1, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t thresh = (prefix22 << 10) | sh_bin;
        const int32_t  rem_eq = sh_rem;
        const int32_t  gt_cnt = topk - rem_eq;

        if (tid == 0) { sh_base_gt = 0; sh_base_eq = 0; }
        __syncthreads();
        for (int s0 = 0; s0 < causal_len; s0 += 256) {
            const int s = s0 + tid;
            bool is_gt = false, is_eq = false;
            if (s < causal_len) {
                const uint32_t key = float_to_sortable_u32(srow[s]);
                is_gt = (key > thresh);
                is_eq = (key == thresh);
            }
            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
            const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
            if (lane == 0) { sh_warp_gt[warp] = __popc(m_gt); sh_warp_eq[warp] = __popc(m_eq); }
            __syncthreads();
            if (warp == 0) {
                const int32_t wg = (lane < 8) ? sh_warp_gt[lane] : 0;
                const int32_t we = (lane < 8) ? sh_warp_eq[lane] : 0;
                int32_t sg = wg, se = we;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                    const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                    if (lane >= o) { sg += ug; se += ue; }
                }
                if (lane < 8) { sh_warp_gt[lane] = sg - wg; sh_warp_eq[lane] = se - we; }
            }
            __syncthreads();
            const int32_t bgt = sh_base_gt, beq = sh_base_eq;
            if (is_gt) {
                const int32_t dst = bgt + sh_warp_gt[warp] + l_gt;
                if (dst < gt_cnt) out_row[dst] = s;
            } else if (is_eq) {
                const int32_t ep = beq + sh_warp_eq[warp] + l_eq;
                if (ep < rem_eq) out_row[gt_cnt + ep] = s;
            }
            __syncthreads();
            if (tid == 255) {
                sh_base_gt = bgt + sh_warp_gt[7] + __popc(m_gt);
                sh_base_eq = beq + sh_warp_eq[7] + __popc(m_eq);
            }
            __syncthreads();
        }
        if (topk <= 2048) {
            int32_t* sh_sort = reinterpret_cast<int32_t*>(sh_hist);
            int pow2 = 32;
            while (pow2 < topk) pow2 <<= 1;
            for (int i = tid; i < pow2; i += 256) sh_sort[i] = (i < topk) ? out_row[i] : 0x7fffffff;
            __syncthreads();
            dsa_smem_bitonic_sort_asc(sh_sort, pow2, tid, warp, lane);
            for (int i = tid; i < topk; i += 256) out_row[i] = sh_sort[i];
        }
        return;
    }

    // Normal multi-CTA parallel gather: each CTA scans its [s_beg, s_end) slice in 1,024-float float4 chunks!
    const int chunk = (((causal_len + G - 1) / G) + 3) & ~3;
    const int s_beg = b * chunk;
    const int s_end = min(causal_len, s_beg + chunk);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(srow + s_beg) & 15u) == 0u);

    for (int s0 = s_beg; s0 < s_end; s0 += 1024) {
        const int sb = s0 + tid * 4;
        uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
        uint32_t m_gt = 0u, m_eq = 0u;
        if (aligned16 && sb + 4 <= s_end) {
            const float4 v = *reinterpret_cast<const float4*>(srow + sb);
            k0 = float_to_sortable_u32(v.x);
            k1 = float_to_sortable_u32(v.y);
            k2 = float_to_sortable_u32(v.z);
            k3 = float_to_sortable_u32(v.w);
            const uint32_t b0 = k0 >> 20, b1 = k1 >> 20, b2 = k2 >> 20, b3 = k3 >> 20;
            m_gt = ((b0 > bin0) ? 1u : 0u) | ((b1 > bin0) ? 2u : 0u) |
                   ((b2 > bin0) ? 4u : 0u) | ((b3 > bin0) ? 8u : 0u);
            m_eq = ((b0 == bin0) ? 1u : 0u) | ((b1 == bin0) ? 2u : 0u) |
                   ((b2 == bin0) ? 4u : 0u) | ((b3 == bin0) ? 8u : 0u);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (sb + u < s_end) {
                    const uint32_t ku = float_to_sortable_u32(srow[sb + u]);
                    if (u == 0) k0 = ku; else if (u == 1) k1 = ku; else if (u == 2) k2 = ku; else k3 = ku;
                    const uint32_t bu = ku >> 20;
                    if (bu > bin0) m_gt |= (1u << u);
                    else if (bu == bin0) m_eq |= (1u << u);
                }
            }
        }
        const int32_t my_gt = __popc(m_gt);
        const int32_t my_eq = __popc(m_eq);
        int32_t w_gt = my_gt, w_eq = my_eq;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t ug = __shfl_up_sync(0xffffffffu, w_gt, o);
            const int32_t ue = __shfl_up_sync(0xffffffffu, w_eq, o);
            if (lane >= o) { w_gt += ug; w_eq += ue; }
        }
        if (lane == 31) {
            sh_warp_gt[warp] = w_gt;
            sh_warp_eq[warp] = w_eq;
        }
        __syncthreads();
        if (warp == 0) {
            const int32_t wg = (lane < 8) ? sh_warp_gt[lane] : 0;
            const int32_t we = (lane < 8) ? sh_warp_eq[lane] : 0;
            int32_t sg = wg, se = we;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                if (lane >= o) { sg += ug; se += ue; }
            }
            if (lane < 8) {
                sh_warp_gt[lane] = sg - wg;
                sh_warp_eq[lane] = se - we;
            }
            if (lane == 7) {
                sh_base_gt = (sg > 0) ? atomicAdd(&slot.gt_cursor, sg) : 0;
                sh_base_eq = (se > 0) ? atomicAdd(&slot.eq_cursor, se) : 0;
            }
        }
        __syncthreads();

        if (m_gt | m_eq) {
            int32_t dst_gt = sh_base_gt + sh_warp_gt[warp] + (w_gt - my_gt);
            int32_t dst_eq = sh_base_eq + sh_warp_eq[warp] + (w_eq - my_eq);
            auto emit = [&](int u, uint32_t ku) {
                if (m_gt & (1u << u)) {
                    if (dst_gt < gt0) out_row[dst_gt] = sb + u;
                    ++dst_gt;
                } else if (m_eq & (1u << u)) {
                    if (dst_eq < c0) {
                        slot.cand_key[dst_eq] = ku;
                        slot.cand_idx[dst_eq] = sb + u;
                    }
                    ++dst_eq;
                }
            };
            emit(0, k0); emit(1, k1); emit(2, k2); emit(3, k3);
        }
        if (s0 + 1024 < s_end) __syncthreads();
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&slot.done_p2, 1u);
        sh_is_last = (prev == static_cast<uint32_t>(G - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA: load all c0 candidates from L2-coherent slot.cand_key/idx into SMEM!
    for (int i = tid; i < c0; i += 256) {
        sh_cand_key[i] = __ldcg(&slot.cand_key[i]);
        sh_cand_idx[i] = __ldcg(&slot.cand_idx[i]);
    }
    __syncthreads();

    if (rem0 == c0) {
        for (int i = tid; i < c0; i += 256) out_row[gt0 + i] = sh_cand_idx[i];
    } else {
        // SMEM Pass 1: 10-bit middle radix ((key >> 10) & 0x3FF)
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int i = tid; i < c0; i += 256) atomicAdd(&sh_hist[(sh_cand_key[i] >> 10) & 0x3FFu], 1u);
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem0, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t prefix22 = (bin0 << 10) | sh_bin;
        const int32_t  rem1     = sh_rem;

        // SMEM Pass 2: 10-bit LSB radix (key & 0x3FF)
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int i = tid; i < c0; i += 256) {
            const uint32_t k = sh_cand_key[i];
            if ((k >> 10) == prefix22) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
        }
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem1, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t thresh        = (prefix22 << 10) | sh_bin;
        const int32_t  eq_thresh_cnt = sh_cnt;
        const int32_t  rem_eq        = sh_rem;
        const int32_t  gt1           = rem0 - rem_eq;

        // Exact smallest-index tie-break when exact FP32 duplicates cross the Top-K boundary!
        int32_t idx_thresh = 0x7fffffff;
        if (eq_thresh_cnt > rem_eq) {
            // 3-pass ascending radix select on distinct non-negative 31-bit idx (11 + 10 + 10 bits)
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_hist[tid + i * 256] = 0u;
            __syncthreads();
            for (int i = tid; i < c0; i += 256) {
                if (sh_cand_key[i] == thresh) atomicAdd(&sh_hist[(static_cast<uint32_t>(sh_cand_idx[i]) >> 20) & 0x7FFu], 1u);
            }
            __syncthreads();
            dsa_radix_find_bin_asc<2048>(sh_hist, rem_eq, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
            const uint32_t ip11 = sh_bin;
            const int32_t  ir1  = sh_rem;

            #pragma unroll
            for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
            __syncthreads();
            for (int i = tid; i < c0; i += 256) {
                const uint32_t u = static_cast<uint32_t>(sh_cand_idx[i]);
                if (sh_cand_key[i] == thresh && (u >> 20) == ip11) atomicAdd(&sh_hist[(u >> 10) & 0x3FFu], 1u);
            }
            __syncthreads();
            dsa_radix_find_bin_asc<1024>(sh_hist, ir1, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
            const uint32_t ip21 = (ip11 << 10) | sh_bin;
            const int32_t  ir2  = sh_rem;

            #pragma unroll
            for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
            __syncthreads();
            for (int i = tid; i < c0; i += 256) {
                const uint32_t u = static_cast<uint32_t>(sh_cand_idx[i]);
                if (sh_cand_key[i] == thresh && (u >> 10) == ip21) atomicAdd(&sh_hist[u & 0x3FFu], 1u);
            }
            __syncthreads();
            dsa_radix_find_bin_asc<1024>(sh_hist, ir2, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
            idx_thresh = static_cast<int32_t>((ip21 << 10) | sh_bin);
        }

        if (tid == 0) { sh_base_gt = 0; sh_base_eq = 0; }
        __syncthreads();

        for (int i0 = 0; i0 < c0; i0 += 256) {
            const int i = i0 + tid;
            bool is_gt = false, is_eq = false;
            int32_t orig_s = 0;
            if (i < c0) {
                const uint32_t k = sh_cand_key[i];
                orig_s = sh_cand_idx[i];
                is_gt  = (k > thresh);
                is_eq  = (k == thresh) && (orig_s <= idx_thresh);
            }
            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
            const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
            if (lane == 0) { sh_warp_gt[warp] = __popc(m_gt); sh_warp_eq[warp] = __popc(m_eq); }
            __syncthreads();
            if (warp == 0) {
                const int32_t wg = (lane < 8) ? sh_warp_gt[lane] : 0;
                const int32_t we = (lane < 8) ? sh_warp_eq[lane] : 0;
                int32_t sg = wg, se = we;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, sg, o);
                    const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                    if (lane >= o) { sg += ug; se += ue; }
                }
                if (lane < 8) { sh_warp_gt[lane] = sg - wg; sh_warp_eq[lane] = se - we; }
            }
            __syncthreads();
            const int32_t bgt = sh_base_gt, beq = sh_base_eq;
            if (is_gt) {
                const int32_t dst = bgt + sh_warp_gt[warp] + l_gt;
                if (dst < gt1) out_row[gt0 + dst] = orig_s;
            } else if (is_eq) {
                const int32_t ep = beq + sh_warp_eq[warp] + l_eq;
                if (ep < rem_eq) out_row[gt0 + gt1 + ep] = orig_s;
            }
            __syncthreads();
            if (tid == 255) {
                sh_base_gt = bgt + sh_warp_gt[7] + __popc(m_gt);
                sh_base_eq = beq + sh_warp_eq[7] + __popc(m_eq);
            }
            __syncthreads();
        }
    }

    // Deterministic ascending SMEM warp-shuffle bitonic sort of out_row[0..topk-1] (guarantees diff_bits=0 across CUDA Graph runs
    // AND page-ordered KV locality in downstream `nope_mqa`!). Reuses sh_hist[2048] (ZERO extra SMEM!).
    if (topk <= 2048) {
        __syncthreads();
        __threadfence();
        int32_t* sh_sort = reinterpret_cast<int32_t*>(sh_hist);
        int pow2 = 32;
        while (pow2 < topk) pow2 <<= 1;
        for (int i = tid; i < pow2; i += 256) {
            sh_sort[i] = (i < topk) ? __ldcg(out_row + i) : 0x7fffffff;
        }
        __syncthreads();

        dsa_smem_bitonic_sort_asc(sh_sort, pow2, tid, warp, lane);
        for (int i = tid; i < topk; i += 256) {
            out_row[i] = sh_sort[i];
        }
    }

    if (tid == 0) {
        slot.gt_cursor = 0;
        slot.eq_cursor = 0;
        slot.done_p2   = 0u;
    }
}

inline int choose_dsa_topk_multi_ctas(int T, int max_len) {
    if (T <= 1) return (max_len >= 16384) ? 64 : 32;
    if (T <= 4) return 32;
    if (T <= 16) return 16;
    return 4;
}

inline void dsa_topk_select(
    const float* scores, const int32_t* pos_ids, int32_t* topk_indices,
    int T, int kv_len, int score_stride, int topk = 2048,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    if (kv_len <= topk) {
        dsa_identity_topk_kernel<<<T, 256, 0, stream>>>(pos_ids, topk_indices, T, kv_len, topk);
        return;
    }
    if (T <= kDsaTopkMultiMaxT && topk <= 2048 && kv_len > 4096) {
        const int G = choose_dsa_topk_multi_ctas(T, kv_len);
        dim3 grid(G, T);
        dsa_topk_multi_pass1_kernel<false><<<grid, 256, 0, stream>>>(
            scores, pos_ids, topk_indices, T, kv_len, score_stride, topk, G);
        dsa_topk_multi_pass2_kernel<false><<<grid, 256, 0, stream>>>(
            scores, pos_ids, topk_indices, T, kv_len, score_stride, topk, G);
        return;
    }
    dsa_topk_select_fast_vec_kernel<false><<<T, 256, 0, stream>>>(
        scores, pos_ids, topk_indices, T, kv_len, score_stride, topk);
}

// CUDA-Graph-safe device-pos fast radix Top-K (returns immediately for tokens with `pos_ids[t] + 1 <= topk`)
inline void dsa_topk_select_dev_pos(
    const float* scores, const int32_t* pos_ids, int32_t* topk_indices,
    int T, int score_stride, int topk = 2048,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    if (T <= kDsaTopkMultiMaxT && topk <= 2048 && score_stride > 4096) {
        const int G = choose_dsa_topk_multi_ctas(T, score_stride);
        dim3 grid(G, T);
        dsa_topk_multi_pass1_kernel<true><<<grid, 256, 0, stream>>>(
            scores, pos_ids, topk_indices, T, score_stride, score_stride, topk, G);
        dsa_topk_multi_pass2_kernel<true><<<grid, 256, 0, stream>>>(
            scores, pos_ids, topk_indices, T, score_stride, score_stride, topk, G);
        return;
    }
    dsa_topk_select_fast_vec_kernel<true><<<T, 256, 0, stream>>>(
        scores, pos_ids, topk_indices, T, score_stride, score_stride, topk);
}

// Fused FP8 DSA Score + Top-K Host Wrapper with `kv_len <= topk` Short-Context Bypass:
// When `kv_len <= topk`, skips FP8 scoring and radix selection completely, emitting exact identity indices `0..pos_q`!
template <typename QIdxT = __half, typename WIdxT = __half>
inline void dsa_indexer_score_and_topk_fp8(
    const QIdxT* q_idx, const WIdxT* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table, const int32_t* pos_ids,
    float* scores, int32_t* topk_indices,
    int T, int kv_len, int score_stride, int topk = 2048,
    float weight_scale = 0.04419417382415922f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    if (kv_len <= topk) {
        dsa_identity_topk_kernel<<<T, 256, 0, stream>>>(pos_ids, topk_indices, T, kv_len, topk);
        return;
    }
    dsa_indexer_score_fp8<QIdxT, WIdxT>(
        q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table, pos_ids,
        scores, T, kv_len, score_stride, weight_scale, /*topk_bypass=*/0, stream);
    dsa_topk_select(scores, pos_ids, topk_indices, T, kv_len, score_stride, topk, stream);
}

// 5d) NoPE MQA Paged KV Scatter (Hkv=1, D=256, PAGE_SIZE=512): writes FP16 and/or per-token symmetric K8V8!
template <typename InT>
__global__ __launch_bounds__(256)
void nope_mqa_kv_scatter_kernel(
    const InT* __restrict__ K_in,          // [T, 256]
    const InT* __restrict__ V_in,          // [T, 256]
    __half* __restrict__ K_pages_f16,      // optional [num_pages, 512, 256]
    __half* __restrict__ V_pages_f16,      // optional [num_pages, 512, 256]
    int8_t* __restrict__ K_pages_i8,       // optional [num_pages, 512, 256]
    int8_t* __restrict__ V_pages_i8,       // optional [num_pages, 512, 256]
    float* __restrict__ K_scales,          // optional [num_pages, 512]
    float* __restrict__ V_scales,          // optional [num_pages, 512]
    const int32_t* __restrict__ page_table,// [max_pages]
    const int32_t* __restrict__ pos_ids,   // [T]
    int T
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    if (t >= T) return;

    const int pos     = pos_ids[t];
    const int page_id = page_table[pos >> 9];
    const int slot    = pos & 511;
    const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
    const size_t dst_off = tok_idx * 256 + tid;

    const float kf = to_f32(K_in[static_cast<size_t>(t) * 256 + tid]);
    const float vf = to_f32(V_in[static_cast<size_t>(t) * 256 + tid]);

    if (K_pages_f16 != nullptr) K_pages_f16[dst_off] = __float2half_rn(kf);
    if (V_pages_f16 != nullptr) V_pages_f16[dst_off] = __float2half_rn(vf);

    if (K_pages_i8 != nullptr) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ float sh_km[8];
        __shared__ float sh_vm[8];

        float km = fabsf(kf);
        float vm = fabsf(vf);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
            vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
        }
        if (lane == 0) { sh_km[warp] = km; sh_vm[warp] = vm; }
        __syncthreads();
        if (warp == 0) {
            float kmax = (lane < 8) ? sh_km[lane] : 0.0f;
            float vmax = (lane < 8) ? sh_vm[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                kmax = fmaxf(kmax, __shfl_down_sync(0xffffffffu, kmax, o));
                vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, o));
            }
            if (lane == 0) {
                const float ksc = fmaxf(kmax * (1.0f / 127.0f), 1e-12f);
                const float vsc = fmaxf(vmax * (1.0f / 127.0f), 1e-12f);
                K_scales[tok_idx] = ksc;
                V_scales[tok_idx] = vsc;
                sh_km[0] = 1.0f / ksc;
                sh_vm[0] = 1.0f / vsc;
            }
        }
        __syncthreads();
        const int kq = max(-127, min(127, __float2int_rn(kf * sh_km[0])));
        const int vq = max(-127, min(127, __float2int_rn(vf * sh_vm[0])));
        K_pages_i8[dst_off] = static_cast<int8_t>(kq);
        V_pages_i8[dst_off] = static_cast<int8_t>(vq);
    }
}

template <typename InT = __half>
inline void nope_mqa_kv_scatter(
    const InT* K_in, const InT* V_in,
    __half* K_pages_f16, __half* V_pages_f16,
    int8_t* K_pages_i8, int8_t* V_pages_i8,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream = nullptr
) {
    nope_mqa_kv_scatter_kernel<InT><<<T, 256, 0, stream>>>(
        K_in, V_in, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8, K_scales, V_scales, page_table, pos_ids, T);
}

// 5e) NoPE Sparse MQA Decode (`T=1..16`, `16Q/1KV, HD=256`):
//     Split-KV FlashDecode staging BK=8 FP32 KV tokens in 16 KB SMEM shared across ALL 16 Q heads!
//     Supports dense (`sparse_indices == nullptr` or `causal_len <= topk`) AND DSA sparse, FP16 & K8V8!
static constexpr int kNopeMqaDecodeSplits = 32;

struct NopeMqaDecodeScratch {
    float* part_m; // [T, 16, S_SPLITS]
    float* part_l; // [T, 16, S_SPLITS]
    float* part_o; // [T, 16, S_SPLITS, 256]
};

inline size_t nope_mqa_decode_scratch_bytes(int T, int Hq = 16, int D = 256, int n_splits = kNopeMqaDecodeSplits) {
    const size_t elems = static_cast<size_t>(T) * Hq * n_splits * (2 + D);
    return (elems * sizeof(float) + 255) & ~size_t(255);
}

inline NopeMqaDecodeScratch nope_mqa_bind_decode_scratch(void* ptr, int T, int Hq = 16, int D = 256, int n_splits = kNopeMqaDecodeSplits) {
    float* cur = reinterpret_cast<float*>(ptr);
    NopeMqaDecodeScratch sc{};
    sc.part_m = cur; cur += static_cast<size_t>(T) * Hq * n_splits;
    sc.part_l = cur; cur += static_cast<size_t>(T) * Hq * n_splits;
    sc.part_o = cur;
    return sc;
}

template <bool USE_K8V8, typename QInT>
__global__ __launch_bounds__(512)
void nope_mqa_decode_split_kernel(
    const QInT* __restrict__ Q,             // [T, 16, 256]
    const __half* __restrict__ K_pages_f16, // [P, 512, 256] (when !USE_K8V8)
    const __half* __restrict__ V_pages_f16, // [P, 512, 256]
    const int8_t* __restrict__ K_pages_i8,  // [P, 512, 256] (when USE_K8V8)
    const int8_t* __restrict__ V_pages_i8,  // [P, 512, 256]
    const float* __restrict__ K_scales,     // [P, 512]
    const float* __restrict__ V_scales,     // [P, 512]
    const int32_t* __restrict__ page_table, // [max_pages]
    const int32_t* __restrict__ pos_ids,    // [T]
    const int32_t* __restrict__ sparse_idx, // optional [T, topk]
    int topk, int n_splits,
    float* __restrict__ part_m,             // [T, 16, n_splits]
    float* __restrict__ part_l,             // [T, 16, n_splits]
    float* __restrict__ part_o,             // [T, 16, n_splits, 256]
    int T, float scale
) {
    constexpr int HQ = 16;
    constexpr int D  = 256;
    constexpr int BK = 8;

    const int sp   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    if (t >= T || sp >= n_splits) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int hq   = tid >> 5;                      // 0..15 (1 warp per Q head!)
    const int lane = tid & 31;                      // 0..31 (8 dims/lane)

    const int causal_len = pos_ids[t] + 1;
    const bool use_sparse = (sparse_idx != nullptr) && (causal_len > topk);
    const int total_items = use_sparse ? topk : causal_len;

    const int chunk = (total_items + n_splits - 1) / n_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);

    const QInT* qptr = Q + (static_cast<size_t>(t) * HQ + hq) * D + lane * 8;
    const float4 q_lo = make_float4(
        to_f32(qptr[0]) * scale, to_f32(qptr[1]) * scale,
        to_f32(qptr[2]) * scale, to_f32(qptr[3]) * scale);
    const float4 q_hi = make_float4(
        to_f32(qptr[4]) * scale, to_f32(qptr[5]) * scale,
        to_f32(qptr[6]) * scale, to_f32(qptr[7]) * scale);

    float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float sh_K[BK][D];  // 8,192 B
    __shared__ float sh_V[BK][D];  // 8,192 B (total 16.4 KB SMEM!)
    __shared__ int32_t sh_valid[BK];

    const int32_t* srow = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;

    for (int base = beg; base < end; base += BK) {
        const int n_cur = min(BK, end - base);
        if (tid < BK) {
            int32_t pos = -1;
            if (tid < n_cur) {
                pos = use_sparse ? srow[base + tid] : (base + tid);
                if (pos < 0 || pos >= causal_len) pos = -1;
            }
            sh_valid[tid] = pos;
        }
        __syncthreads();

        // Cooperatively load BK=8 KV tokens into FP32 SMEM (512 threads x 4 elems = 2048 elems!)
        const int k_j = tid >> 6;          // 0..7
        const int d0  = (tid & 63) * 4;    // 0, 4, ..., 252
        const int pos = sh_valid[k_j];
        if (pos >= 0) {
            const int page_id = __ldg(page_table + (pos >> 9));
            const int slot    = pos & 511;
            const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
            const size_t off     = tok_idx * D + d0;
            if constexpr (!USE_K8V8) {
                const uint2 kr = *reinterpret_cast<const uint2*>(K_pages_f16 + off);
                const uint2 vr = *reinterpret_cast<const uint2*>(V_pages_f16 + off);
                const __half2* kh = reinterpret_cast<const __half2*>(&kr);
                const __half2* vh = reinterpret_cast<const __half2*>(&vr);
                const float2 k0 = __half22float2(kh[0]), k1 = __half22float2(kh[1]);
                const float2 v0 = __half22float2(vh[0]), v1 = __half22float2(vh[1]);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0]) = make_float4(k0.x, k0.y, k1.x, k1.y);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0]) = make_float4(v0.x, v0.y, v1.x, v1.y);
            } else {
                const float ksc = __ldg(K_scales + tok_idx);
                const float vsc = __ldg(V_scales + tok_idx);
                const char4 kr = *reinterpret_cast<const char4*>(K_pages_i8 + off);
                const char4 vr = *reinterpret_cast<const char4*>(V_pages_i8 + off);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0]) =
                    make_float4(kr.x * ksc, kr.y * ksc, kr.z * ksc, kr.w * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0]) =
                    make_float4(vr.x * vsc, vr.y * vsc, vr.z * vsc, vr.w * vsc);
            }
        }
        __syncthreads();

        // Each warp hq attends to all valid tokens in the tile
        #pragma unroll
        for (int j = 0; j < BK; ++j) {
            if (sh_valid[j] < 0) continue;
            const float4 k_lo = *reinterpret_cast<const float4*>(&sh_K[j][lane * 8 + 0]);
            const float4 k_hi = *reinterpret_cast<const float4*>(&sh_K[j][lane * 8 + 4]);
            float dot = fmaf(q_lo.x, k_lo.x, fmaf(q_lo.y, k_lo.y, fmaf(q_lo.z, k_lo.z, q_lo.w * k_lo.w)));
            dot = fmaf(q_hi.x, k_hi.x, fmaf(q_hi.y, k_hi.y, fmaf(q_hi.z, k_hi.z, fmaf(q_hi.w, k_hi.w, dot))));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

            const float m_new = fmaxf(m_i, dot);
            const float alpha = expf(m_i - m_new);
            const float w     = expf(dot - m_new);
            l_i = fmaf(l_i, alpha, w);
            m_i = m_new;

            const float4 v_lo = *reinterpret_cast<const float4*>(&sh_V[j][lane * 8 + 0]);
            const float4 v_hi = *reinterpret_cast<const float4*>(&sh_V[j][lane * 8 + 4]);
            o_lo.x = fmaf(o_lo.x, alpha, w * v_lo.x);
            o_lo.y = fmaf(o_lo.y, alpha, w * v_lo.y);
            o_lo.z = fmaf(o_lo.z, alpha, w * v_lo.z);
            o_lo.w = fmaf(o_lo.w, alpha, w * v_lo.w);
            o_hi.x = fmaf(o_hi.x, alpha, w * v_hi.x);
            o_hi.y = fmaf(o_hi.y, alpha, w * v_hi.y);
            o_hi.z = fmaf(o_hi.z, alpha, w * v_hi.z);
            o_hi.w = fmaf(o_hi.w, alpha, w * v_hi.w);
        }
        __syncthreads();
    }

    const size_t sp_idx = (static_cast<size_t>(t) * HQ + hq) * n_splits + sp;
    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    *reinterpret_cast<float4*>(op + 0) = o_lo;
    *reinterpret_cast<float4*>(op + 4) = o_hi;
}

template <typename OutT>
__global__ __launch_bounds__(256)
void nope_mqa_decode_combine_kernel(
    const float* __restrict__ part_m, // [T, 16, n_splits]
    const float* __restrict__ part_l, // [T, 16, n_splits]
    const float* __restrict__ part_o, // [T, 16, n_splits, 256]
    OutT* __restrict__ out,           // [T, 16, 256]
    int T, int Hq, int n_splits
) {
    const int hq  = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(threadIdx.x); // 0..255
    if (t >= T || hq >= Hq) return;

    const size_t base = (static_cast<size_t>(t) * Hq + hq) * n_splits;

    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) m_max = fmaxf(m_max, part_m[base + s]);
    }

    float l_tot = 0.0f;
    float o_acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float a = expf(part_m[base + s] - m_max);
            l_tot = fmaf(a, ls, l_tot);
            o_acc = fmaf(a, part_o[(base + s) * 256 + d], o_acc);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[(static_cast<size_t>(t) * Hq + hq) * 256 + d] = from_f32<OutT>(o_acc * inv_l);
}

template <bool USE_K8V8 = false, typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode(
    const QInT* Q,
    const __half* K_pages_f16, const __half* V_pages_f16,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f, // 256^-0.5
    cudaStream_t stream = nullptr
) {
    const NopeMqaDecodeScratch sc = nope_mqa_bind_decode_scratch(scratch, T, 16, 256, n_splits);
    dim3 g_sp(n_splits, T);
    nope_mqa_decode_split_kernel<USE_K8V8, QInT><<<g_sp, 512, 0, stream>>>(
        Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, n_splits,
        sc.part_m, sc.part_l, sc.part_o, T, scale);
    dim3 g_cb(16, T);
    nope_mqa_decode_combine_kernel<OutT><<<g_cb, 256, 0, stream>>>(
        sc.part_m, sc.part_l, sc.part_o, out, T, 16, n_splits);
}

// 5f) NoPE Sparse MQA Prefill (`T > 16`, `16Q/1KV, HD=256`):
//     Blackwell native `mma.sync.aligned.m16n8k16` FlashAttention!
//     M = 16 Q heads of token `t` share 100% identical KV tiles & sparse_indices[t, :]!
//     Static SMEM = 27.1 KB (<= 48 KB!), 4 warps (128 threads), 0B spills!
template <bool USE_K8V8, typename QInT, typename OutT>
__global__ __launch_bounds__(128)
void nope_mqa_prefill_tc_kernel(
    const QInT* __restrict__ Q,             // [T, 16, 256]
    const __half* __restrict__ K_pages_f16, // [P, 512, 256]
    const __half* __restrict__ V_pages_f16, // [P, 512, 256]
    const int8_t* __restrict__ K_pages_i8,  // [P, 512, 256]
    const int8_t* __restrict__ V_pages_i8,  // [P, 512, 256]
    const float* __restrict__ K_scales,     // [P, 512]
    const float* __restrict__ V_scales,     // [P, 512]
    const int32_t* __restrict__ page_table, // [max_pages]
    const int32_t* __restrict__ pos_ids,    // [T]
    const int32_t* __restrict__ sparse_idx, // optional [T, topk]
    int topk,
    OutT* __restrict__ out,                 // [T, 16, 256]
    int T, float scale
) {
    constexpr int HQ    = 16;
    constexpr int D     = 256;
    constexpr int BK    = 16;
    constexpr int D_PAD = 264; // bank-conflict-free stride

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    const int causal_len  = pos_ids[t] + 1;
    const bool use_sparse = (sparse_idx != nullptr) && (causal_len > topk);
    const int total_items = use_sparse ? topk : causal_len;
    const int32_t* srow   = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;

    __shared__ __half sh_Q[HQ][D_PAD];   //  8,448 B
    __shared__ __half sh_K[BK][D_PAD];   //  8,448 B
    __shared__ __half sh_V[BK][D_PAD];   //  8,448 B
    __shared__ float  sh_S[2][HQ][BK];   //  2,048 B (split-K partial across 2 warp pairs)
    __shared__ __half sh_P[HQ][BK];      //    512 B
    __shared__ float  sh_m[HQ];          //     64 B
    __shared__ float  sh_l[HQ];          //     64 B
    __shared__ float  sh_alpha[HQ];      //     64 B
    __shared__ int32_t sh_valid[BK];     //     64 B (total ~28.2 KB SMEM!)

    // Load Q[t, 0..15, 0..255] pre-scaled by `scale` into sh_Q
    const QInT* q_tok = Q + static_cast<size_t>(t) * HQ * D;
    for (int idx = tid; idx < HQ * D; idx += 128) {
        const int r = idx >> 8;
        const int c = idx & 255;
        sh_Q[r][c] = __float2half_rn(to_f32(q_tok[idx]) * scale);
    }
    if (tid < HQ) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    // Each of 4 warps owns 64 output dims = 8 n8 tiles (o[8][4] = 32 FP32 regs!)
    float o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    for (int base = 0; base < total_items; base += BK) {
        const int n_cur = min(BK, total_items - base);
        if (tid < BK) {
            int32_t pos = -1;
            if (tid < n_cur) {
                pos = use_sparse ? srow[base + tid] : (base + tid);
                if (pos < 0 || pos >= causal_len) pos = -1;
            }
            sh_valid[tid] = pos;
        }
        __syncthreads();

        // Cooperatively load BK=16 K and V tokens into sh_K and sh_V (4096 elems / 128 threads = 32/thread)
        for (int idx4 = tid; idx4 < (BK * D) / 4; idx4 += 128) {
            const int j  = (idx4 * 4) >> 8;
            const int d0 = (idx4 * 4) & 255;
            const int pos = sh_valid[j];
            if (pos >= 0) {
                const int page_id = __ldg(page_table + (pos >> 9));
                const int slot    = pos & 511;
                const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
                const size_t off     = tok_idx * D + d0;
                if constexpr (!USE_K8V8) {
                    *reinterpret_cast<uint2*>(&sh_K[j][d0]) = *reinterpret_cast<const uint2*>(K_pages_f16 + off);
                    *reinterpret_cast<uint2*>(&sh_V[j][d0]) = *reinterpret_cast<const uint2*>(V_pages_f16 + off);
                } else {
                    const float ksc = __ldg(K_scales + tok_idx);
                    const float vsc = __ldg(V_scales + tok_idx);
                    const char4 kr = *reinterpret_cast<const char4*>(K_pages_i8 + off);
                    const char4 vr = *reinterpret_cast<const char4*>(V_pages_i8 + off);
                    sh_K[j][d0 + 0] = __float2half_rn(kr.x * ksc);
                    sh_K[j][d0 + 1] = __float2half_rn(kr.y * ksc);
                    sh_K[j][d0 + 2] = __float2half_rn(kr.z * ksc);
                    sh_K[j][d0 + 3] = __float2half_rn(kr.w * ksc);
                    sh_V[j][d0 + 0] = __float2half_rn(vr.x * vsc);
                    sh_V[j][d0 + 1] = __float2half_rn(vr.y * vsc);
                    sh_V[j][d0 + 2] = __float2half_rn(vr.z * vsc);
                    sh_V[j][d0 + 3] = __float2half_rn(vr.w * vsc);
                }
            } else {
                *reinterpret_cast<uint2*>(&sh_K[j][d0]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sh_V[j][d0]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // 1) Q[16, 256] @ K[16, 256]^T using 4 warps:
        //    warp 0: N=0..7,  K=0..127   | warp 1: N=0..7,  K=128..255
        //    warp 2: N=8..15, K=0..127   | warp 3: N=8..15, K=128..255
        {
            const int n_off = (warp >> 1) * 8;
            const int k_beg = (warp & 1) * 128;
            const int sk    = warp & 1;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                const int kc = k_beg + ks;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_Q[g][kc + tr * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_Q[g + 8][kc + tr * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_Q[g][kc + 8 + tr * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_Q[g + 8][kc + 8 + tr * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_K[n_off + g][kc + tr * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_K[n_off + g][kc + 8 + tr * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            sh_S[sk][g][n_off + tr * 2 + 0]     = s0;
            sh_S[sk][g][n_off + tr * 2 + 1]     = s1;
            sh_S[sk][g + 8][n_off + tr * 2 + 0] = s2;
            sh_S[sk][g + 8][n_off + tr * 2 + 1] = s3;
        }
        __syncthreads();

        // 2) Online Softmax for all 16 Q heads (16 rows x 16 cols -> threads 0..15, 1 thread per head!)
        if (tid < HQ) {
            const int row = tid;
            float m_old = sh_m[row];
            float m_new = m_old;
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (sh_valid[j] >= 0) {
                    const float sv = sh_S[0][row][j] + sh_S[1][row][j];
                    sh_S[0][row][j] = sv;
                    m_new = fmaxf(m_new, sv);
                }
            }
            const float alpha = expf(m_old - m_new);
            float l_new = sh_l[row] * alpha;
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                float p = 0.0f;
                if (sh_valid[j] >= 0) {
                    p = expf(sh_S[0][row][j] - m_new);
                    l_new += p;
                }
                sh_P[row][j] = __float2half_rn(p);
            }
            sh_m[row]     = m_new;
            sh_l[row]     = l_new;
            sh_alpha[row] = alpha;
        }
        __syncthreads();

        // 3) Rescale O accumulator & compute P[16, 16] @ V[16, 256] via m16n8k16!
        const float ag0 = sh_alpha[g];
        const float ag1 = sh_alpha[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_P[g][tr * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_P[g + 8][tr * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_P[g][8 + tr * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_P[g + 8][8 + tr * 2]);

        const int w_d0 = warp * 64;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o[nt][0] *= ag0;
            o[nt][1] *= ag0;
            o[nt][2] *= ag1;
            o[nt][3] *= ag1;
            const int d_col = w_d0 + nt * 8 + g;
            const uint32_t vb0 = pack_half2_u32(sh_V[tr * 2][d_col], sh_V[tr * 2 + 1][d_col]);
            const uint32_t vb1 = pack_half2_u32(sh_V[8 + tr * 2][d_col], sh_V[8 + tr * 2 + 1][d_col]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));
        }
        __syncthreads();
    }

    // 4) Final normalize by 1/l and store OutT[t, 16, 256]
    const float inv_l0 = (sh_l[g] > 0.0f)     ? (1.0f / sh_l[g])     : 0.0f;
    const float inv_l1 = (sh_l[g + 8] > 0.0f) ? (1.0f / sh_l[g + 8]) : 0.0f;
    OutT* o_tok = out + static_cast<size_t>(t) * HQ * D;
    const int w_d0 = warp * 64;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = w_d0 + nt * 8 + tr * 2;
        o_tok[g * D + c0 + 0]       = from_f32<OutT>(o[nt][0] * inv_l0);
        o_tok[g * D + c0 + 1]       = from_f32<OutT>(o[nt][1] * inv_l0);
        o_tok[(g + 8) * D + c0 + 0] = from_f32<OutT>(o[nt][2] * inv_l1);
        o_tok[(g + 8) * D + c0 + 1] = from_f32<OutT>(o[nt][3] * inv_l1);
    }
}

template <bool USE_K8V8 = false, typename QInT = __half, typename OutT = __half>
inline void nope_mqa_prefill(
    const QInT* Q,
    const __half* K_pages_f16, const __half* V_pages_f16,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk,
    OutT* out,
    int T,
    float scale = 0.0625f, // 256^-0.5
    cudaStream_t stream = nullptr
) {
    nope_mqa_prefill_tc_kernel<USE_K8V8, QInT, OutT><<<T, 128, 0, stream>>>(
        Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, out, T, scale);
}

// 5g) Wave N2 Lever #9a: K4V4 Paged KV Scatter + Blackwell Tensor-Core Prefill (`nope_mqa_prefill_k4v4`)
//     Symmetric signed INT4 [-7..+7] (+8 offset), packed 2-per-byte -> 128 B/tok for D=256.
//     Matches runner's `K_pages_u4` / `V_pages_u4` layout bit-for-bit, supports arbitrary `1 <= Hq <= 16`!
//     Static SMEM = 28.2 KB (<= 48 KB), 128 threads, 0B spills!
template <typename InT>
__global__ __launch_bounds__(128, 4)
void nope_mqa_kv_scatter_k4v4_kernel(
    const InT* __restrict__ K_in,          // [T, 256]
    const InT* __restrict__ V_in,          // [T, 256]
    uint8_t* __restrict__ K_pages_u4,      // [num_pages, 512, 128]
    uint8_t* __restrict__ V_pages_u4,      // [num_pages, 512, 128]
    float* __restrict__ K_scales,          // [num_pages, 512]
    float* __restrict__ V_scales,          // [num_pages, 512]
    const int32_t* __restrict__ page_table,// [max_pages]
    const int32_t* __restrict__ pos_ids,   // [T]
    int T
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..127 (pair 2*tid, 2*tid+1)
    if (t >= T) return;

    const int pos        = pos_ids[t];
    const int page_id    = page_table[pos >> 9];
    const int slot       = pos & 511;
    const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;

    const size_t src_off = static_cast<size_t>(t) * 256 + tid * 2;
    const float k0 = to_f32(K_in[src_off + 0]);
    const float k1 = to_f32(K_in[src_off + 1]);
    const float v0 = to_f32(V_in[src_off + 0]);
    const float v1 = to_f32(V_in[src_off + 1]);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh_km[4];
    __shared__ float sh_vm[4];

    float km = fmaxf(fabsf(k0), fabsf(k1));
    float vm = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
        vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
    }
    if (lane == 0) { sh_km[warp] = km; sh_vm[warp] = vm; }
    __syncthreads();
    if (warp == 0) {
        float kmax = (lane < 4) ? sh_km[lane] : 0.0f;
        float vmax = (lane < 4) ? sh_vm[lane] : 0.0f;
        kmax = fmaxf(kmax, __shfl_down_sync(0xffffffffu, kmax, 2));
        kmax = fmaxf(kmax, __shfl_down_sync(0xffffffffu, kmax, 1));
        vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, 2));
        vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, 1));
        if (lane == 0) {
            const float ksc = fmaxf(kmax * (1.0f / 7.0f), 1e-12f);
            const float vsc = fmaxf(vmax * (1.0f / 7.0f), 1e-12f);
            K_scales[tok_idx] = ksc;
            V_scales[tok_idx] = vsc;
            sh_km[0] = 1.0f / ksc;
            sh_vm[0] = 1.0f / vsc;
        }
    }
    __syncthreads();

    const int qk0 = max(-7, min(7, __float2int_rn(k0 * sh_km[0]))) + 8;
    const int qk1 = max(-7, min(7, __float2int_rn(k1 * sh_km[0]))) + 8;
    const int qv0 = max(-7, min(7, __float2int_rn(v0 * sh_vm[0]))) + 8;
    const int qv1 = max(-7, min(7, __float2int_rn(v1 * sh_vm[0]))) + 8;
    K_pages_u4[tok_idx * 128 + tid] = static_cast<uint8_t>((qk0 & 0xF) | ((qk1 & 0xF) << 4));
    V_pages_u4[tok_idx * 128 + tid] = static_cast<uint8_t>((qv0 & 0xF) | ((qv1 & 0xF) << 4));
}

template <typename InT = __half>
inline void nope_mqa_kv_scatter_k4v4(
    const InT* K_in, const InT* V_in,
    uint8_t* K_pages_u4, uint8_t* V_pages_u4,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    nope_mqa_kv_scatter_k4v4_kernel<InT><<<T, 128, 0, stream>>>(
        K_in, V_in, K_pages_u4, V_pages_u4, K_scales, V_scales, page_table, pos_ids, T);
}

template <typename QInT, typename OutT>
__global__ __launch_bounds__(128)
void nope_mqa_prefill_k4v4_tc_kernel(
    const QInT* __restrict__ Q,             // [T, Hq, 256]
    const uint8_t* __restrict__ K_pages_u4, // [P, 512, 128]
    const uint8_t* __restrict__ V_pages_u4, // [P, 512, 128]
    const float* __restrict__ K_scales,     // [P, 512]
    const float* __restrict__ V_scales,     // [P, 512]
    const int32_t* __restrict__ page_table, // [max_pages]
    const int32_t* __restrict__ pos_ids,    // [T]
    const int32_t* __restrict__ sparse_idx, // optional [T, topk]
    int topk,
    OutT* __restrict__ out,                 // [T, Hq, 256]
    int T, int Hq, float scale
) {
    constexpr int HQ_MAX = 16;
    constexpr int D      = 256;
    constexpr int BK     = 16;
    constexpr int D_PAD  = 264;

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    const int causal_len  = pos_ids[t] + 1;
    const bool use_sparse = (sparse_idx != nullptr) && (causal_len > topk);
    const int total_items = use_sparse ? topk : causal_len;
    const int32_t* srow   = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;

    __shared__ __half sh_Q[HQ_MAX][D_PAD]; //  8,448 B
    __shared__ __half sh_K[BK][D_PAD];     //  8,448 B
    __shared__ __half sh_V[BK][D_PAD];     //  8,448 B
    __shared__ float  sh_S[2][HQ_MAX][BK]; //  2,048 B
    __shared__ __half sh_P[HQ_MAX][BK];    //    512 B
    __shared__ float  sh_m[HQ_MAX];        //     64 B
    __shared__ float  sh_l[HQ_MAX];        //     64 B
    __shared__ float  sh_alpha[HQ_MAX];    //     64 B
    __shared__ int32_t sh_valid[BK];       //     64 B (total ~28.2 KB <= 48 KB!)

    const QInT* q_tok = Q + static_cast<size_t>(t) * Hq * D;
    for (int idx = tid; idx < HQ_MAX * D; idx += 128) {
        const int r = idx >> 8;
        const int c = idx & 255;
        sh_Q[r][c] = (r < Hq) ? __float2half_rn(to_f32(q_tok[static_cast<size_t>(r) * D + c]) * scale)
                              : __float2half_rn(0.0f);
    }
    if (tid < HQ_MAX) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    float o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    auto unpack8_to_u4 = [](uint32_t packed, float sc) -> uint4 {
        const float f0 = static_cast<float>(static_cast<int>((packed >>  0) & 0xFu) - 8) * sc;
        const float f1 = static_cast<float>(static_cast<int>((packed >>  4) & 0xFu) - 8) * sc;
        const float f2 = static_cast<float>(static_cast<int>((packed >>  8) & 0xFu) - 8) * sc;
        const float f3 = static_cast<float>(static_cast<int>((packed >> 12) & 0xFu) - 8) * sc;
        const float f4 = static_cast<float>(static_cast<int>((packed >> 16) & 0xFu) - 8) * sc;
        const float f5 = static_cast<float>(static_cast<int>((packed >> 20) & 0xFu) - 8) * sc;
        const float f6 = static_cast<float>(static_cast<int>((packed >> 24) & 0xFu) - 8) * sc;
        const float f7 = static_cast<float>(static_cast<int>((packed >> 28) & 0xFu) - 8) * sc;
        uint4 out_u4;
        auto* h2 = reinterpret_cast<__half2*>(&out_u4);
        h2[0] = __floats2half2_rn(f0, f1);
        h2[1] = __floats2half2_rn(f2, f3);
        h2[2] = __floats2half2_rn(f4, f5);
        h2[3] = __floats2half2_rn(f6, f7);
        return out_u4;
    };

    for (int base = 0; base < total_items; base += BK) {
        const int n_cur = min(BK, total_items - base);
        if (tid < BK) {
            int32_t pos = -1;
            if (tid < n_cur) {
                pos = use_sparse ? srow[base + tid] : (base + tid);
                if (pos < 0 || pos >= causal_len) pos = -1;
            }
            sh_valid[tid] = pos;
        }
        __syncthreads();

        // Cooperatively load BK=16 K4V4 tokens: 512 uint32 words / 128 threads = 4 iterations/thread!
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx8  = tid + p * 128; // 0..511
            const int j     = idx8 >> 5;     // 0..15
            const int w_idx = idx8 & 31;     // 0..31 (4 bytes = 8 dims!)
            const int d0    = w_idx << 3;    // 0, 8, ..., 248
            const int pos   = sh_valid[j];
            if (pos >= 0) {
                const int page_id    = __ldg(page_table + (pos >> 9));
                const int slot       = pos & 511;
                const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
                const float ksc      = __ldg(K_scales + tok_idx);
                const float vsc      = __ldg(V_scales + tok_idx);
                const uint32_t kw    = *reinterpret_cast<const uint32_t*>(K_pages_u4 + tok_idx * 128 + w_idx * 4);
                const uint32_t vw    = *reinterpret_cast<const uint32_t*>(V_pages_u4 + tok_idx * 128 + w_idx * 4);
                *reinterpret_cast<uint4*>(&sh_K[j][d0]) = unpack8_to_u4(kw, ksc);
                *reinterpret_cast<uint4*>(&sh_V[j][d0]) = unpack8_to_u4(vw, vsc);
            } else {
                *reinterpret_cast<uint4*>(&sh_K[j][d0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_V[j][d0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 1) Q[16, 256] @ K[16, 256]^T via Blackwell m16n8k16
        {
            const int n_off = (warp >> 1) * 8;
            const int k_beg = (warp & 1) * 128;
            const int sk    = warp & 1;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                const int kc = k_beg + ks;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_Q[g][kc + tr * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_Q[g + 8][kc + tr * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_Q[g][kc + 8 + tr * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_Q[g + 8][kc + 8 + tr * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_K[n_off + g][kc + tr * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_K[n_off + g][kc + 8 + tr * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            sh_S[sk][g][n_off + tr * 2 + 0]     = s0;
            sh_S[sk][g][n_off + tr * 2 + 1]     = s1;
            sh_S[sk][g + 8][n_off + tr * 2 + 0] = s2;
            sh_S[sk][g + 8][n_off + tr * 2 + 1] = s3;
        }
        __syncthreads();

        // 2) Online Softmax for all Q heads
        if (tid < HQ_MAX) {
            const int row = tid;
            float m_old = sh_m[row];
            float m_new = m_old;
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (sh_valid[j] >= 0) {
                    const float sv = sh_S[0][row][j] + sh_S[1][row][j];
                    sh_S[0][row][j] = sv;
                    m_new = fmaxf(m_new, sv);
                }
            }
            const float alpha = expf(m_old - m_new);
            float l_new = sh_l[row] * alpha;
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                float p = 0.0f;
                if (sh_valid[j] >= 0) {
                    p = expf(sh_S[0][row][j] - m_new);
                    l_new += p;
                }
                sh_P[row][j] = __float2half_rn(p);
            }
            sh_m[row]     = m_new;
            sh_l[row]     = l_new;
            sh_alpha[row] = alpha;
        }
        __syncthreads();

        // 3) Rescale O & compute P[16, 16] @ V[16, 256] via m16n8k16
        const float ag0 = sh_alpha[g];
        const float ag1 = sh_alpha[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_P[g][tr * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_P[g + 8][tr * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_P[g][8 + tr * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_P[g + 8][8 + tr * 2]);

        const int w_d0 = warp * 64;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o[nt][0] *= ag0;
            o[nt][1] *= ag0;
            o[nt][2] *= ag1;
            o[nt][3] *= ag1;
            const int d_col = w_d0 + nt * 8 + g;
            const uint32_t vb0 = pack_half2_u32(sh_V[tr * 2][d_col], sh_V[tr * 2 + 1][d_col]);
            const uint32_t vb1 = pack_half2_u32(sh_V[8 + tr * 2][d_col], sh_V[8 + tr * 2 + 1][d_col]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));
        }
        __syncthreads();
    }

    // 4) Final normalize by 1/l and store OutT[t, Hq, 256]
    const float inv_l0 = (sh_l[g] > 0.0f)     ? (1.0f / sh_l[g])     : 0.0f;
    const float inv_l1 = (sh_l[g + 8] > 0.0f) ? (1.0f / sh_l[g + 8]) : 0.0f;
    OutT* o_tok = out + static_cast<size_t>(t) * Hq * D;
    const int w_d0 = warp * 64;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = w_d0 + nt * 8 + tr * 2;
        if (g < Hq) {
            o_tok[static_cast<size_t>(g) * D + c0 + 0] = from_f32<OutT>(o[nt][0] * inv_l0);
            o_tok[static_cast<size_t>(g) * D + c0 + 1] = from_f32<OutT>(o[nt][1] * inv_l0);
        }
        if (g + 8 < Hq) {
            o_tok[static_cast<size_t>(g + 8) * D + c0 + 0] = from_f32<OutT>(o[nt][2] * inv_l1);
            o_tok[static_cast<size_t>(g + 8) * D + c0 + 1] = from_f32<OutT>(o[nt][3] * inv_l1);
        }
    }
}

template <typename QInT = __half, typename OutT = __half>
inline void nope_mqa_prefill_k4v4(
    const QInT* Q,
    const uint8_t* K_pages_u4, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk,
    OutT* out,
    int T,
    int Hq = 16,
    float scale = 0.0625f, // 256^-0.5
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || Hq <= 0) return;
    nope_mqa_prefill_k4v4_tc_kernel<QInT, OutT><<<T, 128, 0, stream>>>(
        Q, K_pages_u4, V_pages_u4, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, out, T, Hq, scale);
}

} // namespace optc::kernels::nemochonk
