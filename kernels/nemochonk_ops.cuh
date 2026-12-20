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
#include <cuda_runtime.h>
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
                out_row[idx + 0] = from_f32<OutT>(y.x * inv * g.x);
                out_row[idx + 1] = from_f32<OutT>(y.y * inv * g.y);
                out_row[idx + 2] = from_f32<OutT>(y.z * inv * g.z);
                out_row[idx + 3] = from_f32<OutT>(y.w * inv * g.w);
            };
            store_norm4(idx0, y0);
            store_norm4(idx1, y1);
            store_norm4(idx2, y2);
        } else {
            auto store_raw4 = [&](int idx, float4 y) {
                out_row[idx + 0] = from_f32<OutT>(y.x);
                out_row[idx + 1] = from_f32<OutT>(y.y);
                out_row[idx + 2] = from_f32<OutT>(y.z);
                out_row[idx + 3] = from_f32<OutT>(y.w);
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
        float u0 = to_f32(update[t_off + d_base + 0]);
        float u1 = to_f32(update[t_off + d_base + 1]);
        float u2 = to_f32(update[t_off + d_base + 2]);
        float u3 = to_f32(update[t_off + d_base + 3]);
        if (update_add != nullptr) {
            u0 += to_f32(update_add[t_off + d_base + 0]);
            u1 += to_f32(update_add[t_off + d_base + 1]);
            u2 += to_f32(update_add[t_off + d_base + 2]);
            u3 += to_f32(update_add[t_off + d_base + 3]);
        }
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

// Fused GDP (P=3 Householder) Decode kernel (`T=1..16`, CUDA-Graph safe, zero sync, rollback snapshot!).
// Exact Nano recurrence (`Dk=128, Dv=64, P=3`, axis order `[T, H, P, D]`):
//   - L2-normalizes q (`* Dk^-0.5`) and k (`eps = 1e-6`)
//   - `g = -exp(A_log[h]) * softplus(a[t, h] + dt_bias[h])` (optional `decay_lower_bound`)
//   - `S <- S * exp(g)` once per token, then `P=3` sequential rank-1 Householder updates
//   - `o[t] = S @ q[t]`, followed by gate-first per-head RMSNorm: `u = o * silu(z); y = rmsnorm(u) * o_norm[h]`
//   - `S_in` [H, Dv, Dk] FP32 (read-only), `S_out` [H, Dv, Dk] FP32 (may alias `S_in`),
//     optional `S_snap` [T, H, Dv, Dk] FP32 (post-token-t state for O(1) speculative rollback).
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
    const int v_row = tid >> 3;                      // 0..63
    const int k_grp = tid & 7;                       // 0..7 (8 threads/row x 16 cols/thread = 128 cols)

    // Register-resident state slice for row `v_row`: 4 coalesced float4s (k = k_grp*4 + j*32)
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

    __shared__ float sh_q[DK];           // 512 B
    __shared__ float sh_k[P_HH][DK];     // 1536 B
    __shared__ float sh_v[P_HH][DV];     // 768 B
    __shared__ float sh_o[DV];           // 256 B
    __shared__ float sh_beta[P_HH];      // 12 B
    __shared__ float sh_red[16];         // 64 B (total SMEM ~3.2 KB!)

    for (int t = 0; t < T; ++t) {
        // 1) Cooperatively load & L2-normalize q[t,h] and k[t,h,0..2] using 4 warps (warps 0..3)
        //    Warp 0: q, Warps 1..3: k[0..2]. Each lane owns 4 dims -> 32 * 4 = 128!
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp < 4) {
            const QkvT* src = (warp == 0)
                ? (q_tilde + (static_cast<size_t>(t) * H + h) * DK)
                : (k_tilde + ((static_cast<size_t>(t) * H + h) * P_HH + (warp - 1)) * DK);
            float x0 = to_f32(src[lane * 4 + 0]);
            float x1 = to_f32(src[lane * 4 + 1]);
            float x2 = to_f32(src[lane * 4 + 2]);
            float x3 = to_f32(src[lane * 4 + 3]);
            float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss + 1e-6f) * ((warp == 0) ? q_scale : 1.0f);
            float* dst = (warp == 0) ? sh_q : sh_k[warp - 1];
            *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
        } else if (warp == 4) {
            // Load v[t, h, 0..2, 0..63] (3 * 64 = 192 floats -> 6 per lane in warp 4)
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
                float g = neg_exp_a * softplus_f32(to_f32(a_raw[static_cast<size_t>(t) * H + h]) + dt_b);
                if (has_decay_lower_bound) g = fmaxf(g, decay_lower_bound);
                sh_red[0] = expf(g);
            }
        }
        __syncthreads();

        // 2) Apply scalar decay once per token
        const float decay = sh_red[0];
        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

        // 3) P=3 sequential rank-1 Householder updates (ZERO barriers!)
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

        // 4) Query output o[t, h, v_row] = dot(S[v_row, :], sh_q)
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

        // Optional speculative rollback snapshot after token t
        if (S_snap != nullptr) {
            const size_t snap_off = static_cast<size_t>(t) * H * head_s_stride + row_s_off;
            *reinterpret_cast<float4*>(S_snap + snap_off + 0)  = s0;
            *reinterpret_cast<float4*>(S_snap + snap_off + 32) = s1;
            *reinterpret_cast<float4*>(S_snap + snap_off + 64) = s2;
            *reinterpret_cast<float4*>(S_snap + snap_off + 96) = s3;
        }
        __syncthreads();

        // 5) Gate-first per-head RMSNorm across DV=64 (threads 0..63)
        if (tid < DV) {
            const float u = sh_o[tid];
            float ss = u * u;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if ((tid & 31) == 0) sh_red[tid >> 5] = ss;
        }
        __syncthreads();
        if (tid < DV) {
            const float inv = rsqrtf((sh_red[0] + sh_red[1]) * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
            const float y = sh_o[tid] * inv * o_norm_w[static_cast<size_t>(h) * DV + tid];
            out[(static_cast<size_t>(t) * H + h) * DV + tid] = from_f32<OutT>(y);
        }
        __syncthreads();
    }

    if (S_out != nullptr) {
        *reinterpret_cast<float4*>(S_out + row_s_off + 0)  = s0;
        *reinterpret_cast<float4*>(S_out + row_s_off + 32) = s1;
        *reinterpret_cast<float4*>(S_out + row_s_off + 64) = s2;
        *reinterpret_cast<float4*>(S_out + row_s_off + 96) = s3;
    }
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
    gdp_decode_fused_kernel<QkvT, GateT, OutT, 128, 64, 3><<<H, 512, 0, stream>>>(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
        A_log, dt_bias, o_norm_w, S_in, S_out, S_snap, out,
        T, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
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

// Stage 1: Parallel across ALL (chunk, head)! Computes WY factors U, W, K_scaled, Q_scaled, QK, G_last.
// Static SMEM = 46,464 B (<= 48 KB!), 0B spills!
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
    constexpr int CT = 16;
    constexpr int CL = 48;
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int P  = 3;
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

    __shared__ float sh_K[CL][DK];      // 24,576 B
    __shared__ float sh_T[CL][CL];      //  9,216 B
    union AuxSmem {
        float V[CL][DV];                // 12,288 B
        float Q[CT][DK];                //  8,192 B
    };
    __shared__ AuxSmem sh_aux;          // 12,288 B
    __shared__ float sh_G[CL];          //    192 B
    __shared__ float sh_beta[CL];       //    192 B

    // 1) Compute prefix log-decay G[0..L-1] and beta[0..L-1]
    if (tid == 0) {
        const float neg_exp_a = -expf(A_log[h]);
        const float dt_b      = dt_bias[h];
        float acc_g = 0.0f;
        for (int r = 0; r < L_tok; ++r) {
            float g = neg_exp_a * softplus_f32(to_f32(a_raw[static_cast<size_t>(t0 + r) * H + h]) + dt_b);
            if (has_decay_lower_bound) g = fmaxf(g, decay_lower_bound);
            acc_g += g;
            sh_G[r * P + 0] = acc_g;
            sh_G[r * P + 1] = acc_g;
            sh_G[r * P + 2] = acc_g;
        }
        for (int i = L; i < CL; ++i) sh_G[i] = acc_g;
        ws_G_last[static_cast<size_t>(chunk) * H + h] = acc_g;
    }
    if (tid < L) {
        const int r = tid / P;
        const int p = tid - r * P;
        sh_beta[tid] = sigmoid_f32(to_f32(b_raw[(static_cast<size_t>(t0 + r) * H + h) * P + p]));
    } else if (tid < CL) {
        sh_beta[tid] = 0.0f;
    }

    // 2) Load & L2-normalize K[0..L-1, 0..127] (1 warp per step i, 8 warps stride by 8)
    for (int i = warp; i < L; i += 8) {
        const int r = i / P;
        const int p = i - r * P;
        const QkvT* src = k_tilde + ((static_cast<size_t>(t0 + r) * H + h) * P + p) * DK;
        float x0 = to_f32(src[lane * 4 + 0]);
        float x1 = to_f32(src[lane * 4 + 1]);
        float x2 = to_f32(src[lane * 4 + 2]);
        float x3 = to_f32(src[lane * 4 + 3]);
        float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss + 1e-6f);
        *reinterpret_cast<float4*>(&sh_K[i][lane * 4]) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
    }
    __syncthreads();

    // 3) Build strict lower-triangular A[i, j] = beta[i] * exp(G[i] - G[j]) * dot(K[i], K[j])
    for (int idx = tid; idx < CL * CL; idx += 256) {
        const int i = idx / CL;
        const int j = idx - i * CL;
        float val = 0.0f;
        if (i == j) {
            val = 1.0f;
        } else if (i < L && j < i) {
            float dot = 0.0f;
            #pragma unroll 4
            for (int d = 0; d < DK; d += 4) {
                const float4 ki = *reinterpret_cast<const float4*>(&sh_K[i][d]);
                const float4 kj = *reinterpret_cast<const float4*>(&sh_K[j][d]);
                dot = fmaf(ki.x, kj.x, fmaf(ki.y, kj.y, fmaf(ki.z, kj.z, fmaf(ki.w, kj.w, dot))));
            }
            val = sh_beta[i] * expf(sh_G[i] - sh_G[j]) * dot;
        }
        sh_T[i][j] = val;
    }
    __syncthreads();

    // 4) In-place unit lower-triangular inversion: T_inv[i, j] = -sum_{m=j}^{i-1} A[i, m] * T_inv[m, j]
    for (int i = 1; i < L; ++i) {
        float val = 0.0f;
        if (tid < i) {
            const int j = tid;
            float sum = 0.0f;
            for (int m = j; m < i; ++m) {
                sum = fmaf(sh_T[i][m], sh_T[m][j], sum);
            }
            val = -sum;
        }
        __syncthreads();
        if (tid < i) {
            sh_T[i][tid] = val;
        }
        __syncthreads();
    }

    const size_t ch_idx = static_cast<size_t>(chunk) * H + h;

    // 5) Load V into sh_aux.V and compute U = T_inv @ (diag(beta) V) -> ws_U
    for (int idx = tid; idx < L * DV; idx += 256) {
        const int i = idx / DV;
        const int d = idx - i * DV;
        const int r = i / P;
        const int p = i - r * P;
        sh_aux.V[i][d] = sh_beta[i] * to_f32(v_tilde[((static_cast<size_t>(t0 + r) * H + h) * P + p) * DV + d]);
    }
    __syncthreads();

    float* U_dst = ws_U + ch_idx * CL * DV;
    for (int idx = tid; idx < L * DV; idx += 256) {
        const int i = idx / DV;
        const int d = idx - i * DV;
        float sum = 0.0f;
        for (int j = 0; j <= i; ++j) {
            sum = fmaf(sh_T[i][j], sh_aux.V[j][d], sum);
        }
        U_dst[idx] = sum;
    }

    // 6) Compute W = T_inv @ (diag(beta * exp(G)) K) -> ws_W AND K_scaled = diag(exp(G_last - G)) K -> ws_Ks
    const float G_end = sh_G[L - 1];
    float* W_dst  = ws_W  + ch_idx * CL * DK;
    float* Ks_dst = ws_Ks + ch_idx * CL * DK;
    for (int idx = tid; idx < L * DK; idx += 256) {
        const int i = idx / DK;
        const int d = idx - i * DK;
        float sum = 0.0f;
        for (int j = 0; j <= i; ++j) {
            sum = fmaf(sh_T[i][j] * sh_beta[j] * expf(sh_G[j]), sh_K[j][d], sum);
        }
        W_dst[idx]  = sum;
        Ks_dst[idx] = expf(G_end - sh_G[i]) * sh_K[i][d];
    }
    __syncthreads();

    // 7) Load & L2-normalize Q[0..L_tok-1] into sh_aux.Q, write Q_scaled -> ws_Qs and QK -> ws_QK
    float* Qs_dst = ws_Qs + ch_idx * CT * DK;
    for (int r = warp; r < L_tok; r += 8) {
        const QkvT* src = q_tilde + (static_cast<size_t>(t0 + r) * H + h) * DK;
        float x0 = to_f32(src[lane * 4 + 0]);
        float x1 = to_f32(src[lane * 4 + 1]);
        float x2 = to_f32(src[lane * 4 + 2]);
        float x3 = to_f32(src[lane * 4 + 3]);
        float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss + 1e-6f) * q_scale;
        const float4 qn = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
        *reinterpret_cast<float4*>(&sh_aux.Q[r][lane * 4]) = qn;
        const float eg = expf(sh_G[r * P + (P - 1)]);
        *reinterpret_cast<float4*>(Qs_dst + r * DK + lane * 4) =
            make_float4(qn.x * eg, qn.y * eg, qn.z * eg, qn.w * eg);
    }
    __syncthreads();

    float* QK_dst = ws_QK + ch_idx * CT * CL;
    for (int idx = tid; idx < L_tok * CL; idx += 256) {
        const int r = idx / CL;
        const int j = idx - r * CL;
        const int i_q = r * P + (P - 1);
        float val = 0.0f;
        if (j <= i_q) {
            float dot = 0.0f;
            #pragma unroll 4
            for (int d = 0; d < DK; d += 4) {
                const float4 qr = *reinterpret_cast<const float4*>(&sh_aux.Q[r][d]);
                const float4 kj = *reinterpret_cast<const float4*>(&sh_K[j][d]);
                dot = fmaf(qr.x, kj.x, fmaf(qr.y, kj.y, fmaf(qr.z, kj.z, fmaf(qr.w, kj.w, dot))));
            }
            val = expf(sh_G[i_q] - sh_G[j]) * dot;
        }
        QK_dst[idx] = val;
    }
}

// Stage 2: Register-resident state scan across chunks + fused gate-first o_norm!
// Static SMEM = 40,256 B (<= 48 KB!), 0B spills!
template <typename GateT, typename OutT>
__global__ __launch_bounds__(512, 1)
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
    constexpr int CT = 16;
    constexpr int CL = 48;
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int P  = 3;

    const int h = static_cast<int>(blockIdx.x);
    if (h >= H) return;

    const int tid   = static_cast<int>(threadIdx.x); // 0..511
    const int v_row = tid >> 3;                      // 0..63
    const int k_grp = tid & 7;                       // 0..7

    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;
    if (S_in != nullptr) {
        s0 = *reinterpret_cast<const float4*>(S_in + row_s_off + 0);
        s1 = *reinterpret_cast<const float4*>(S_in + row_s_off + 32);
        s2 = *reinterpret_cast<const float4*>(S_in + row_s_off + 64);
        s3 = *reinterpret_cast<const float4*>(S_in + row_s_off + 96);
    }

    __shared__ float sh_mat[CL][DK];   // 24,576 B (reused for W, Qs, Ks!)
    __shared__ float sh_delta[CL][DV]; // 12,288 B
    __shared__ float sh_QK[CT][CL];    //  3,072 B
    __shared__ float sh_o[DV];         //    256 B
    __shared__ float sh_red[16];       //     64 B

    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        const int t0    = chunk * CT;
        const int L_tok = min(CT, T - t0);
        const int L     = L_tok * P;
        const size_t ch_idx = static_cast<size_t>(chunk) * H + h;

        // 1) Load W[L, 128] into sh_mat & QK[L_tok, 48] into sh_QK
        const float* W_src  = ws_W  + ch_idx * CL * DK;
        const float* U_src  = ws_U  + ch_idx * CL * DV;
        const float* QK_src = ws_QK + ch_idx * CT * CL;
        for (int idx4 = tid; idx4 < (L * DK) / 4; idx4 += 512) {
            const int row = (idx4 * 4) / DK;
            const int col = (idx4 * 4) - row * DK;
            *reinterpret_cast<float4*>(&sh_mat[row][col]) = *reinterpret_cast<const float4*>(W_src + idx4 * 4);
        }
        for (int idx = tid; idx < L_tok * CL; idx += 512) {
            const int r = idx / CL;
            const int j = idx - r * CL;
            sh_QK[r][j] = QK_src[idx];
        }
        __syncthreads();

        // 2) Compute Delta[i, v_row] = U[i, v_row] - dot(W[i, :], S_0[v_row, :])
        for (int i = 0; i < L; ++i) {
            const float* wp = &sh_mat[i][k_grp * 4];
            float ws_dot = 0.0f;
            {
                const float4 w0 = *reinterpret_cast<const float4*>(wp + 0);
                ws_dot = fmaf(s0.x, w0.x, fmaf(s0.y, w0.y, fmaf(s0.z, w0.z, fmaf(s0.w, w0.w, ws_dot))));
            }
            {
                const float4 w1 = *reinterpret_cast<const float4*>(wp + 32);
                ws_dot = fmaf(s1.x, w1.x, fmaf(s1.y, w1.y, fmaf(s1.z, w1.z, fmaf(s1.w, w1.w, ws_dot))));
            }
            {
                const float4 w2 = *reinterpret_cast<const float4*>(wp + 64);
                ws_dot = fmaf(s2.x, w2.x, fmaf(s2.y, w2.y, fmaf(s2.z, w2.z, fmaf(s2.w, w2.w, ws_dot))));
            }
            {
                const float4 w3 = *reinterpret_cast<const float4*>(wp + 96);
                ws_dot = fmaf(s3.x, w3.x, fmaf(s3.y, w3.y, fmaf(s3.z, w3.z, fmaf(s3.w, w3.w, ws_dot))));
            }

            ws_dot += __shfl_xor_sync(0xffffffffu, ws_dot, 4);
            ws_dot += __shfl_xor_sync(0xffffffffu, ws_dot, 2);
            ws_dot += __shfl_xor_sync(0xffffffffu, ws_dot, 1);

            if (k_grp == 0) {
                sh_delta[i][v_row] = U_src[i * DV + v_row] - ws_dot;
            }
        }
        __syncthreads();

        // 3) Load Q_scaled[L_tok, 128] into sh_mat
        const float* Qs_src = ws_Qs + ch_idx * CT * DK;
        for (int idx4 = tid; idx4 < (L_tok * DK) / 4; idx4 += 512) {
            const int r   = (idx4 * 4) / DK;
            const int col = (idx4 * 4) - r * DK;
            *reinterpret_cast<float4*>(&sh_mat[r][col]) = *reinterpret_cast<const float4*>(Qs_src + idx4 * 4);
        }
        __syncthreads();

        // 4) Compute outputs O[r, v_row] for r = 0..L_tok-1 + fused gate-first o_norm!
        for (int r = 0; r < L_tok; ++r) {
            const float* qp = &sh_mat[r][k_grp * 4];
            float ov = 0.0f;
            {
                const float4 q0 = *reinterpret_cast<const float4*>(qp + 0);
                ov = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, fmaf(s0.w, q0.w, ov))));
            }
            {
                const float4 q1 = *reinterpret_cast<const float4*>(qp + 32);
                ov = fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, ov))));
            }
            {
                const float4 q2 = *reinterpret_cast<const float4*>(qp + 64);
                ov = fmaf(s2.x, q2.x, fmaf(s2.y, q2.y, fmaf(s2.z, q2.z, fmaf(s2.w, q2.w, ov))));
            }
            {
                const float4 q3 = *reinterpret_cast<const float4*>(qp + 96);
                ov = fmaf(s3.x, q3.x, fmaf(s3.y, q3.y, fmaf(s3.z, q3.z, fmaf(s3.w, q3.w, ov))));
            }

            ov += __shfl_xor_sync(0xffffffffu, ov, 4);
            ov += __shfl_xor_sync(0xffffffffu, ov, 2);
            ov += __shfl_xor_sync(0xffffffffu, ov, 1);

            if (k_grp == 0) {
                const int i_q = r * P + (P - 1);
                float intra = 0.0f;
                for (int j = 0; j <= i_q; ++j) {
                    intra = fmaf(sh_QK[r][j], sh_delta[j][v_row], intra);
                }
                const float zv = to_f32(z_gate[(static_cast<size_t>(t0 + r) * H + h) * DV + v_row]);
                sh_o[v_row] = (ov + intra) * silu_f32(zv);
            }
            __syncthreads();

            if (tid < DV) {
                const float u = sh_o[tid];
                float ss = u * u;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                if ((tid & 31) == 0) sh_red[tid >> 5] = ss;
            }
            __syncthreads();
            if (tid < DV) {
                const float inv = rsqrtf((sh_red[0] + sh_red[1]) * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
                const float y = sh_o[tid] * inv * o_norm_w[static_cast<size_t>(h) * DV + tid];
                out[(static_cast<size_t>(t0 + r) * H + h) * DV + tid] = from_f32<OutT>(y);
            }
            __syncthreads();
        }

        // 5) Load K_scaled[L, 128] into sh_mat and update register-resident state S
        const float* Ks_src = ws_Ks + ch_idx * CL * DK;
        for (int idx4 = tid; idx4 < (L * DK) / 4; idx4 += 512) {
            const int row = (idx4 * 4) / DK;
            const int col = (idx4 * 4) - row * DK;
            *reinterpret_cast<float4*>(&sh_mat[row][col]) = *reinterpret_cast<const float4*>(Ks_src + idx4 * 4);
        }
        __syncthreads();

        const float decay_chunk = expf(ws_G_last[ch_idx]);
        s0.x *= decay_chunk; s0.y *= decay_chunk; s0.z *= decay_chunk; s0.w *= decay_chunk;
        s1.x *= decay_chunk; s1.y *= decay_chunk; s1.z *= decay_chunk; s1.w *= decay_chunk;
        s2.x *= decay_chunk; s2.y *= decay_chunk; s2.z *= decay_chunk; s2.w *= decay_chunk;
        s3.x *= decay_chunk; s3.y *= decay_chunk; s3.z *= decay_chunk; s3.w *= decay_chunk;

        for (int i = 0; i < L; ++i) {
            const float dv_i = sh_delta[i][v_row];
            const float* kp = &sh_mat[i][k_grp * 4];
            {
                const float4 k0 = *reinterpret_cast<const float4*>(kp + 0);
                s0.x = fmaf(dv_i, k0.x, s0.x); s0.y = fmaf(dv_i, k0.y, s0.y);
                s0.z = fmaf(dv_i, k0.z, s0.z); s0.w = fmaf(dv_i, k0.w, s0.w);
            }
            {
                const float4 k1 = *reinterpret_cast<const float4*>(kp + 32);
                s1.x = fmaf(dv_i, k1.x, s1.x); s1.y = fmaf(dv_i, k1.y, s1.y);
                s1.z = fmaf(dv_i, k1.z, s1.z); s1.w = fmaf(dv_i, k1.w, s1.w);
            }
            {
                const float4 k2 = *reinterpret_cast<const float4*>(kp + 64);
                s2.x = fmaf(dv_i, k2.x, s2.x); s2.y = fmaf(dv_i, k2.y, s2.y);
                s2.z = fmaf(dv_i, k2.z, s2.z); s2.w = fmaf(dv_i, k2.w, s2.w);
            }
            {
                const float4 k3 = *reinterpret_cast<const float4*>(kp + 96);
                s3.x = fmaf(dv_i, k3.x, s3.x); s3.y = fmaf(dv_i, k3.y, s3.y);
                s3.z = fmaf(dv_i, k3.z, s3.z); s3.w = fmaf(dv_i, k3.w, s3.w);
            }
        }
        __syncthreads();
    }

    if (S_out != nullptr) {
        *reinterpret_cast<float4*>(S_out + row_s_off + 0)  = s0;
        *reinterpret_cast<float4*>(S_out + row_s_off + 32) = s1;
        *reinterpret_cast<float4*>(S_out + row_s_off + 64) = s2;
        *reinterpret_cast<float4*>(S_out + row_s_off + 96) = s3;
    }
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
    gdp_prefill_wy_stage2_kernel<GateT, OutT><<<H, 512, 0, stream>>>(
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
    if (idx + 4 <= n_elems) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x = to_f32(x_in[idx + i]);
            float y = 0.0f;
            if (x > 0.0f) {
                const float e2 = expf(-2.0f * x * inv_clamp_scale);
                const float t  = clamp_scale * (1.0f - e2) * __frcp_rn(1.0f + e2);
                y = t * t;
            }
            y_out[idx + i] = from_f32<OutT>(y);
        }
    } else {
        for (size_t i = idx; i < n_elems; ++i) {
            const float x = to_f32(x_in[i]);
            float y = 0.0f;
            if (x > 0.0f) {
                const float e2 = expf(-2.0f * x * inv_clamp_scale);
                const float t  = clamp_scale * (1.0f - e2) * __frcp_rn(1.0f + e2);
                y = t * t;
            }
            y_out[i] = from_f32<OutT>(y);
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

// Stage A (Decode & Small T): 1-warp-per-expert coalesced streaming GEMV processing 4 tokens per tile.
// Zero local array -> 0B spills! Also reusable for small FP16 projections (`beta_proj`, `decay_proj`, `indexer_*`).
template <typename ActT, typename WeightT, typename OutT = float>
__global__ __launch_bounds__(128)
void small_proj_gemv_4t_kernel(
    const ActT* __restrict__ X,         // [T, H]
    const WeightT* __restrict__ W,      // [N, H]
    OutT* __restrict__ Y,               // [T, N]
    int T, int N, int H
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0   = static_cast<int>(blockIdx.y) * 4;
    if (n >= N || t0 >= T) return;

    const int nt = min(4, T - t0);
    const WeightT* wr = W + static_cast<size_t>(n) * H;
    const uint64_t pol = optc_l2_evict_first_policy();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Fast 128-bit coalesced path when H % 8 == 0 and 16-bit types
    if constexpr ((std::is_same_v<ActT, __half> || std::is_same_v<ActT, __nv_bfloat16>) &&
                  (std::is_same_v<WeightT, __half> || std::is_same_v<WeightT, __nv_bfloat16>)) {
        if ((H & 7) == 0) {
            for (int i = lane * 8; i < H; i += 256) {
                const uint4 wraw = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + i), pol);
                const WeightT* wp = reinterpret_cast<const WeightT*>(&wraw);
                float wf0 = to_f32(wp[0]), wf1 = to_f32(wp[1]), wf2 = to_f32(wp[2]), wf3 = to_f32(wp[3]);
                float wf4 = to_f32(wp[4]), wf5 = to_f32(wp[5]), wf6 = to_f32(wp[6]), wf7 = to_f32(wp[7]);

                auto dot8 = [&](int tk, float& acc) {
                    const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * H + i);
                    const ActT* xp = reinterpret_cast<const ActT*>(&xraw);
                    acc = fmaf(to_f32(xp[0]), wf0, acc);
                    acc = fmaf(to_f32(xp[1]), wf1, acc);
                    acc = fmaf(to_f32(xp[2]), wf2, acc);
                    acc = fmaf(to_f32(xp[3]), wf3, acc);
                    acc = fmaf(to_f32(xp[4]), wf4, acc);
                    acc = fmaf(to_f32(xp[5]), wf5, acc);
                    acc = fmaf(to_f32(xp[6]), wf6, acc);
                    acc = fmaf(to_f32(xp[7]), wf7, acc);
                };
                dot8(t0 + 0, acc0);
                if (nt > 1) dot8(t0 + 1, acc1);
                if (nt > 2) dot8(t0 + 2, acc2);
                if (nt > 3) dot8(t0 + 3, acc3);
            }
        } else {
            for (int i = lane; i < H; i += 32) {
                const float w = to_f32(wr[i]);
                acc0 = fmaf(to_f32(X[static_cast<size_t>(t0 + 0) * H + i]), w, acc0);
                if (nt > 1) acc1 = fmaf(to_f32(X[static_cast<size_t>(t0 + 1) * H + i]), w, acc1);
                if (nt > 2) acc2 = fmaf(to_f32(X[static_cast<size_t>(t0 + 2) * H + i]), w, acc2);
                if (nt > 3) acc3 = fmaf(to_f32(X[static_cast<size_t>(t0 + 3) * H + i]), w, acc3);
            }
        }
    } else {
        for (int i = lane; i < H; i += 32) {
            const float w = to_f32(wr[i]);
            acc0 = fmaf(to_f32(X[static_cast<size_t>(t0 + 0) * H + i]), w, acc0);
            if (nt > 1) acc1 = fmaf(to_f32(X[static_cast<size_t>(t0 + 1) * H + i]), w, acc1);
            if (nt > 2) acc2 = fmaf(to_f32(X[static_cast<size_t>(t0 + 2) * H + i]), w, acc2);
            if (nt > 3) acc3 = fmaf(to_f32(X[static_cast<size_t>(t0 + 3) * H + i]), w, acc3);
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        acc2 += __shfl_down_sync(0xffffffffu, acc2, o);
        acc3 += __shfl_down_sync(0xffffffffu, acc3, o);
    }
    if (lane == 0) {
        Y[static_cast<size_t>(t0 + 0) * N + n] = from_f32<OutT>(acc0);
        if (nt > 1) Y[static_cast<size_t>(t0 + 1) * N + n] = from_f32<OutT>(acc1);
        if (nt > 2) Y[static_cast<size_t>(t0 + 2) * N + n] = from_f32<OutT>(acc2);
        if (nt > 3) Y[static_cast<size_t>(t0 + 3) * N + n] = from_f32<OutT>(acc3);
    }
}

// Stage A (Prefill T > 16): Blackwell Tensor Core `mma.sync.aligned.m16n8k16` GEMM (`X[T, H] @ W[N, H]^T -> Y[T, N]`).
// Tile: BM=16, BN=32, BK=64, 4 warps (128 threads), 6 KB SMEM, 0B spills!
template <typename ActT, typename WeightT, typename OutT = float>
__global__ __launch_bounds__(128)
void small_proj_tc_gemm_kernel(
    const ActT* __restrict__ X,         // [T, H]
    const WeightT* __restrict__ W,      // [N, H]
    OutT* __restrict__ Y,               // [T, N]
    int T, int N, int H
) {
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int BK_PAD = 72; // bank-conflict-free stride

    const int m0   = static_cast<int>(blockIdx.y) * BM;
    const int n0   = static_cast<int>(blockIdx.x) * BN;
    if (m0 >= T || n0 >= N) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                      // 0..3 (each warp owns 1 n8 tile: n0 + warp*8)
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    __shared__ __half sh_A[BM][BK_PAD]; // 2,304 B
    __shared__ __half sh_B[BN][BK_PAD]; // 4,608 B (total 6.9 KB SMEM!)

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k0 = 0; k0 < H; k0 += BK) {
        // Load A[16, 64] -> 1024 elems across 128 threads = 8 elems/thread
        for (int idx = tid; idx < BM * BK; idx += 128) {
            const int r = idx / BK;
            const int c = idx - r * BK;
            const int gr = m0 + r;
            const int gc = k0 + c;
            __half v = __float2half_rn(0.0f);
            if (gr < T && gc < H) {
                if constexpr (std::is_same_v<ActT, __half>) v = X[static_cast<size_t>(gr) * H + gc];
                else v = __float2half_rn(to_f32(X[static_cast<size_t>(gr) * H + gc]));
            }
            sh_A[r][c] = v;
        }
        // Load B[32, 64] -> 2048 elems across 128 threads = 16 elems/thread
        for (int idx = tid; idx < BN * BK; idx += 128) {
            const int r = idx / BK;
            const int c = idx - r * BK;
            const int gr = n0 + r;
            const int gc = k0 + c;
            __half v = __float2half_rn(0.0f);
            if (gr < N && gc < H) {
                if constexpr (std::is_same_v<WeightT, __half>) v = W[static_cast<size_t>(gr) * H + gc];
                else v = __float2half_rn(to_f32(W[static_cast<size_t>(gr) * H + gc]));
            }
            sh_B[r][c] = v;
        }
        __syncthreads();

        const int wn = warp * 8;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_A[g][ks + tr * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_A[g + 8][ks + tr * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_A[g][ks + 8 + tr * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_A[g + 8][ks + 8 + tr * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_B[wn + g][ks + tr * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_B[wn + g][ks + 8 + tr * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    const int wn = n0 + warp * 8;
    const int r0 = m0 + g;
    const int r1 = m0 + g + 8;
    const int c0 = wn + tr * 2;
    if (r0 < T && c0 < N)     Y[static_cast<size_t>(r0) * N + c0]     = from_f32<OutT>(d0);
    if (r0 < T && c0 + 1 < N) Y[static_cast<size_t>(r0) * N + c0 + 1] = from_f32<OutT>(d1);
    if (r1 < T && c0 < N)     Y[static_cast<size_t>(r1) * N + c0]     = from_f32<OutT>(d2);
    if (r1 < T && c0 + 1 < N) Y[static_cast<size_t>(r1) * N + c0 + 1] = from_f32<OutT>(d3);
}

template <typename ActT = __half, typename WeightT = __half, typename OutT = float>
inline void small_fp16_proj_gemm(
    const ActT* X, const WeightT* W, OutT* Y,
    int T, int N, int H, cudaStream_t stream = nullptr
) {
    if (T <= 16) {
        dim3 grid((N + 3) / 4, (T + 3) / 4);
        small_proj_gemv_4t_kernel<ActT, WeightT, OutT><<<grid, 128, 0, stream>>>(X, W, Y, T, N, H);
    } else {
        dim3 grid((N + 31) / 32, (T + 15) / 16);
        small_proj_tc_gemm_kernel<ActT, WeightT, OutT><<<grid, 128, 0, stream>>>(X, W, Y, T, N, H);
    }
}

// Warp-level Top-K helper for E <= 512, K <= 16 (shared by decode and prefill router kernels!)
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

// Stage B (Decode T <= 16): Single 512-thread CTA (16 warps) performs Top-K + Deterministic CSR compaction!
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
    __shared__ int32_t sh_cur[512];
    __shared__ int32_t sh_warp_u[16];
    __shared__ int32_t sh_warp_s[16];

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

    // Parallel count across all E <= 512 experts (1 thread per expert e = tid)
    const int total = T * K;
    int32_t cnt = 0;
    if (tid < E) {
        for (int i = 0; i < total; ++i) {
            cnt += (sh_raw_e[i] == tid);
        }
    }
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

    // Deterministic parallel rank scatter
    if (tid < total) {
        const int ej = sh_raw_e[tid];
        int rank = 0;
        for (int j = 0; j < tid; ++j) rank += (sh_raw_e[j] == ej);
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

    if (T <= 16) {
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

// 5c) Exact DSA Top-K Selector (4-pass 8-bit MSB radix histogram + deterministic lowest-index tie-break!)
//     Works for any causal_len >= 1 and any topk (e.g., 2048); < 2 KB SMEM, 0B spills, zero CPU-GPU sync!
__device__ __forceinline__ uint32_t float_to_sortable_u32(float v) {
    if (isnan(v)) return 0u;
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__global__ __launch_bounds__(256)
void dsa_topk_select_kernel(
    const float* __restrict__ scores,    // [T, score_stride] FP32
    const int32_t* __restrict__ pos_ids, // [T]
    int32_t* __restrict__ topk_indices,  // [T, topk] (-1 padded if causal_len < topk)
    int T, int kv_len, int score_stride, int topk
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int causal_len = min(kv_len, pos_ids[t] + 1);
    int32_t* out_row = topk_indices + static_cast<size_t>(t) * topk;

    if (causal_len <= topk) {
        for (int i = tid; i < topk; i += 256) {
            out_row[i] = (i < causal_len) ? i : -1;
        }
        return;
    }

    const float* srow = scores + static_cast<size_t>(t) * score_stride;
    __shared__ uint32_t sh_hist[256]; // 1,024 B
    __shared__ uint32_t sh_prefix;
    __shared__ int32_t  sh_rem;
    __shared__ int32_t  sh_gt_base;
    __shared__ int32_t  sh_eq_base;
    __shared__ int32_t  sh_warp_gt[8];
    __shared__ int32_t  sh_warp_eq[8];

    if (tid == 0) {
        sh_prefix = 0u;
        sh_rem    = topk;
    }
    __syncthreads();

    // 4-pass MSB-first radix histogram threshold search
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sh_hist[tid] = 0u;
        __syncthreads();

        const uint32_t cur_prefix = sh_prefix;
        for (int s = tid; s < causal_len; s += 256) {
            const uint32_t key = float_to_sortable_u32(srow[s]);
            if (pass == 0 || (key >> (shift + 8)) == cur_prefix) {
                atomicAdd(&sh_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t rem = sh_rem;
            uint32_t chosen_bin = 0u;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = static_cast<int32_t>(sh_hist[b]);
                if (c >= rem) {
                    chosen_bin = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            sh_prefix = (cur_prefix << 8) | chosen_bin;
            sh_rem    = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = sh_prefix;
    const int32_t  rem_eq = sh_rem;       // exact number of (key == thresh) ties to keep
    const int32_t  gt_cnt = topk - rem_eq; // exact number of (key > thresh) items

    if (tid == 0) {
        sh_gt_base = 0;
        sh_eq_base = 0;
    }
    __syncthreads();

    // Deterministic ordered gather in 256-key tiles (lower index s always wins ties!)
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

inline void dsa_topk_select(
    const float* scores, const int32_t* pos_ids, int32_t* topk_indices,
    int T, int kv_len, int score_stride, int topk = 2048,
    cudaStream_t stream = nullptr
) {
    dsa_topk_select_kernel<<<T, 256, 0, stream>>>(
        scores, pos_ids, topk_indices, T, kv_len, score_stride, topk);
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

} // namespace optc::kernels::nemochonk
