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
#include "qsa_defect_kv.cuh"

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

__device__ __forceinline__ uint32_t f32x2_to_f16x2_u32(float v0, float v1) {
    __half2 h2 = __floats2half2_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void f32x2_to_f16x2_hi_lo(float v0, float v1, uint32_t& hi_u32, uint32_t& lo_u32) {
    const __half2 hh = __floats2half2_rn(v0, v1);
    const float2  fh = __half22float2(hh);
    const __half2 hl = __floats2half2_rn(v0 - fh.x, v1 - fh.y);
    hi_u32 = *reinterpret_cast<const uint32_t*>(&hh);
    lo_u32 = *reinterpret_cast<const uint32_t*>(&hl);
}

// 20-bit FP16 hi+lo split with 1024x residual scaling (ZERO FP16 subnormal FTZ down to |v|>=6e-5!).
__device__ __forceinline__ void f32x2_to_f16x2_hi_lo_s1024(float v0, float v1, uint32_t& hi_u32, uint32_t& lo_u32) {
    const __half2 hh = __floats2half2_rn(v0, v1);
    const float2  fh = __half22float2(hh);
    const __half2 hl = __floats2half2_rn((v0 - fh.x) * 1024.0f, (v1 - fh.y) * 1024.0f);
    hi_u32 = *reinterpret_cast<const uint32_t*>(&hh);
    lo_u32 = *reinterpret_cast<const uint32_t*>(&hl);
}

// 100% bit-exact raw int16 [-32767..32767] -> FP16 hi + exact integer residual lo in [-16..+16] (0 muls, 0 subnormals!).
__device__ __forceinline__ void i16x2_to_f16x2_hi_lo_raw(uint32_t packed_i16x2, uint32_t& hi_u32, uint32_t& lo_u32) {
    const float a = static_cast<float>(static_cast<int16_t>(packed_i16x2 & 0xFFFFu));
    const float b = static_cast<float>(static_cast<int16_t>(packed_i16x2 >> 16));
    f32x2_to_f16x2_hi_lo(a, b, hi_u32, lo_u32);
}

__device__ __forceinline__ int16_t f32_to_i16_sat(float x) {
    const float c = fminf(fmaxf(x, -32767.0f), 32767.0f);
    return static_cast<int16_t>(__float2int_rn(c));
}

__device__ __forceinline__ uint32_t pack_i16x2_u32(int16_t lo, int16_t hi) {
    return static_cast<uint32_t>(static_cast<uint16_t>(lo)) |
           (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Blackwell (sm_90+ / sm_120a) Programmatic Dependent Launch (PDL) helpers
inline bool nemo_pdl_supported() noexcept {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    static const bool ok = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 9;
    }();
    return ok;
#else
    return false;
#endif
}

template <typename KernelFn, typename... Args>
inline void nemo_launch_pdl(
    dim3 grid, dim3 block, size_t dynamic_smem_bytes, cudaStream_t stream,
    KernelFn fn, Args... args
) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    if (nemo_pdl_supported()) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = dynamic_smem_bytes;
        cfg.stream           = stream;
        cfg.attrs            = attr;
        cfg.numAttrs         = 1;
        (void)cudaLaunchKernelEx(&cfg, fn, args...);
        return;
    }
#endif
    fn<<<grid, block, dynamic_smem_bytes, stream>>>(args...);
}

__device__ __forceinline__ void nemo_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void nemo_pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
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
            const float v0 = s0_ptr[d];
            const float v1 = (S_FIXED > 1) ? s1_ptr[d] : 0.0f;
            const float v2 = (S_FIXED > 2) ? s2_ptr[d] : 0.0f;
            const float y = fmaf(a0, v0, fmaf(a1, v1, a2 * v2));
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
        const float v0 = s0_ptr[d];
        const float v1 = (S_FIXED > 1) ? s1_ptr[d] : 0.0f;
        const float v2 = (S_FIXED > 2) ? s2_ptr[d] : 0.0f;
        float y = fmaf(a0, v0, fmaf(a1, v1, a2 * v2));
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

// Helper: store 4 FP32 values as packed BF16 (uint2 = 2x bfloat162) for fused DFlash-2 tap collapse.
__device__ __forceinline__ void wr_store4_bf16(__nv_bfloat16* dst, float y0, float y1, float y2, float y3) {
    uint2 out_u2;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    ob[0] = __floats2bfloat162_rn(y0, y1);
    ob[1] = __floats2bfloat162_rn(y2, y3);
    *reinterpret_cast<uint2*>(dst) = out_u2;
}

// Streaming (L2-evicting) 128-bit store for cold rollback state snapshots (`S_snap`) & prefill wide streams.
__device__ __forceinline__ void st_global_cs_f4(float* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

// WideResidual write: streams_out[t, s, d] = gamma[s] * streams_in[t, s, d] + w[s] * (update[t, d] + update_add[t, d])
// where w[s] = 2 * sigmoid(write_logit[s]), gamma[s] = 1 - max_forget * sigmoid(-retention_logit[s]).
// `streams_out` may alias `streams_in` for in-place updates; `update_add` is optional (nullptr to skip).
// Optional `FUSE_TAP`: fuses DFlash-2 `tap_collapse` directly from updated streams in registers (0 extra HBM reads!).
template <typename UpdT, typename AddT = float, int S_FIXED = 3, bool FUSE_TAP = false>
__global__ __launch_bounds__(256, 4)
void wide_residual_write_kernel(
    const float* __restrict__ streams_in,       // [T, S, H] FP32
    float* __restrict__ streams_out,            // [T, S, H] FP32 (may alias streams_in)
    const UpdT* __restrict__ update,            // [T, H]
    const AddT* __restrict__ update_add,        // optional [T, H] (e.g. shared expert output)
    const float* __restrict__ write_logit,      // [S] FP32
    const float* __restrict__ retention_logit,  // [S] FP32
    int T, int H, float max_forget,
    __nv_bfloat16* __restrict__ tap_out = nullptr,
    const float* __restrict__ tap_read_logit = nullptr,
    int tap_slot = 0, int tap_n_taps = 0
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

    float t0 = 1.0f / 3.0f, t1 = 1.0f / 3.0f, t2 = 1.0f / 3.0f;
    if constexpr (FUSE_TAP) {
        if (tap_read_logit != nullptr) {
            t0 = sigmoid_f32(tap_read_logit[0]);
            t1 = sigmoid_f32(tap_read_logit[1]);
            t2 = sigmoid_f32(tap_read_logit[2]);
        }
    }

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
        auto upd_stream = [&](int s, float g, float w) -> float4 {
            const size_t off = (static_cast<size_t>(t) * S_FIXED + s) * H + d_base;
            const float4 x = *reinterpret_cast<const float4*>(streams_in + off);
            const float4 r = make_float4(
                fmaf(g, x.x, w * u0),
                fmaf(g, x.y, w * u1),
                fmaf(g, x.z, w * u2),
                fmaf(g, x.w, w * u3)
            );
            *reinterpret_cast<float4*>(streams_out + off) = r;
            return r;
        };
        const float4 n0 = upd_stream(0, g0, w0);
        float4 n1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 n2 = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (S_FIXED > 1) n1 = upd_stream(1, g1, w1);
        if constexpr (S_FIXED > 2) n2 = upd_stream(2, g2, w2);
        if constexpr (FUSE_TAP && S_FIXED == 3) {
            if (tap_out != nullptr) {
                const size_t tap_off = (static_cast<size_t>(t) * tap_n_taps + tap_slot) * H + d_base;
                wr_store4_bf16(
                    tap_out + tap_off,
                    fmaf(t0, n0.x, fmaf(t1, n1.x, t2 * n2.x)),
                    fmaf(t0, n0.y, fmaf(t1, n1.y, t2 * n2.y)),
                    fmaf(t0, n0.z, fmaf(t1, n1.z, t2 * n2.z)),
                    fmaf(t0, n0.w, fmaf(t1, n1.w, t2 * n2.w)));
            }
        }
    } else {
        for (int d = d_base; d < H; ++d) {
            float u = to_f32(update[t_off + d]);
            if (update_add != nullptr) u += to_f32(update_add[t_off + d]);
            const size_t off0 = (static_cast<size_t>(t) * S_FIXED + 0) * H + d;
            const float n0 = fmaf(g0, streams_in[off0], w0 * u);
            streams_out[off0] = n0;
            float n1 = 0.0f, n2 = 0.0f;
            if constexpr (S_FIXED > 1) {
                const size_t off1 = (static_cast<size_t>(t) * S_FIXED + 1) * H + d;
                n1 = fmaf(g1, streams_in[off1], w1 * u);
                streams_out[off1] = n1;
            }
            if constexpr (S_FIXED > 2) {
                const size_t off2 = (static_cast<size_t>(t) * S_FIXED + 2) * H + d;
                n2 = fmaf(g2, streams_in[off2], w2 * u);
                streams_out[off2] = n2;
            }
            if constexpr (FUSE_TAP && S_FIXED == 3) {
                if (tap_out != nullptr) {
                    const size_t tap_off = (static_cast<size_t>(t) * tap_n_taps + tap_slot) * H + d;
                    tap_out[tap_off] = __float2bfloat16_rn(fmaf(t0, n0, fmaf(t1, n1, t2 * n2)));
                }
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
    cudaStream_t stream = nullptr,
    __nv_bfloat16* tap_out = nullptr,
    const float* tap_read_logit = nullptr,
    int tap_slot = 0,
    int tap_n_taps = 0
) {
    if (T <= 0) return;
    const int n4 = (H + 3) / 4;
    dim3 grid((n4 + 255) / 256, T);
    if (tap_out != nullptr) {
        wide_residual_write_kernel<UpdT, AddT, 3, true><<<grid, 256, 0, stream>>>(
            streams_in, streams_out, update, update_add, write_logit, retention_logit, T, H, max_forget,
            tap_out, tap_read_logit, tap_slot, tap_n_taps);
    } else {
        wide_residual_write_kernel<UpdT, AddT, 3, false><<<grid, 256, 0, stream>>>(
            streams_in, streams_out, update, update_add, write_logit, retention_logit, T, H, max_forget);
    }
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

// Fused WideResidual Write + Read (+ optional RMSNorm + optional DFlash-2 tap_collapse) in 1 launch!
// Updates `streams_out` (may alias `streams_in`) AND immediately computes `out` from the updated streams
// in registers (ZERO extra HBM round-trip!). Supports optional `update_add`, `rmsnorm_weight == nullptr`,
// `FUSE_TAP` (eliminating separate `nemo_tap_collapse_kernel` + 360 MiB/chunk HBM reads!), and `STREAM_S_OUT`
// (for `T >= 256` prefill: late-loads L1-hot `rmsnorm_w` to trim 24 live regs & uses L2-bypassing `st.global.cs`).
template <typename UpdT, typename AddT, typename OutT, bool DUAL_READ, int S_FIXED = 3,
          bool FUSE_TAP = false, bool STREAM_S_OUT = false>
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
    int T, int H, float max_forget, float eps,
    __nv_bfloat16* __restrict__ tap_out = nullptr,
    const float* __restrict__ tap_read_logit = nullptr,
    int tap_slot = 0, int tap_n_taps = 0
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

    float t0 = 1.0f / 3.0f, t1 = 1.0f / 3.0f, t2 = 1.0f / 3.0f;
    if constexpr (FUSE_TAP) {
        if (tap_read_logit != nullptr) {
            t0 = sigmoid_f32(tap_read_logit[0]);
            t1 = sigmoid_f32(tap_read_logit[1]);
            t2 = sigmoid_f32(tap_read_logit[2]);
        }
    }

    const size_t t_off = static_cast<size_t>(t) * H;
    const float* s0_in  = streams_in  + (static_cast<size_t>(t) * S_FIXED + 0) * H;
    const float* s1_in  = streams_in  + (static_cast<size_t>(t) * S_FIXED + 1) * H;
    const float* s2_in  = streams_in  + (static_cast<size_t>(t) * S_FIXED + 2) * H;
    float*       s0_out = streams_out + (static_cast<size_t>(t) * S_FIXED + 0) * H;
    float*       s1_out = streams_out + (static_cast<size_t>(t) * S_FIXED + 1) * H;
    float*       s2_out = streams_out + (static_cast<size_t>(t) * S_FIXED + 2) * H;
    OutT* out_a_row = out_a + t_off;
    OutT* out_b_row = DUAL_READ ? (out_b + t_off) : nullptr;
    __nv_bfloat16* tap_row = (FUSE_TAP && tap_out != nullptr)
        ? (tap_out + (static_cast<size_t>(t) * tap_n_taps + tap_slot) * H) : nullptr;

    __shared__ float sh_red_a[8];
    __shared__ float sh_red_b[8];

    if (H == 3072 && S_FIXED == 3) {
        const int idx0 = tid * 4;
        const int idx1 = (tid + 256) * 4;
        const int idx2 = (tid + 512) * 4;

        // For small T (!STREAM_S_OUT), preload RMSNorm weights BEFORE pdl_wait() to hide upstream epilogue.
        // For prefill T >= 256 (STREAM_S_OUT), load L1/L2-hot RMSNorm weights late to save 24 live registers!
        float4 wa0 = make_float4(1.f, 1.f, 1.f, 1.f), wa1 = wa0, wa2 = wa0;
        float4 wb0 = wa0, wb1 = wa0, wb2 = wa0;
        if constexpr (!STREAM_S_OUT) {
            if (rmsnorm_w_a != nullptr) {
                wa0 = *reinterpret_cast<const float4*>(rmsnorm_w_a + idx0);
                wa1 = *reinterpret_cast<const float4*>(rmsnorm_w_a + idx1);
                wa2 = *reinterpret_cast<const float4*>(rmsnorm_w_a + idx2);
            }
            if constexpr (DUAL_READ) {
                if (rmsnorm_w_b != nullptr) {
                    wb0 = *reinterpret_cast<const float4*>(rmsnorm_w_b + idx0);
                    wb1 = *reinterpret_cast<const float4*>(rmsnorm_w_b + idx1);
                    wb2 = *reinterpret_cast<const float4*>(rmsnorm_w_b + idx2);
                }
            }
        }
        nemo_pdl_wait();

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
            if constexpr (STREAM_S_OUT) {
                st_global_cs_f4(s0_out + idx, n0);
                st_global_cs_f4(s1_out + idx, n1);
                st_global_cs_f4(s2_out + idx, n2);
            } else {
                *reinterpret_cast<float4*>(s0_out + idx) = n0;
                *reinterpret_cast<float4*>(s1_out + idx) = n1;
                *reinterpret_cast<float4*>(s2_out + idx) = n2;
            }
            if constexpr (FUSE_TAP) {
                if (tap_row != nullptr) {
                    wr_store4_bf16(
                        tap_row + idx,
                        fmaf(t0, n0.x, fmaf(t1, n1.x, t2 * n2.x)),
                        fmaf(t0, n0.y, fmaf(t1, n1.y, t2 * n2.y)),
                        fmaf(t0, n0.z, fmaf(t1, n1.z, t2 * n2.z)),
                        fmaf(t0, n0.w, fmaf(t1, n1.w, t2 * n2.w)));
                }
            }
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

        // Launch downstream EXL3 GEMM prologue while we emit out_a/out_b!
        nemo_pdl_trigger();

        auto emit4 = [&](OutT* dst_row, bool do_norm, const float* w_ptr, const float4& g_pre, int idx, float4 y, float inv) {
            if (do_norm) {
                const float4 g = STREAM_S_OUT ? *reinterpret_cast<const float4*>(w_ptr + idx) : g_pre;
                wr_store4_f32(dst_row + idx, y.x * inv * g.x, y.y * inv * g.y, y.z * inv * g.z, y.w * inv * g.w);
            } else {
                wr_store4_f32(dst_row + idx, y.x, y.y, y.z, y.w);
            }
        };
        emit4(out_a_row, need_norm_a, rmsnorm_w_a, wa0, idx0, ya0, inv_a);
        emit4(out_a_row, need_norm_a, rmsnorm_w_a, wa1, idx1, ya1, inv_a);
        emit4(out_a_row, need_norm_a, rmsnorm_w_a, wa2, idx2, ya2, inv_a);
        if constexpr (DUAL_READ) {
            emit4(out_b_row, need_norm_b, rmsnorm_w_b, wb0, idx0, yb0, inv_b);
            emit4(out_b_row, need_norm_b, rmsnorm_w_b, wb1, idx1, yb1, inv_b);
            emit4(out_b_row, need_norm_b, rmsnorm_w_b, wb2, idx2, yb2, inv_b);
        }
        return;
    }

    // General path for arbitrary H
    nemo_pdl_wait();
    float ssa = 0.0f, ssb = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float u = to_f32(update[t_off + d]);
        if (update_add != nullptr) u += to_f32(update_add[t_off + d]);
        const float n0 = fmaf(g0, s0_in[d], w0 * u);
        s0_out[d] = n0;
        float n1 = 0.0f, n2 = 0.0f;
        if constexpr (S_FIXED > 1) { n1 = fmaf(g1, s1_in[d], w1 * u); s1_out[d] = n1; }
        if constexpr (S_FIXED > 2) { n2 = fmaf(g2, s2_in[d], w2 * u); s2_out[d] = n2; }
        if constexpr (FUSE_TAP && S_FIXED == 3) {
            if (tap_row != nullptr) {
                tap_row[d] = __float2bfloat16_rn(fmaf(t0, n0, fmaf(t1, n1, t2 * n2)));
            }
        }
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
    nemo_pdl_trigger();
}

// Wave N5: Lean 1-CTA 768-thread float4 + PDL WideResidual Write+Read+RMSNorm (`H == 3072, S == 3`)!
// Fixes Wave N3 cluster-4 T=1 regression (+26.9 us): 1 float4/thread, ZERO loop, ZERO cluster sync, <= 36 regs!
template <typename UpdT, typename AddT, typename OutT, bool DUAL_READ, bool FUSE_TAP = false>
__global__ __launch_bounds__(768, 1)
void wide_residual_write_then_read_rmsnorm_t1_768_kernel(
    const float* __restrict__ streams_in,       // [T, 3, 3072] FP32
    float* __restrict__ streams_out,            // [T, 3, 3072] FP32
    const UpdT* __restrict__ update,            // [T, 3072]
    const AddT* __restrict__ update_add,        // optional [T, 3072]
    const float* __restrict__ write_logit,      // [3] FP32
    const float* __restrict__ retention_logit,  // [3] FP32
    const float* __restrict__ read_logit_a,     // [3] FP32
    const float* __restrict__ rmsnorm_w_a,      // [3072] FP32 (nullptr -> raw read)
    OutT* __restrict__ out_a,                   // [T, 3072]
    const float* __restrict__ read_logit_b,     // [3] FP32
    const float* __restrict__ rmsnorm_w_b,      // [3072] FP32
    OutT* __restrict__ out_b,                   // [T, 3072]
    int T, float max_forget, float eps,
    __nv_bfloat16* __restrict__ tap_out = nullptr,
    const float* __restrict__ tap_read_logit = nullptr,
    int tap_slot = 0, int tap_n_taps = 0
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..767 (24 warps x 1 float4/thread = 3072!)
    const int warp = tid >> 5;                      // 0..23
    const int lane = tid & 31;                      // 0..31
    const int idx  = tid * 4;

    const float w0 = 2.0f * sigmoid_f32(write_logit[0]);
    const float w1 = 2.0f * sigmoid_f32(write_logit[1]);
    const float w2 = 2.0f * sigmoid_f32(write_logit[2]);
    const float g0 = 1.0f - max_forget * sigmoid_f32(-retention_logit[0]);
    const float g1 = 1.0f - max_forget * sigmoid_f32(-retention_logit[1]);
    const float g2 = 1.0f - max_forget * sigmoid_f32(-retention_logit[2]);
    const float a0 = sigmoid_f32(read_logit_a[0]);
    const float a1 = sigmoid_f32(read_logit_a[1]);
    const float a2 = sigmoid_f32(read_logit_a[2]);
    const float b0 = DUAL_READ ? sigmoid_f32(read_logit_b[0]) : 0.0f;
    const float b1 = DUAL_READ ? sigmoid_f32(read_logit_b[1]) : 0.0f;
    const float b2 = DUAL_READ ? sigmoid_f32(read_logit_b[2]) : 0.0f;

    float t0 = 1.0f / 3.0f, t1 = 1.0f / 3.0f, t2 = 1.0f / 3.0f;
    if constexpr (FUSE_TAP) {
        if (tap_read_logit != nullptr) {
            t0 = sigmoid_f32(tap_read_logit[0]);
            t1 = sigmoid_f32(tap_read_logit[1]);
            t2 = sigmoid_f32(tap_read_logit[2]);
        }
    }

    const bool need_norm_a = (rmsnorm_w_a != nullptr);
    const bool need_norm_b = DUAL_READ && (rmsnorm_w_b != nullptr);
    const float4 wa = need_norm_a ? *reinterpret_cast<const float4*>(rmsnorm_w_a + idx) : make_float4(1.f, 1.f, 1.f, 1.f);
    float4 wb = make_float4(1.f, 1.f, 1.f, 1.f);
    if constexpr (DUAL_READ) {
        if (need_norm_b) wb = *reinterpret_cast<const float4*>(rmsnorm_w_b + idx);
    }

    nemo_pdl_wait();

    const size_t t_off = static_cast<size_t>(t) * 3072;
    const float* s0_in  = streams_in  + (static_cast<size_t>(t) * 3 + 0) * 3072;
    const float* s1_in  = streams_in  + (static_cast<size_t>(t) * 3 + 1) * 3072;
    const float* s2_in  = streams_in  + (static_cast<size_t>(t) * 3 + 2) * 3072;
    float*       s0_out = streams_out + (static_cast<size_t>(t) * 3 + 0) * 3072;
    float*       s1_out = streams_out + (static_cast<size_t>(t) * 3 + 1) * 3072;
    float*       s2_out = streams_out + (static_cast<size_t>(t) * 3 + 2) * 3072;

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

    if constexpr (FUSE_TAP) {
        if (tap_out != nullptr) {
            const size_t tap_off = (static_cast<size_t>(t) * tap_n_taps + tap_slot) * 3072 + idx;
            wr_store4_bf16(
                tap_out + tap_off,
                fmaf(t0, n0.x, fmaf(t1, n1.x, t2 * n2.x)),
                fmaf(t0, n0.y, fmaf(t1, n1.y, t2 * n2.y)),
                fmaf(t0, n0.z, fmaf(t1, n1.z, t2 * n2.z)),
                fmaf(t0, n0.w, fmaf(t1, n1.w, t2 * n2.w)));
        }
    }

    const float4 ya = make_float4(
        fmaf(a0, n0.x, fmaf(a1, n1.x, a2 * n2.x)),
        fmaf(a0, n0.y, fmaf(a1, n1.y, a2 * n2.y)),
        fmaf(a0, n0.z, fmaf(a1, n1.z, a2 * n2.z)),
        fmaf(a0, n0.w, fmaf(a1, n1.w, a2 * n2.w)));
    float4 yb = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (DUAL_READ) {
        yb = make_float4(
            fmaf(b0, n0.x, fmaf(b1, n1.x, b2 * n2.x)),
            fmaf(b0, n0.y, fmaf(b1, n1.y, b2 * n2.y)),
            fmaf(b0, n0.z, fmaf(b1, n1.z, b2 * n2.z)),
            fmaf(b0, n0.w, fmaf(b1, n1.w, b2 * n2.w)));
    }

    __shared__ float sh_red_a[24];
    __shared__ float sh_red_b[24];

    float inv_a = 1.0f, inv_b = 1.0f;
    if (need_norm_a || need_norm_b) {
        float ssa = need_norm_a ? fmaf(ya.x, ya.x, fmaf(ya.y, ya.y, fmaf(ya.z, ya.z, ya.w * ya.w))) : 0.0f;
        float ssb = 0.0f;
        if constexpr (DUAL_READ) {
            if (need_norm_b) ssb = fmaf(yb.x, yb.x, fmaf(yb.y, yb.y, fmaf(yb.z, yb.z, yb.w * yb.w)));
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
            float sa = (lane < 24) ? sh_red_a[lane] : 0.0f;
            float sb = (DUAL_READ && lane < 24) ? sh_red_b[lane] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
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

    nemo_pdl_trigger();

    OutT* out_a_row = out_a + t_off;
    if (need_norm_a) {
        wr_store4_f32(out_a_row + idx, ya.x * inv_a * wa.x, ya.y * inv_a * wa.y,
                      ya.z * inv_a * wa.z, ya.w * inv_a * wa.w);
    } else {
        wr_store4_f32(out_a_row + idx, ya.x, ya.y, ya.z, ya.w);
    }
    if constexpr (DUAL_READ) {
        OutT* out_b_row = out_b + t_off;
        if (need_norm_b) {
            wr_store4_f32(out_b_row + idx, yb.x * inv_b * wb.x, yb.y * inv_b * wb.y,
                          yb.z * inv_b * wb.z, yb.w * inv_b * wb.w);
        } else {
            wr_store4_f32(out_b_row + idx, yb.x, yb.y, yb.z, yb.w);
        }
    }
}

// Wave N3 Lever N3-F: Multi-CTA Cluster WideResidual Write+Read+RMSNorm (`H == 3072, S == 3`) with PDL!
// Splits `H = 3072` across `CLUSTER_N` CTAs (1 `float4`/thread: 3x256 or 6x128), overlapping `streams_out`
// stores with `cluster.barrier_arrive/wait`, and deterministic ascending-rank DSMEM reduction (`diff_bits=0`).
template <typename UpdT, typename AddT, typename OutT, bool DUAL_READ, int CLUSTER_N, int BLOCK_SZ>
__global__ __cluster_dims__(CLUSTER_N, 1, 1) __launch_bounds__(BLOCK_SZ, 2)
void wide_residual_write_then_read_rmsnorm_cluster_kernel(
    const float* __restrict__ streams_in,       // [T, 3, 3072] FP32
    float* __restrict__ streams_out,            // [T, 3, 3072] FP32
    const UpdT* __restrict__ update,            // [T, 3072]
    const AddT* __restrict__ update_add,        // optional [T, 3072]
    const float* __restrict__ write_logit,      // [3] FP32
    const float* __restrict__ retention_logit,  // [3] FP32
    const float* __restrict__ read_logit_a,     // [3] FP32
    const float* __restrict__ rmsnorm_w_a,      // [3072] FP32 (nullptr -> raw read)
    OutT* __restrict__ out_a,                   // [T, 3072]
    const float* __restrict__ read_logit_b,     // [3] FP32
    const float* __restrict__ rmsnorm_w_b,      // [3072] FP32
    OutT* __restrict__ out_b,                   // [T, 3072]
    int T, float max_forget, float eps
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(CLUSTER_N * BLOCK_SZ * 4 == 3072, "Cluster WideResidual specialized for H=3072 (1 float4/thread)");
    constexpr int N_WARPS = BLOCK_SZ / 32;
    const int c_rank = static_cast<int>(blockIdx.x); // 0..CLUSTER_N-1
    const int t      = static_cast<int>(blockIdx.y); // 0..T-1
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int idx  = (c_rank * BLOCK_SZ + tid) * 4;

    // Preload read-only weights BEFORE pdl_wait() to hide upstream epilogue!
    const float w0 = 2.0f * sigmoid_f32(write_logit[0]);
    const float w1 = 2.0f * sigmoid_f32(write_logit[1]);
    const float w2 = 2.0f * sigmoid_f32(write_logit[2]);
    const float g0 = 1.0f - max_forget * sigmoid_f32(-retention_logit[0]);
    const float g1 = 1.0f - max_forget * sigmoid_f32(-retention_logit[1]);
    const float g2 = 1.0f - max_forget * sigmoid_f32(-retention_logit[2]);
    const float a0 = sigmoid_f32(read_logit_a[0]);
    const float a1 = sigmoid_f32(read_logit_a[1]);
    const float a2 = sigmoid_f32(read_logit_a[2]);
    const float b0 = DUAL_READ ? sigmoid_f32(read_logit_b[0]) : 0.0f;
    const float b1 = DUAL_READ ? sigmoid_f32(read_logit_b[1]) : 0.0f;
    const float b2 = DUAL_READ ? sigmoid_f32(read_logit_b[2]) : 0.0f;

    const bool need_norm_a = (rmsnorm_w_a != nullptr);
    const bool need_norm_b = DUAL_READ && (rmsnorm_w_b != nullptr);
    float4 wa = need_norm_a ? *reinterpret_cast<const float4*>(rmsnorm_w_a + idx) : make_float4(1.f, 1.f, 1.f, 1.f);
    float4 wb = make_float4(1.f, 1.f, 1.f, 1.f);
    if constexpr (DUAL_READ) {
        if (need_norm_b) wb = *reinterpret_cast<const float4*>(rmsnorm_w_b + idx);
    }

    nemo_pdl_wait();

    const size_t t_off = static_cast<size_t>(t) * 3072;
    const float* s0_in  = streams_in  + (static_cast<size_t>(t) * 3 + 0) * 3072;
    const float* s1_in  = streams_in  + (static_cast<size_t>(t) * 3 + 1) * 3072;
    const float* s2_in  = streams_in  + (static_cast<size_t>(t) * 3 + 2) * 3072;
    float*       s0_out = streams_out + (static_cast<size_t>(t) * 3 + 0) * 3072;
    float*       s1_out = streams_out + (static_cast<size_t>(t) * 3 + 1) * 3072;
    float*       s2_out = streams_out + (static_cast<size_t>(t) * 3 + 2) * 3072;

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
    const float4 ya = make_float4(
        fmaf(a0, n0.x, fmaf(a1, n1.x, a2 * n2.x)),
        fmaf(a0, n0.y, fmaf(a1, n1.y, a2 * n2.y)),
        fmaf(a0, n0.z, fmaf(a1, n1.z, a2 * n2.z)),
        fmaf(a0, n0.w, fmaf(a1, n1.w, a2 * n2.w)));
    float4 yb = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (DUAL_READ) {
        yb = make_float4(
            fmaf(b0, n0.x, fmaf(b1, n1.x, b2 * n2.x)),
            fmaf(b0, n0.y, fmaf(b1, n1.y, b2 * n2.y)),
            fmaf(b0, n0.z, fmaf(b1, n1.z, b2 * n2.z)),
            fmaf(b0, n0.w, fmaf(b1, n1.w, b2 * n2.w)));
    }

    __shared__ float sh_red_a[N_WARPS];
    __shared__ float sh_red_b[N_WARPS];
    __shared__ float sh_ssq[2];

    float inv_a = 1.0f, inv_b = 1.0f;
    if (need_norm_a || need_norm_b) {
        float ssa = need_norm_a ? fmaf(ya.x, ya.x, fmaf(ya.y, ya.y, fmaf(ya.z, ya.z, ya.w * ya.w))) : 0.0f;
        float ssb = 0.0f;
        if constexpr (DUAL_READ) {
            if (need_norm_b) ssb = fmaf(yb.x, yb.x, fmaf(yb.y, yb.y, fmaf(yb.z, yb.z, yb.w * yb.w)));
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
            float sa = (lane < N_WARPS) ? sh_red_a[lane] : 0.0f;
            float sb = (DUAL_READ && lane < N_WARPS) ? sh_red_b[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                sa += __shfl_down_sync(0xffffffffu, sa, o);
                if constexpr (DUAL_READ) sb += __shfl_down_sync(0xffffffffu, sb, o);
            }
            if (lane == 0) {
                sh_ssq[0] = sa;
                sh_ssq[1] = sb;
            }
        }
        __syncthreads();

        cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
        auto tok = cluster.barrier_arrive();

        // Overlap stream writes with cluster barrier!
        *reinterpret_cast<float4*>(s0_out + idx) = n0;
        *reinterpret_cast<float4*>(s1_out + idx) = n1;
        *reinterpret_cast<float4*>(s2_out + idx) = n2;

        cluster.barrier_wait(std::move(tok));

        if (warp == 0 && lane == 0) {
            float tot_a = 0.0f, tot_b = 0.0f;
            #pragma unroll
            for (int r = 0; r < CLUSTER_N; ++r) {
                const float* peer = cluster.map_shared_rank(sh_ssq, r);
                tot_a += peer[0];
                if constexpr (DUAL_READ) tot_b += peer[1];
            }
            sh_red_a[0] = rsqrtf(tot_a * (1.0f / 3072.0f) + eps);
            if constexpr (DUAL_READ) sh_red_b[0] = rsqrtf(tot_b * (1.0f / 3072.0f) + eps);
        }
        __syncthreads();
        inv_a = sh_red_a[0];
        if constexpr (DUAL_READ) inv_b = sh_red_b[0];

        nemo_pdl_trigger();

        OutT* out_a_row = out_a + t_off;
        if (need_norm_a) {
            wr_store4_f32(out_a_row + idx, ya.x * inv_a * wa.x, ya.y * inv_a * wa.y,
                          ya.z * inv_a * wa.z, ya.w * inv_a * wa.w);
        } else {
            wr_store4_f32(out_a_row + idx, ya.x, ya.y, ya.z, ya.w);
        }
        if constexpr (DUAL_READ) {
            OutT* out_b_row = out_b + t_off;
            if (need_norm_b) {
                wr_store4_f32(out_b_row + idx, yb.x * inv_b * wb.x, yb.y * inv_b * wb.y,
                              yb.z * inv_b * wb.z, yb.w * inv_b * wb.w);
            } else {
                wr_store4_f32(out_b_row + idx, yb.x, yb.y, yb.z, yb.w);
            }
        }
        cluster.sync();
    } else {
        *reinterpret_cast<float4*>(s0_out + idx) = n0;
        *reinterpret_cast<float4*>(s1_out + idx) = n1;
        *reinterpret_cast<float4*>(s2_out + idx) = n2;
        nemo_pdl_trigger();
        wr_store4_f32(out_a + t_off + idx, ya.x, ya.y, ya.z, ya.w);
        if constexpr (DUAL_READ) {
            wr_store4_f32(out_b + t_off + idx, yb.x, yb.y, yb.z, yb.w);
        }
    }
#endif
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
    cudaStream_t stream = nullptr,
    __nv_bfloat16* tap_out = nullptr,
    const float* tap_read_logit = nullptr,
    int tap_slot = 0,
    int tap_n_taps = 0
) {
    if (T <= 0) return;
    const bool fuse_tap = (tap_out != nullptr);
    if (!fuse_tap && T <= 4 && H == 3072 && nemo_pdl_supported()) {
        nemo_launch_pdl(
            dim3(4, T), dim3(192), 0, stream,
            wide_residual_write_then_read_rmsnorm_cluster_kernel<UpdT, AddT, OutT, false, 4, 192>,
            streams_in, streams_out, update, update_add, write_logit, retention_logit,
            read_logit, rmsnorm_weight, out, nullptr, nullptr, nullptr, T, max_forget, eps);
        return;
    }
    // Wave N5: Always use 1-CTA 256-thr float4 + PDL kernel for T=1 (avoids cluster-4 MoE contention stall)
    // and T>=256 (verified 137.2 us = 1,467 GB/s = 89% HBM floor vs 140.1 us with st.global.cs!).
    // Optional `tap_out != nullptr` fuses DFlash-2 tap_collapse in-register (-377 MiB/chunk!).
    if (fuse_tap) {
        nemo_launch_pdl(
            dim3(T), dim3(256), 0, stream,
            wide_residual_write_then_read_rmsnorm_kernel<UpdT, AddT, OutT, false, 3, true, false>,
            streams_in, streams_out, update, update_add, write_logit, retention_logit,
            read_logit, rmsnorm_weight, out, nullptr, nullptr, nullptr, T, H, max_forget, eps,
            tap_out, tap_read_logit, tap_slot, tap_n_taps);
    } else {
        nemo_launch_pdl(
            dim3(T), dim3(256), 0, stream,
            wide_residual_write_then_read_rmsnorm_kernel<UpdT, AddT, OutT, false, 3, false, false>,
            streams_in, streams_out, update, update_add, write_logit, retention_logit,
            read_logit, rmsnorm_weight, out, nullptr, nullptr, nullptr, T, H, max_forget, eps,
            nullptr, nullptr, 0, 0);
    }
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
    cudaStream_t stream = nullptr,
    __nv_bfloat16* tap_out = nullptr,
    const float* tap_read_logit = nullptr,
    int tap_slot = 0,
    int tap_n_taps = 0
) {
    if (T <= 0) return;
    const bool fuse_tap = (tap_out != nullptr);
    if (!fuse_tap && T <= 4 && H == 3072 && nemo_pdl_supported()) {
        nemo_launch_pdl(
            dim3(4, T), dim3(192), 0, stream,
            wide_residual_write_then_read_rmsnorm_cluster_kernel<UpdT, AddT, OutT, true, 4, 192>,
            streams_in, streams_out, update, update_add, write_logit, retention_logit,
            read_logit_a, rmsnorm_w_a, out_a, read_logit_b, rmsnorm_w_b, out_b, T, max_forget, eps);
        return;
    }
    if (fuse_tap) {
        nemo_launch_pdl(
            dim3(T), dim3(256), 0, stream,
            wide_residual_write_then_read_rmsnorm_kernel<UpdT, AddT, OutT, true, 3, true, false>,
            streams_in, streams_out, update, update_add, write_logit, retention_logit,
            read_logit_a, rmsnorm_w_a, out_a, read_logit_b, rmsnorm_w_b, out_b, T, H, max_forget, eps,
            tap_out, tap_read_logit, tap_slot, tap_n_taps);
    } else {
        nemo_launch_pdl(
            dim3(T), dim3(256), 0, stream,
            wide_residual_write_then_read_rmsnorm_kernel<UpdT, AddT, OutT, true, 3, false, false>,
            streams_in, streams_out, update, update_add, write_logit, retention_logit,
            read_logit_a, rmsnorm_w_a, out_a, read_logit_b, rmsnorm_w_b, out_b, T, H, max_forget, eps,
            nullptr, nullptr, 0, 0);
    }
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
template <typename InT, typename ConvWT, typename StateT, typename OutT, int BLOCK_SZ = 256>
__global__ __launch_bounds__(BLOCK_SZ, 4)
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
    const int c = static_cast<int>(blockIdx.x) * BLOCK_SZ + static_cast<int>(threadIdx.x);
    if (c >= d_tot) {
        nemo_pdl_trigger();
        return;
    }

    const float w0 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 0));
    const float w1 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 1));
    const float w2 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 2));
    const float w3 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 3));
    const float b  = (conv_bias != nullptr) ? __ldg(conv_bias + c) : 0.0f;

    nemo_pdl_wait();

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

    nemo_pdl_trigger();

    if (conv_state_out != nullptr) {
        conv_state_out[static_cast<size_t>(0) * d_tot + c] = from_f32<StateT>(s0);
        conv_state_out[static_cast<size_t>(1) * d_tot + c] = from_f32<StateT>(s1);
        conv_state_out[static_cast<size_t>(2) * d_tot + c] = from_f32<StateT>(s2);
    }
}

// Wave N5: T-Tiled Causal Conv1d (K_conv = 4) + SiLU for prefill (`T >= 32`):
// Grid `dim3(cdiv(d_tot, 256), cdiv(T, T_TILE))` -> 100% GPU occupancy (`66x16 = 1056` CTAs @ T=2048 vs 66 CTAs!),
// 4-way unrolled memory-level-parallel loads, 0-ULP bit-exact parity, AND 100% race-free when
// `conv_state_in == conv_state_out` (ONLY `tile_y == 0` touches `conv_state_in/out`, reading `in_base[T-3..T-1]`
// AFTER its own `conv_state_in` loads have completed in registers!).
template <typename InT, typename ConvWT, typename StateT, typename OutT, int T_TILE = 128>
__global__ __launch_bounds__(256, 2)
void gdp_causal_conv1d_silu_k4_tiled_kernel(
    const InT* __restrict__ q_raw,           // [T, d_q] (or packed [T, d_tot] if k_raw == nullptr)
    const InT* __restrict__ k_raw,           // [T, d_k] or nullptr
    const InT* __restrict__ v_raw,           // [T, d_v] or nullptr
    const ConvWT* __restrict__ conv_w,       // [d_tot, 4]
    const float* __restrict__ conv_bias,     // optional [d_tot] FP32
    const StateT* __restrict__ conv_state_in,  // optional [3, d_tot] (nullptr -> zero init)
    StateT* __restrict__ conv_state_out,       // optional [3, d_tot] (may alias conv_state_in!)
    StateT* __restrict__ conv_state_snap,      // optional [T, 3, d_tot]
    OutT* __restrict__ q_out,                // [T, d_q] (or packed [T, d_tot] if k_out == nullptr)
    OutT* __restrict__ k_out,                // [T, d_k] or nullptr
    OutT* __restrict__ v_out,                // [T, d_v] or nullptr
    int T, int d_q, int d_k, int d_v
) {
    static_assert(T_TILE >= 4, "T_TILE must be >= 4 so tile_y > 0 halo never reads conv_state_in");
    const int d_tot = d_q + d_k + d_v;
    const int c     = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tile_y = static_cast<int>(blockIdx.y);
    const int t_start = tile_y * T_TILE;
    if (c >= d_tot || t_start >= T) {
        nemo_pdl_trigger();
        return;
    }
    const int t_end = (t_start + T_TILE < T) ? (t_start + T_TILE) : T;

    const float w0 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 0));
    const float w1 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 1));
    const float w2 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 2));
    const float w3 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 3));
    const float b  = (conv_bias != nullptr) ? __ldg(conv_bias + c) : 0.0f;

    const InT* in_base = q_raw;
    int in_stride = d_tot;
    int in_col = c;
    if (k_raw != nullptr) {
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
    if (k_out != nullptr) {
        if (c < d_q) {
            out_base = q_out; out_stride = d_q; out_col = c;
        } else if (c < d_q + d_k) {
            out_base = k_out; out_stride = d_k; out_col = c - d_q;
        } else {
            out_base = v_out; out_stride = d_v; out_col = c - d_q - d_k;
        }
    }

    nemo_pdl_wait();

    float s0, s1, s2;
    if (tile_y == 0) {
        s0 = (conv_state_in != nullptr) ? to_f32(conv_state_in[static_cast<size_t>(0) * d_tot + c]) : 0.0f;
        s1 = (conv_state_in != nullptr) ? to_f32(conv_state_in[static_cast<size_t>(1) * d_tot + c]) : 0.0f;
        s2 = (conv_state_in != nullptr) ? to_f32(conv_state_in[static_cast<size_t>(2) * d_tot + c]) : 0.0f;
    } else {
        // Exact 3-element causal halo from input buffer (guaranteed t_start >= T_TILE >= 4 -> zero conv_state_in access!)
        s0 = to_f32(__ldg(in_base + static_cast<size_t>(t_start - 3) * in_stride + in_col));
        s1 = to_f32(__ldg(in_base + static_cast<size_t>(t_start - 2) * in_stride + in_col));
        s2 = to_f32(__ldg(in_base + static_cast<size_t>(t_start - 1) * in_stride + in_col));
    }

    int t = t_start;
    if (conv_state_snap == nullptr) {
        // Fast 4-way unrolled prefill path (4 concurrent global loads in flight -> 4x MLP!)
        for (; t + 4 <= t_end; t += 4) {
            const float u0 = to_f32(__ldg(in_base + static_cast<size_t>(t + 0) * in_stride + in_col));
            const float u1 = to_f32(__ldg(in_base + static_cast<size_t>(t + 1) * in_stride + in_col));
            const float u2 = to_f32(__ldg(in_base + static_cast<size_t>(t + 2) * in_stride + in_col));
            const float u3 = to_f32(__ldg(in_base + static_cast<size_t>(t + 3) * in_stride + in_col));

            const float a0 = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, u0, b))));
            const float a1 = fmaf(w0, s1, fmaf(w1, s2, fmaf(w2, u0, fmaf(w3, u1, b))));
            const float a2 = fmaf(w0, s2, fmaf(w1, u0, fmaf(w2, u1, fmaf(w3, u2, b))));
            const float a3 = fmaf(w0, u0, fmaf(w1, u1, fmaf(w2, u2, fmaf(w3, u3, b))));

            out_base[static_cast<size_t>(t + 0) * out_stride + out_col] = from_f32<OutT>(silu_f32(a0));
            out_base[static_cast<size_t>(t + 1) * out_stride + out_col] = from_f32<OutT>(silu_f32(a1));
            out_base[static_cast<size_t>(t + 2) * out_stride + out_col] = from_f32<OutT>(silu_f32(a2));
            out_base[static_cast<size_t>(t + 3) * out_stride + out_col] = from_f32<OutT>(silu_f32(a3));

            s0 = u1;
            s1 = u2;
            s2 = u3;
        }
    }
    for (; t < t_end; ++t) {
        const float u = to_f32(__ldg(in_base + static_cast<size_t>(t) * in_stride + in_col));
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

    // Race-free `conv_state_out` write: ONLY `tile_y == 0` writes final state (after its own `conv_state_in` reads!).
    // Requires `T >= 3` (guaranteed by wrapper dispatching tiled kernel only for `T >= 32`).
    if (tile_y == 0 && conv_state_out != nullptr) {
        const float f0 = to_f32(__ldg(in_base + static_cast<size_t>(T - 3) * in_stride + in_col));
        const float f1 = to_f32(__ldg(in_base + static_cast<size_t>(T - 2) * in_stride + in_col));
        const float f2 = to_f32(__ldg(in_base + static_cast<size_t>(T - 1) * in_stride + in_col));
        conv_state_out[static_cast<size_t>(0) * d_tot + c] = from_f32<StateT>(f0);
        conv_state_out[static_cast<size_t>(1) * d_tot + c] = from_f32<StateT>(f1);
        conv_state_out[static_cast<size_t>(2) * d_tot + c] = from_f32<StateT>(f2);
    }

    nemo_pdl_trigger();
}

// Wave N5: Vectorized `vec4` (4 channels/thread: `uint2` half4 load + `float4` 128-bit store!) T-Tiled Conv1d+SiLU!
// Grid `dim3(cdiv(d_tot/4, 128), cdiv(T, T_TILE))` = `(33, 32) = 1,056` CTAs @ T=2048 (`100%` GPU, 128-bit STG.E.128!),
// 0-ULP exact parity, and 100% race-free when `conv_state_in == conv_state_out` (ONLY `tile_y == 0` touches state!).
template <typename InT, typename ConvWT, typename StateT, typename OutT, int T_TILE = 64>
__global__ __launch_bounds__(128, 2)
void gdp_causal_conv1d_silu_k4_tiled_vec4_kernel(
    const InT* __restrict__ q_raw,
    const InT* __restrict__ k_raw,
    const InT* __restrict__ v_raw,
    const ConvWT* __restrict__ conv_w,
    const float* __restrict__ conv_bias,
    const StateT* __restrict__ conv_state_in,
    StateT* __restrict__ conv_state_out,
    OutT* __restrict__ q_out,
    OutT* __restrict__ k_out,
    OutT* __restrict__ v_out,
    int T, int d_q, int d_k, int d_v
) {
    static_assert(T_TILE >= 4, "T_TILE must be >= 4");
    const int d_tot = d_q + d_k + d_v;
    const int c0    = (static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x)) * 4;
    const int tile_y = static_cast<int>(blockIdx.y);
    const int t_start = tile_y * T_TILE;
    if (c0 + 4 > d_tot || t_start >= T) {
        nemo_pdl_trigger();
        return;
    }
    const int t_end = (t_start + T_TILE < T) ? (t_start + T_TILE) : T;

    // Load 4 channels' K=4 weights (4x4 = 16 floats) + bias into registers BEFORE pdl_wait()!
    const float4 w0 = make_float4(
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 0) * 4 + 0)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 1) * 4 + 0)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 2) * 4 + 0)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 3) * 4 + 0)));
    const float4 w1 = make_float4(
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 0) * 4 + 1)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 1) * 4 + 1)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 2) * 4 + 1)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 3) * 4 + 1)));
    const float4 w2 = make_float4(
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 0) * 4 + 2)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 1) * 4 + 2)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 2) * 4 + 2)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 3) * 4 + 2)));
    const float4 w3 = make_float4(
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 0) * 4 + 3)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 1) * 4 + 3)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 2) * 4 + 3)),
        to_f32(__ldg(conv_w + static_cast<size_t>(c0 + 3) * 4 + 3)));
    const float4 bv = (conv_bias != nullptr)
        ? *reinterpret_cast<const float4*>(conv_bias + c0)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const InT* in_base = q_raw;
    int in_stride = d_tot;
    int in_col = c0;
    if (k_raw != nullptr) {
        if (c0 < d_q) {
            in_base = q_raw; in_stride = d_q; in_col = c0;
        } else if (c0 < d_q + d_k) {
            in_base = k_raw; in_stride = d_k; in_col = c0 - d_q;
        } else {
            in_base = v_raw; in_stride = d_v; in_col = c0 - d_q - d_k;
        }
    }

    OutT* out_base = q_out;
    int out_stride = d_tot;
    int out_col = c0;
    if (k_out != nullptr) {
        if (c0 < d_q) {
            out_base = q_out; out_stride = d_q; out_col = c0;
        } else if (c0 < d_q + d_k) {
            out_base = k_out; out_stride = d_k; out_col = c0 - d_q;
        } else {
            out_base = v_out; out_stride = d_v; out_col = c0 - d_q - d_k;
        }
    }

    nemo_pdl_wait();

    float4 s0, s1, s2;
    if (tile_y == 0) {
        if (conv_state_in != nullptr) {
            s0 = wr_load4_f32(conv_state_in + static_cast<size_t>(0) * d_tot + c0);
            s1 = wr_load4_f32(conv_state_in + static_cast<size_t>(1) * d_tot + c0);
            s2 = wr_load4_f32(conv_state_in + static_cast<size_t>(2) * d_tot + c0);
        } else {
            s0 = make_float4(0.f, 0.f, 0.f, 0.f); s1 = s0; s2 = s0;
        }
    } else {
        s0 = wr_load4_f32(in_base + static_cast<size_t>(t_start - 3) * in_stride + in_col);
        s1 = wr_load4_f32(in_base + static_cast<size_t>(t_start - 2) * in_stride + in_col);
        s2 = wr_load4_f32(in_base + static_cast<size_t>(t_start - 1) * in_stride + in_col);
    }

    for (int t = t_start; t < t_end; ++t) {
        const float4 u = wr_load4_f32(in_base + static_cast<size_t>(t) * in_stride + in_col);
        const float r0 = silu_f32(fmaf(w0.x, s0.x, fmaf(w1.x, s1.x, fmaf(w2.x, s2.x, fmaf(w3.x, u.x, bv.x)))));
        const float r1 = silu_f32(fmaf(w0.y, s0.y, fmaf(w1.y, s1.y, fmaf(w2.y, s2.y, fmaf(w3.y, u.y, bv.y)))));
        const float r2 = silu_f32(fmaf(w0.z, s0.z, fmaf(w1.z, s1.z, fmaf(w2.z, s2.z, fmaf(w3.z, u.z, bv.z)))));
        const float r3 = silu_f32(fmaf(w0.w, s0.w, fmaf(w1.w, s1.w, fmaf(w2.w, s2.w, fmaf(w3.w, u.w, bv.w)))));
        wr_store4_f32(out_base + static_cast<size_t>(t) * out_stride + out_col, r0, r1, r2, r3);
        s0 = s1;
        s1 = s2;
        s2 = u;
    }

    if (tile_y == 0 && conv_state_out != nullptr) {
        const float4 f0 = wr_load4_f32(in_base + static_cast<size_t>(T - 3) * in_stride + in_col);
        const float4 f1 = wr_load4_f32(in_base + static_cast<size_t>(T - 2) * in_stride + in_col);
        const float4 f2 = wr_load4_f32(in_base + static_cast<size_t>(T - 1) * in_stride + in_col);
        wr_store4_f32(conv_state_out + static_cast<size_t>(0) * d_tot + c0, f0.x, f0.y, f0.z, f0.w);
        wr_store4_f32(conv_state_out + static_cast<size_t>(1) * d_tot + c0, f1.x, f1.y, f1.z, f1.w);
        wr_store4_f32(conv_state_out + static_cast<size_t>(2) * d_tot + c0, f2.x, f2.y, f2.z, f2.w);
    }
    nemo_pdl_trigger();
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
    if (T <= 0) return;
    const int d_tot = d_q + d_k + d_v;
    const bool vec4_ok = (conv_state_snap == nullptr) && ((d_q & 3) == 0) && ((d_k & 3) == 0) && ((d_v & 3) == 0);
    if (T >= 128 && vec4_ok) {
        constexpr int kTile = 64;
        dim3 grid(((d_tot >> 2) + 127) / 128, (T + kTile - 1) / kTile);
        nemo_launch_pdl(
            grid, dim3(128), 0, stream,
            gdp_causal_conv1d_silu_k4_tiled_vec4_kernel<InT, ConvWT, StateT, OutT, kTile>,
            q_raw, k_raw, v_raw, conv_w, conv_bias,
            conv_state_in, conv_state_out,
            q_out, k_out, v_out, T, d_q, d_k, d_v);
    } else if (T >= 128) {
        constexpr int kTile = 128;
        dim3 grid((d_tot + 255) / 256, (T + kTile - 1) / kTile);
        nemo_launch_pdl(
            grid, dim3(256), 0, stream,
            gdp_causal_conv1d_silu_k4_tiled_kernel<InT, ConvWT, StateT, OutT, kTile>,
            q_raw, k_raw, v_raw, conv_w, conv_bias,
            conv_state_in, conv_state_out, conv_state_snap,
            q_out, k_out, v_out, T, d_q, d_k, d_v);
    } else if (T >= 32) {
        constexpr int kTile = 32;
        dim3 grid((d_tot + 255) / 256, (T + kTile - 1) / kTile);
        nemo_launch_pdl(
            grid, dim3(256), 0, stream,
            gdp_causal_conv1d_silu_k4_tiled_kernel<InT, ConvWT, StateT, OutT, kTile>,
            q_raw, k_raw, v_raw, conv_w, conv_bias,
            conv_state_in, conv_state_out, conv_state_snap,
            q_out, k_out, v_out, T, d_q, d_k, d_v);
    } else {
        const int grid = (d_tot + 127) / 128;
        nemo_launch_pdl(
            dim3(grid), dim3(128), 0, stream,
            gdp_causal_conv1d_silu_k4_kernel<InT, ConvWT, StateT, OutT, 128>,
            q_raw, k_raw, v_raw, conv_w, conv_bias,
            conv_state_in, conv_state_out, conv_state_snap,
            q_out, k_out, v_out, T, d_q, d_k, d_v);
    }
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

    const float neg_exp_a = -expf(A_log[h]);
    const float dt_b      = dt_bias[h];
    constexpr float q_scale = 0.08838834764831845f; // 128^-0.5

    // Preload read-only o_norm weights for warp 0 BEFORE pdl_wait()!
    const float ow0 = (warp == 0) ? o_norm_w[static_cast<size_t>(h) * DV + lane]      : 0.0f;
    const float ow1 = (warp == 0) ? o_norm_w[static_cast<size_t>(h) * DV + lane + 32] : 0.0f;

    nemo_pdl_wait();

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

    nemo_pdl_trigger();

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

// Wave N5: Lean T=1 GDP Decode Kernels (<= 64 regs, 256 threads/CTA, ZERO cluster co-scheduling tax!)
// Solves Wave N4 2.61x MoE SM-contention explosion (`bx=512 r=94` -> 48K regs/CTA blocked MoE co-residency!):
//   - Variant A (`gdp_decode_fused_t1_2pass_kernel`): 24 CTAs x 256 thr, 2 passes x 32 Dv rows, <= 56 regs (14K regs/CTA).
//   - Variant B (`gdp_decode_fused_t1_dvsplit_nocluster_kernel<N_SLICES>`): 48 (2-split) or 96 (4-split) CTAs x 256 thr,
//     <= 48 regs (12K regs/CTA = 18% of SM!), ZERO cluster sync, deterministic fixed-order last-CTA `o_norm` via L2-hot BSS!
static constexpr int kGdpT1MaxH = 32;
static __device__ alignas(16) float    g_gdp_t1_u[kGdpT1MaxH][64];    // 8 KiB L2-hot
static __device__ alignas(16) float    g_gdp_t1_ssq[kGdpT1MaxH][8];   // 1 KiB L2-hot (supports N_SLICES=2,4,8!)
static __device__ alignas(16) uint32_t g_gdp_t1_done[kGdpT1MaxH];     // 128 B zero-initialized BSS

template <typename QkvT, typename GateT, typename OutT, int DK = 128, int DV = 64, int P_HH = 3>
__global__ __launch_bounds__(256, 3)
void gdp_decode_fused_t1_2pass_kernel(
    const QkvT* __restrict__ q_tilde,     // [1, H, DK]
    const QkvT* __restrict__ k_tilde,     // [1, H, P_HH, DK]
    const QkvT* __restrict__ v_tilde,     // [1, H, P_HH, DV]
    const GateT* __restrict__ z_gate,     // [1, H, DV]
    const GateT* __restrict__ b_raw,      // [1, H, P_HH]
    const GateT* __restrict__ a_raw,      // [1, H]
    const float* __restrict__ A_log,      // [H] FP32
    const float* __restrict__ dt_bias,    // [H] FP32
    const float* __restrict__ o_norm_w,   // [H, DV] FP32
    const float* __restrict__ S_in,       // [H, DV, DK] FP32 (may be nullptr)
    float* __restrict__ S_out,            // [H, DV, DK] FP32 (may alias S_in; may be nullptr)
    float* __restrict__ S_snap,           // optional [1, H, DV, DK] FP32
    OutT* __restrict__ out,               // [1, H, DV]
    int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "gdp_decode_fused_t1_2pass_kernel requires Dk=128, Dv=64, P=3");
    const int h = static_cast<int>(blockIdx.x);
    if (h >= H) {
        nemo_pdl_trigger();
        return;
    }

    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int warp  = tid >> 5;                      // 0..7
    const int lane  = tid & 31;                      // 0..31
    const int v_loc = tid >> 3;                      // 0..31 (32 rows/pass)
    const int k_grp = tid & 7;                       // 0..7 (8 threads/row x 16 cols/thread)

    const float neg_exp_a = -expf(__ldg(A_log + h));
    const float dt_b      = __ldg(dt_bias + h);
    constexpr float q_scale = 0.08838834764831845f; // 128^-0.5
    const float ow0 = (warp == 0) ? __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane)      : 0.0f;
    const float ow1 = (warp == 0) ? __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane + 32) : 0.0f;

    __shared__ alignas(16) float sh_q[DK];
    __shared__ alignas(16) float sh_k[P_HH][DK];
    __shared__ alignas(16) float sh_v[P_HH][DV];
    __shared__ alignas(16) float sh_o[DV];
    __shared__ float sh_beta[P_HH];
    __shared__ float sh_decay;

    nemo_pdl_wait();

    if (warp < 4) {
        const QkvT* src = (warp == 0)
            ? (q_tilde + static_cast<size_t>(h) * DK)
            : (k_tilde + (static_cast<size_t>(h) * P_HH + (warp - 1)) * DK);
        float x0, x1, x2, x3;
        if constexpr (std::is_same_v<QkvT, float>) {
            const float4 xv = *reinterpret_cast<const float4*>(src + lane * 4);
            x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
        } else {
            x0 = to_f32(src[lane * 4 + 0]); x1 = to_f32(src[lane * 4 + 1]);
            x2 = to_f32(src[lane * 4 + 2]); x3 = to_f32(src[lane * 4 + 3]);
        }
        float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss + 1e-6f) * ((warp == 0) ? q_scale : 1.0f);
        float* dst = (warp == 0) ? sh_q : sh_k[warp - 1];
        *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
    } else if (warp == 4) {
        const QkvT* vbase = v_tilde + static_cast<size_t>(h) * P_HH * DV;
        #pragma unroll
        for (int p = 0; p < P_HH; ++p) {
            sh_v[p][lane]      = to_f32(vbase[p * DV + lane]);
            sh_v[p][lane + 32] = to_f32(vbase[p * DV + lane + 32]);
        }
        if (lane < P_HH) {
            sh_beta[lane] = sigmoid_f32(to_f32(b_raw[static_cast<size_t>(h) * P_HH + lane]));
        }
        if (lane == 0) {
            float gv = neg_exp_a * softplus_f32(to_f32(a_raw[h]) + dt_b);
            if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
            sh_decay = expf(gv);
        }
    }
    __syncthreads();

    const float decay = sh_decay;
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int v_row = pass * 32 + v_loc;
        const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;

        float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 s1 = s0, s2 = s0, s3 = s0;
        if (S_in != nullptr) {
            s0 = *reinterpret_cast<const float4*>(S_in + row_s_off + 0);
            s1 = *reinterpret_cast<const float4*>(S_in + row_s_off + 32);
            s2 = *reinterpret_cast<const float4*>(S_in + row_s_off + 64);
            s3 = *reinterpret_cast<const float4*>(S_in + row_s_off + 96);
        }
        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

        #pragma unroll 1
        for (int p = 0; p < P_HH; ++p) {
            const float* kp = sh_k[p] + k_grp * 4;
            float pred = 0.0f;
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 0);
                pred = fmaf(s0.x, kv.x, pred); pred = fmaf(s0.y, kv.y, pred);
                pred = fmaf(s0.z, kv.z, pred); pred = fmaf(s0.w, kv.w, pred);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 32);
                pred = fmaf(s1.x, kv.x, pred); pred = fmaf(s1.y, kv.y, pred);
                pred = fmaf(s1.z, kv.z, pred); pred = fmaf(s1.w, kv.w, pred);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 64);
                pred = fmaf(s2.x, kv.x, pred); pred = fmaf(s2.y, kv.y, pred);
                pred = fmaf(s2.z, kv.z, pred); pred = fmaf(s2.w, kv.w, pred);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 96);
                pred = fmaf(s3.x, kv.x, pred); pred = fmaf(s3.y, kv.y, pred);
                pred = fmaf(s3.z, kv.z, pred); pred = fmaf(s3.w, kv.w, pred);
            }
            pred += __shfl_xor_sync(0xffffffffu, pred, 4);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);

            const float delta = (sh_v[p][v_row] - pred) * sh_beta[p];
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 0);
                s0.x = fmaf(delta, kv.x, s0.x); s0.y = fmaf(delta, kv.y, s0.y);
                s0.z = fmaf(delta, kv.z, s0.z); s0.w = fmaf(delta, kv.w, s0.w);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 32);
                s1.x = fmaf(delta, kv.x, s1.x); s1.y = fmaf(delta, kv.y, s1.y);
                s1.z = fmaf(delta, kv.z, s1.z); s1.w = fmaf(delta, kv.w, s1.w);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 64);
                s2.x = fmaf(delta, kv.x, s2.x); s2.y = fmaf(delta, kv.y, s2.y);
                s2.z = fmaf(delta, kv.z, s2.z); s2.w = fmaf(delta, kv.w, s2.w);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 96);
                s3.x = fmaf(delta, kv.x, s3.x); s3.y = fmaf(delta, kv.y, s3.y);
                s3.z = fmaf(delta, kv.z, s3.z); s3.w = fmaf(delta, kv.w, s3.w);
            }
        }

        const float* qp = sh_q + k_grp * 4;
        float ov = 0.0f;
        {
            const float4 qv = *reinterpret_cast<const float4*>(qp + 0);
            ov = fmaf(s0.x, qv.x, ov); ov = fmaf(s0.y, qv.y, ov);
            ov = fmaf(s0.z, qv.z, ov); ov = fmaf(s0.w, qv.w, ov);
        }
        {
            const float4 qv = *reinterpret_cast<const float4*>(qp + 32);
            ov = fmaf(s1.x, qv.x, ov); ov = fmaf(s1.y, qv.y, ov);
            ov = fmaf(s1.z, qv.z, ov); ov = fmaf(s1.w, qv.w, ov);
        }
        {
            const float4 qv = *reinterpret_cast<const float4*>(qp + 64);
            ov = fmaf(s2.x, qv.x, ov); ov = fmaf(s2.y, qv.y, ov);
            ov = fmaf(s2.z, qv.z, ov); ov = fmaf(s2.w, qv.w, ov);
        }
        {
            const float4 qv = *reinterpret_cast<const float4*>(qp + 96);
            ov = fmaf(s3.x, qv.x, ov); ov = fmaf(s3.y, qv.y, ov);
            ov = fmaf(s3.z, qv.z, ov); ov = fmaf(s3.w, qv.w, ov);
        }
        ov += __shfl_xor_sync(0xffffffffu, ov, 4);
        ov += __shfl_xor_sync(0xffffffffu, ov, 2);
        ov += __shfl_xor_sync(0xffffffffu, ov, 1);

        if (k_grp == 0) {
            const float zv = to_f32(z_gate[static_cast<size_t>(h) * DV + v_row]);
            sh_o[v_row] = ov * silu_f32(zv);
        }
        if (S_out != nullptr) {
            *reinterpret_cast<float4*>(S_out + row_s_off + 0)  = s0;
            *reinterpret_cast<float4*>(S_out + row_s_off + 32) = s1;
            *reinterpret_cast<float4*>(S_out + row_s_off + 64) = s2;
            *reinterpret_cast<float4*>(S_out + row_s_off + 96) = s3;
        }
        if (S_snap != nullptr) {
            st_global_cs_f4(S_snap + row_s_off + 0,  s0);
            st_global_cs_f4(S_snap + row_s_off + 32, s1);
            st_global_cs_f4(S_snap + row_s_off + 64, s2);
            st_global_cs_f4(S_snap + row_s_off + 96, s3);
        }
    }
    __syncthreads();

    if (warp == 0) {
        const float u0 = sh_o[lane];
        const float u1 = sh_o[lane + 32];
        float ssq = fmaf(u0, u0, u1 * u1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        const float inv_rms = rsqrtf(ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
        const size_t o_base = static_cast<size_t>(h) * DV;
        out[o_base + lane]      = from_f32<OutT>(u0 * inv_rms * ow0);
        out[o_base + lane + 32] = from_f32<OutT>(u1 * inv_rms * ow1);
    }
    nemo_pdl_trigger();
}

template <typename QkvT, typename GateT, typename OutT, int N_SLICES = 4, int DK = 128, int DV = 64, int P_HH = 3>
__global__ __launch_bounds__((N_SLICES == 8) ? 128 : 256, 4)
void gdp_decode_fused_t1_dvsplit_nocluster_kernel(
    const QkvT* __restrict__ q_tilde,     // [1, H, DK]
    const QkvT* __restrict__ k_tilde,     // [1, H, P_HH, DK]
    const QkvT* __restrict__ v_tilde,     // [1, H, P_HH, DV]
    const GateT* __restrict__ z_gate,     // [1, H, DV]
    const GateT* __restrict__ b_raw,      // [1, H, P_HH]
    const GateT* __restrict__ a_raw,      // [1, H]
    const float* __restrict__ A_log,      // [H] FP32
    const float* __restrict__ dt_bias,    // [H] FP32
    const float* __restrict__ o_norm_w,   // [H, DV] FP32
    const float* __restrict__ S_in,       // [H, DV, DK] FP32 (may be nullptr)
    float* __restrict__ S_out,            // [H, DV, DK] FP32 (may alias S_in; may be nullptr)
    float* __restrict__ S_snap,           // optional [1, H, DV, DK] FP32
    OutT* __restrict__ out,               // [1, H, DV]
    int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "gdp_decode_fused_t1_dvsplit_nocluster_kernel requires Dk=128, Dv=64, P=3");
    static_assert(N_SLICES == 2 || N_SLICES == 4 || N_SLICES == 8, "N_SLICES must be 2, 4, or 8");
    constexpr int DV_SLICE = DV / N_SLICES; // 32, 16, or 8

    const int v_slice = static_cast<int>(blockIdx.x); // 0..N_SLICES-1
    const int h       = static_cast<int>(blockIdx.y); // 0..H-1
    if (h >= H || h >= kGdpT1MaxH) {
        nemo_pdl_trigger();
        return;
    }
    const int v_base  = v_slice * DV_SLICE;

    const int tid     = static_cast<int>(threadIdx.x); // 0..127 (N_SLICES=8) or 0..255
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int v_local = (N_SLICES >= 4) ? (tid >> 4) : (tid >> 3);
    const int k_grp   = (N_SLICES >= 4) ? (tid & 15) : (tid & 7);
    const int v_row   = v_base + v_local;

    const float neg_exp_a = -expf(__ldg(A_log + h));
    const float dt_b      = __ldg(dt_bias + h);
    constexpr float q_scale = 0.08838834764831845f; // 128^-0.5

    __shared__ alignas(16) float sh_q[DK];
    __shared__ alignas(16) float sh_k[P_HH][DK];
    __shared__ alignas(16) float sh_v[P_HH][DV_SLICE];
    __shared__ alignas(16) float sh_u[DV_SLICE];
    __shared__ float sh_beta[P_HH];
    __shared__ float sh_decay;
    __shared__ int   sh_is_last;

    nemo_pdl_wait();

    if (warp < 4) {
        const QkvT* src = (warp == 0)
            ? (q_tilde + static_cast<size_t>(h) * DK)
            : (k_tilde + (static_cast<size_t>(h) * P_HH + (warp - 1)) * DK);
        float x0, x1, x2, x3;
        if constexpr (std::is_same_v<QkvT, float>) {
            const float4 xv = *reinterpret_cast<const float4*>(src + lane * 4);
            x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
        } else {
            x0 = to_f32(src[lane * 4 + 0]); x1 = to_f32(src[lane * 4 + 1]);
            x2 = to_f32(src[lane * 4 + 2]); x3 = to_f32(src[lane * 4 + 3]);
        }
        float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss + 1e-6f) * ((warp == 0) ? q_scale : 1.0f);
        float* dst = (warp == 0) ? sh_q : sh_k[warp - 1];
        *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
    }
    if constexpr (N_SLICES == 8) {
        if (tid < 24) {
            const int p  = tid >> 3;
            const int vl = tid & 7;
            sh_v[p][vl] = to_f32(v_tilde[(static_cast<size_t>(h) * P_HH + p) * DV + v_base + vl]);
        } else if (tid < 27) {
            const int c = tid - 24;
            sh_beta[c] = sigmoid_f32(to_f32(b_raw[static_cast<size_t>(h) * P_HH + c]));
        } else if (tid == 27) {
            float gv = neg_exp_a * softplus_f32(to_f32(a_raw[h]) + dt_b);
            if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
            sh_decay = expf(gv);
        }
    } else if (warp == 4) {
        const QkvT* vbase = v_tilde + static_cast<size_t>(h) * P_HH * DV + v_base;
        if constexpr (N_SLICES == 4) {
            if (lane < 16) {
                #pragma unroll
                for (int p = 0; p < P_HH; ++p) sh_v[p][lane] = to_f32(vbase[p * DV + lane]);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < P_HH; ++p) sh_v[p][lane] = to_f32(vbase[p * DV + lane]);
        }
        if (lane < P_HH) {
            sh_beta[lane] = sigmoid_f32(to_f32(b_raw[static_cast<size_t>(h) * P_HH + lane]));
        }
        if (lane == 0) {
            float gv = neg_exp_a * softplus_f32(to_f32(a_raw[h]) + dt_b);
            if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
            sh_decay = expf(gv);
        }
    }

    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;
    float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s1 = s0;
    float4 s2 = s0, s3 = s0;
    if (S_in != nullptr) {
        if constexpr (N_SLICES >= 4) {
            s0 = *reinterpret_cast<const float4*>(S_in + row_s_off + 0);
            s1 = *reinterpret_cast<const float4*>(S_in + row_s_off + 64);
        } else {
            s0 = *reinterpret_cast<const float4*>(S_in + row_s_off + 0);
            s1 = *reinterpret_cast<const float4*>(S_in + row_s_off + 32);
            s2 = *reinterpret_cast<const float4*>(S_in + row_s_off + 64);
            s3 = *reinterpret_cast<const float4*>(S_in + row_s_off + 96);
        }
    }
    __syncthreads();

    const float decay = sh_decay;
    s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
    s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
    if constexpr (N_SLICES == 2) {
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;
    }

    #pragma unroll
    for (int p = 0; p < P_HH; ++p) {
        const float* kp = sh_k[p] + k_grp * 4;
        float pred = 0.0f;
        if constexpr (N_SLICES >= 4) {
            const float4 k0 = *reinterpret_cast<const float4*>(kp + 0);
            const float4 k1 = *reinterpret_cast<const float4*>(kp + 64);
            pred = fmaf(s0.x, k0.x, pred); pred = fmaf(s0.y, k0.y, pred);
            pred = fmaf(s0.z, k0.z, pred); pred = fmaf(s0.w, k0.w, pred);
            pred = fmaf(s1.x, k1.x, pred); pred = fmaf(s1.y, k1.y, pred);
            pred = fmaf(s1.z, k1.z, pred); pred = fmaf(s1.w, k1.w, pred);
            pred += __shfl_xor_sync(0xffffffffu, pred, 8);
            pred += __shfl_xor_sync(0xffffffffu, pred, 4);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            const float delta = (sh_v[p][v_local] - pred) * sh_beta[p];
            s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
            s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
            s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
            s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
        } else {
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 0);
                pred = fmaf(s0.x, kv.x, pred); pred = fmaf(s0.y, kv.y, pred);
                pred = fmaf(s0.z, kv.z, pred); pred = fmaf(s0.w, kv.w, pred);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 32);
                pred = fmaf(s1.x, kv.x, pred); pred = fmaf(s1.y, kv.y, pred);
                pred = fmaf(s1.z, kv.z, pred); pred = fmaf(s1.w, kv.w, pred);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 64);
                pred = fmaf(s2.x, kv.x, pred); pred = fmaf(s2.y, kv.y, pred);
                pred = fmaf(s2.z, kv.z, pred); pred = fmaf(s2.w, kv.w, pred);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 96);
                pred = fmaf(s3.x, kv.x, pred); pred = fmaf(s3.y, kv.y, pred);
                pred = fmaf(s3.z, kv.z, pred); pred = fmaf(s3.w, kv.w, pred);
            }
            pred += __shfl_xor_sync(0xffffffffu, pred, 4);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            const float delta = (sh_v[p][v_local] - pred) * sh_beta[p];
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 0);
                s0.x = fmaf(delta, kv.x, s0.x); s0.y = fmaf(delta, kv.y, s0.y);
                s0.z = fmaf(delta, kv.z, s0.z); s0.w = fmaf(delta, kv.w, s0.w);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 32);
                s1.x = fmaf(delta, kv.x, s1.x); s1.y = fmaf(delta, kv.y, s1.y);
                s1.z = fmaf(delta, kv.z, s1.z); s1.w = fmaf(delta, kv.w, s1.w);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 64);
                s2.x = fmaf(delta, kv.x, s2.x); s2.y = fmaf(delta, kv.y, s2.y);
                s2.z = fmaf(delta, kv.z, s2.z); s2.w = fmaf(delta, kv.w, s2.w);
            }
            {
                const float4 kv = *reinterpret_cast<const float4*>(kp + 96);
                s3.x = fmaf(delta, kv.x, s3.x); s3.y = fmaf(delta, kv.y, s3.y);
                s3.z = fmaf(delta, kv.z, s3.z); s3.w = fmaf(delta, kv.w, s3.w);
            }
        }
    }

    const float* qp = sh_q + k_grp * 4;
    float ov = 0.0f;
    if constexpr (N_SLICES >= 4) {
        const float4 q0 = *reinterpret_cast<const float4*>(qp + 0);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 64);
        ov = fmaf(s0.x, q0.x, ov); ov = fmaf(s0.y, q0.y, ov);
        ov = fmaf(s0.z, q0.z, ov); ov = fmaf(s0.w, q0.w, ov);
        ov = fmaf(s1.x, q1.x, ov); ov = fmaf(s1.y, q1.y, ov);
        ov = fmaf(s1.z, q1.z, ov); ov = fmaf(s1.w, q1.w, ov);
        ov += __shfl_xor_sync(0xffffffffu, ov, 8);
        ov += __shfl_xor_sync(0xffffffffu, ov, 4);
        ov += __shfl_xor_sync(0xffffffffu, ov, 2);
        ov += __shfl_xor_sync(0xffffffffu, ov, 1);
    } else {
        {
            const float4 qv = *reinterpret_cast<const float4*>(qp + 0);
            ov = fmaf(s0.x, qv.x, ov); ov = fmaf(s0.y, qv.y, ov);
            ov = fmaf(s0.z, qv.z, ov); ov = fmaf(s0.w, qv.w, ov);
        }
        {
            const float4 qv = *reinterpret_cast<const float4*>(qp + 32);
            ov = fmaf(s1.x, qv.x, ov); ov = fmaf(s1.y, qv.y, ov);
            ov = fmaf(s1.z, qv.z, ov); ov = fmaf(s1.w, qv.w, ov);
        }
        {
            const float4 qv = *reinterpret_cast<const float4*>(qp + 64);
            ov = fmaf(s2.x, qv.x, ov); ov = fmaf(s2.y, qv.y, ov);
            ov = fmaf(s2.z, qv.z, ov); ov = fmaf(s2.w, qv.w, ov);
        }
        {
            const float4 qv = *reinterpret_cast<const float4*>(qp + 96);
            ov = fmaf(s3.x, qv.x, ov); ov = fmaf(s3.y, qv.y, ov);
            ov = fmaf(s3.z, qv.z, ov); ov = fmaf(s3.w, qv.w, ov);
        }
        ov += __shfl_xor_sync(0xffffffffu, ov, 4);
        ov += __shfl_xor_sync(0xffffffffu, ov, 2);
        ov += __shfl_xor_sync(0xffffffffu, ov, 1);
    }

    if (k_grp == 0) {
        const float u_val = ov * silu_f32(to_f32(z_gate[static_cast<size_t>(h) * DV + v_row]));
        sh_u[v_local] = u_val;
        g_gdp_t1_u[h][v_row] = u_val;
    }

    if (S_out != nullptr) {
        if constexpr (N_SLICES >= 4) {
            *reinterpret_cast<float4*>(S_out + row_s_off + 0)  = s0;
            *reinterpret_cast<float4*>(S_out + row_s_off + 64) = s1;
        } else {
            *reinterpret_cast<float4*>(S_out + row_s_off + 0)  = s0;
            *reinterpret_cast<float4*>(S_out + row_s_off + 32) = s1;
            *reinterpret_cast<float4*>(S_out + row_s_off + 64) = s2;
            *reinterpret_cast<float4*>(S_out + row_s_off + 96) = s3;
        }
    }
    if (S_snap != nullptr) {
        if constexpr (N_SLICES >= 4) {
            st_global_cs_f4(S_snap + row_s_off + 0,  s0);
            st_global_cs_f4(S_snap + row_s_off + 64, s1);
        } else {
            st_global_cs_f4(S_snap + row_s_off + 0,  s0);
            st_global_cs_f4(S_snap + row_s_off + 32, s1);
            st_global_cs_f4(S_snap + row_s_off + 64, s2);
            st_global_cs_f4(S_snap + row_s_off + 96, s3);
        }
    }
    __syncthreads();

    if (warp == 0) {
        float ss = (lane < DV_SLICE) ? (sh_u[lane] * sh_u[lane]) : 0.0f;
        #pragma unroll
        for (int o = (DV_SLICE >> 1); o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) {
            g_gdp_t1_ssq[h][v_slice] = ss;
            __threadfence();
            const uint32_t prev = atomicAdd(&g_gdp_t1_done[h], 1u);
            sh_is_last = (prev == static_cast<uint32_t>(N_SLICES - 1)) ? 1 : 0;
        }
        __syncwarp();
        if (sh_is_last) {
            if (lane == 0) g_gdp_t1_done[h] = 0u;
            // Fixed ascending slice order -> 100% deterministic `diff_bits=0`!
            float tot_ssq = __ldcg(&g_gdp_t1_ssq[h][0]) + __ldcg(&g_gdp_t1_ssq[h][1]);
            if constexpr (N_SLICES >= 4) {
                tot_ssq += __ldcg(&g_gdp_t1_ssq[h][2]) + __ldcg(&g_gdp_t1_ssq[h][3]);
            }
            if constexpr (N_SLICES == 8) {
                tot_ssq += __ldcg(&g_gdp_t1_ssq[h][4]) + __ldcg(&g_gdp_t1_ssq[h][5])
                         + __ldcg(&g_gdp_t1_ssq[h][6]) + __ldcg(&g_gdp_t1_ssq[h][7]);
            }
            const float inv_rms = rsqrtf(tot_ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
            const float u0 = __ldcg(&g_gdp_t1_u[h][lane]);
            const float u1 = __ldcg(&g_gdp_t1_u[h][lane + 32]);
            const float ow0 = __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane);
            const float ow1 = __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane + 32);
            const size_t o_base = static_cast<size_t>(h) * DV;
            out[o_base + lane]      = from_f32<OutT>(u0 * inv_rms * ow0);
            out[o_base + lane + 32] = from_f32<OutT>(u1 * inv_rms * ow1);
        }
    }
    nemo_pdl_trigger();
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
    if (T == 1 && H <= kGdpT1MaxH) {
        // Wave N5: Non-cluster 96-CTA Dv-split (<= 48 regs, 256 thr, 12K regs/CTA) co-resides cleanly with MoE!
        nemo_launch_pdl(
            dim3(4, H), dim3(256), 0, stream,
            gdp_decode_fused_t1_dvsplit_nocluster_kernel<QkvT, GateT, OutT, 4, 128, 64, 3>,
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, S_in, S_out, S_snap, out,
            H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
    } else if (T == 1) {
        nemo_launch_pdl(
            dim3(H), dim3(256), 0, stream,
            gdp_decode_fused_t1_2pass_kernel<QkvT, GateT, OutT, 128, 64, 3>,
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, S_in, S_out, S_snap, out,
            H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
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

static constexpr int kGdpPrefillChunkT32 = 32;
static constexpr int kGdpPrefillChunkL32 = 96; // 32 * 3
static constexpr float kGdpKsInvScale = 32767.0f;
static constexpr float kGdpKsScale    = 1.0f / 32767.0f;
static constexpr float kGdpQInvScale  = 32767.0f * 8.0f;  // |Qs|, |QK| < 128^-0.5 = 0.0884 < 0.125
static constexpr float kGdpQScale     = 0.125f / 32767.0f;

// Compact CT=32 WY workspace (-81 MiB @ T=2048 vs FP32 CT=16, <6.5e-4 & >1ulp=0 & S<7e-5 parity!):
//   - Big matrices (UT, W, KnT) in 2 B/elem: per-row 15-bit int16 UT, FP16 W & KnT (coalesced uint4!)
//   - Small matrices (Qs[32,128], QK[32,96]) in exact FP32 (coalesced float4, zero Q/QK quant noise!)
struct GdpPrefillWorkspaceF16 {
    int16_t* UT;      // [num_chunks, H, 64, 96]  (per-row scaled int16)
    __half*  W;       // [num_chunks, H, 96, 128] (FP16)
    __half*  KsT;     // [num_chunks, H, 128, 96] (FP16 raw K_norm^T)
    float*   Qs;      // [num_chunks, H, 32, 128] (FP32 Q_norm * exp(G))
    float*   QK;      // [num_chunks, H, 32, 96]  (FP32 causal exp(G_q - G_k) * Q@K^T)
    float*   U_scale; // [num_chunks, H, 64]
    float*   ks_sc;   // [num_chunks, H, 96]      (exp(G_last - G[i]) per sub-step)
    float*   G_last;  // [num_chunks, H]
};

inline size_t gdp_prefill_workspace_bytes_ct16_fp32(int T, int H = 24, int Dk = 128, int Dv = 64, int P = 3) {
    const size_t nc = static_cast<size_t>((T + kGdpPrefillChunkT - 1) / kGdpPrefillChunkT);
    const size_t L  = static_cast<size_t>(kGdpPrefillChunkT * P);
    const size_t elems = nc * static_cast<size_t>(H) * (
        L * Dv + L * Dk + L * Dk + static_cast<size_t>(kGdpPrefillChunkT) * Dk +
        static_cast<size_t>(kGdpPrefillChunkT) * L + 16
    );
    return (elems * sizeof(float) + 255) & ~size_t(255);
}

inline size_t gdp_prefill_workspace_bytes_ct32_f16(int T, int H = 24, int Dk = 128, int Dv = 64, int P = 3) {
    const size_t nc = static_cast<size_t>((T + kGdpPrefillChunkT32 - 1) / kGdpPrefillChunkT32);
    const size_t L  = static_cast<size_t>(kGdpPrefillChunkT32 * P);
    const size_t ch = nc * static_cast<size_t>(H);
    const size_t two_byte_elems = ch * (L * Dv + L * Dk + Dk * L);
    const size_t main_bytes = (two_byte_elems * 2 + 255) & ~size_t(255);
    const size_t f32_elems = ch * (
        static_cast<size_t>(kGdpPrefillChunkT32) * Dk +
        static_cast<size_t>(kGdpPrefillChunkT32) * L +
        static_cast<size_t>(Dv) + L + 1
    );
    const size_t f32_bytes = (f32_elems * sizeof(float) + 255) & ~size_t(255);
    return main_bytes + f32_bytes;
}

inline GdpPrefillWorkspaceF16 gdp_bind_prefill_workspace_ct32_f16(
    void* ptr, int T, int H = 24, int Dk = 128, int Dv = 64, int P = 3
) {
    const size_t nc = static_cast<size_t>((T + kGdpPrefillChunkT32 - 1) / kGdpPrefillChunkT32);
    const size_t L  = static_cast<size_t>(kGdpPrefillChunkT32 * P);
    const size_t ch = nc * static_cast<size_t>(H);
    uint16_t* cur = reinterpret_cast<uint16_t*>(ptr);
    GdpPrefillWorkspaceF16 ws{};
    ws.UT  = reinterpret_cast<int16_t*>(cur); cur += ch * Dv * L;
    ws.W   = reinterpret_cast<__half*>(cur);  cur += ch * L * Dk;
    ws.KsT = reinterpret_cast<__half*>(cur);  cur += ch * Dk * L;
    const uintptr_t f32_addr = (reinterpret_cast<uintptr_t>(cur) + 255u) & ~uintptr_t(255u);
    float* fp  = reinterpret_cast<float*>(f32_addr);
    ws.Qs      = fp; fp += ch * kGdpPrefillChunkT32 * Dk;
    ws.QK      = fp; fp += ch * kGdpPrefillChunkT32 * L;
    ws.U_scale = fp; fp += ch * Dv;
    ws.ks_sc   = fp; fp += ch * L;
    ws.G_last  = fp;
    return ws;
}

// Compact default workspace size (Wave N3 Lever N3-D: CT=32 FP16 WY workspace, ~2x smaller VRAM!)
inline size_t gdp_prefill_workspace_bytes(int T, int H = 24, int Dk = 128, int Dv = 64, int P = 3) {
    return gdp_prefill_workspace_bytes_ct32_f16(T, H, Dk, Dv, P);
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

// ============================================================================
// Wave N3 Lever N3-D: CT=32 (L=96) Compact 2-Byte (FP16 W + 15-Bit int16 UT/KnT/Qn/QK)
// Factored-Decay GDP Chunked WY Prefill (2x fewer serial Stage-2 steps, -101 MiB VRAM @ T=2048,
// 96c4 4-CTA/head Dv-split, 2-term BF16 O & S with ZERO FP16 subnormal FTZ, <=48 KB SMEM, 0B spills!)
// ============================================================================
__device__ __forceinline__ void i16x2_to_bf16x2_hi_lo_raw(
    uint32_t packed_i16x2, uint32_t& hi_u32, uint32_t& lo_u32
) {
    const float a = static_cast<float>(static_cast<int16_t>(packed_i16x2 & 0xFFFFu));
    const float b = static_cast<float>(static_cast<int16_t>(packed_i16x2 >> 16));
    f32x2_to_bf16x2_hi_lo(a, b, hi_u32, lo_u32);
}

__device__ __forceinline__ void i16x2_to_bf16x2_hi_lo(
    uint32_t packed_i16x2, float sc, uint32_t& hi_u32, uint32_t& lo_u32
) {
    const float a = static_cast<float>(static_cast<int16_t>(packed_i16x2 & 0xFFFFu)) * sc;
    const float b = static_cast<float>(static_cast<int16_t>(packed_i16x2 >> 16)) * sc;
    f32x2_to_bf16x2_hi_lo(a, b, hi_u32, lo_u32);
}

template <typename QkvT, typename GateT>
__global__ __launch_bounds__(256)
void gdp_prefill_wy_ct32_stage1_kernel(
    const QkvT* __restrict__ q_tilde,     // [T, H, 128]
    const QkvT* __restrict__ k_tilde,     // [T, H, 3, 128]
    const QkvT* __restrict__ v_tilde,     // [T, H, 3, 64]
    const GateT* __restrict__ b_raw,      // [T, H, 3]
    const GateT* __restrict__ a_raw,      // [T, H]
    const float* __restrict__ A_log,      // [H]
    const float* __restrict__ dt_bias,    // [H]
    int16_t* __restrict__ ws_UT,          // [nc, H, 64, 96]
    __half* __restrict__ ws_W,            // [nc, H, 96, 128]
    __half* __restrict__ ws_KsT,          // [nc, H, 128, 96] (FP16 raw K_norm^T)
    float* __restrict__ ws_Qs,            // [nc, H, 32, 128] (FP32 Q_norm * exp(G))
    float* __restrict__ ws_QK,            // [nc, H, 32, 96]  (FP32 causal Q@K^T)
    float* __restrict__ ws_U_scale,       // [nc, H, 64]
    float* __restrict__ ws_ks_sc,         // [nc, H, 96]
    float* __restrict__ ws_G_last,        // [nc, H]
    int T, int H,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    constexpr int CT     = 32;
    constexpr int CL     = 96;
    constexpr int DK     = 128;
    constexpr int DV     = 64;
    constexpr int P      = 3;
    constexpr int DK_PAD = 136; // 68 u32 words -> 0 bank conflicts
    constexpr int CL_PAD = 104; // 52 u32 words -> 0 bank conflicts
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

    // Total static SMEM = 26,624 + 19,968 + 1,536 = 48,128 B (47.0 KB <= 48 KB!)
    union KMem32 {
        int16_t K_i16[CL][DK_PAD]; // 26,112 B (15-bit K_norm for exact FP32 Q@K^T + FP16 KnT)
        __half  K_f16[CL][DK_PAD]; // 26,112 B (FP16 K_norm -> K_beta for W)
        struct {
            __nv_bfloat16 hi[DV][CL_PAD]; // 13,312 B
            __nv_bfloat16 lo[DV][CL_PAD]; // 13,312 B (26,624 B for 2-term BF16 (beta*V)^T!)
        } VT;
    };
    union AuxSmem32 {
        struct {
            __nv_bfloat16 hi[CT][DK_PAD]; //  8,704 B
            __nv_bfloat16 lo[CT][DK_PAD]; //  8,704 B (17,408 B for exact 2-term BF16 Q@K^T!)
        } q;
        __half T[CL][CL_PAD];             // 19,968 B
    };
    __shared__ KMem32    sh_K;
    __shared__ AuxSmem32 sh_aux;
    __shared__ float sh_G[CL];          // 384 B
    __shared__ float sh_beta[CL];       // 384 B
    __shared__ float sh_eg[CL];         // 384 B
    __shared__ float sh_ks_sc[CL];      // 384 B (reused for sh_u_max[64] in Step 6!)

    // 1) Prefix log-decay G[0..L-1], exp(G), beta[0..L-1], and ks_sc[i] = exp(G_end - G[i])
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

    if (tid < CL) {
        const float ks_val = (tid < L) ? expf(sh_G[L - 1] - sh_G[tid]) : 0.0f;
        sh_ks_sc[tid] = ks_val;
        ws_ks_sc[ch_idx * CL + tid] = ks_val;
    }

    // 2) Load & L2-normalize K -> 15-bit sh_K.K_i16 and Q -> 2-term BF16 sh_aux.q + exact FP32 ws_Qs!
    for (int i = warp; i < CL; i += 8) {
        if (i < L) {
            const int r = i / P;
            const int p = i - r * P;
            const QkvT* src = k_tilde + ((static_cast<size_t>(t0 + r) * H + h) * P + p) * DK;
            float x0, x1, x2, x3;
            if constexpr (std::is_same_v<QkvT, float>) {
                const float4 xv = *reinterpret_cast<const float4*>(src + lane * 4);
                x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
            } else {
                x0 = to_f32(src[lane * 4 + 0]); x1 = to_f32(src[lane * 4 + 1]);
                x2 = to_f32(src[lane * 4 + 2]); x3 = to_f32(src[lane * 4 + 3]);
            }
            float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss + 1e-6f) * kGdpKsInvScale;
            uint2 ki;
            ki.x = pack_i16x2_u32(f32_to_i16_sat(x0 * inv), f32_to_i16_sat(x1 * inv));
            ki.y = pack_i16x2_u32(f32_to_i16_sat(x2 * inv), f32_to_i16_sat(x3 * inv));
            *reinterpret_cast<uint2*>(&sh_K.K_i16[i][lane * 4]) = ki;
        } else {
            *reinterpret_cast<uint2*>(&sh_K.K_i16[i][lane * 4]) = make_uint2(0u, 0u);
        }
    }

    float* Qs_dst = ws_Qs + ch_idx * CT * DK;
    for (int r = warp; r < CT; r += 8) {
        if (r < L_tok) {
            const QkvT* src = q_tilde + (static_cast<size_t>(t0 + r) * H + h) * DK;
            float x0, x1, x2, x3;
            if constexpr (std::is_same_v<QkvT, float>) {
                const float4 xv = *reinterpret_cast<const float4*>(src + lane * 4);
                x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
            } else {
                x0 = to_f32(src[lane * 4 + 0]); x1 = to_f32(src[lane * 4 + 1]);
                x2 = to_f32(src[lane * 4 + 2]); x3 = to_f32(src[lane * 4 + 3]);
            }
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

    // 2b) Emit pre-transposed FP16 ws_KsT[128, 96] (raw K_norm^T -> coalesced uint4 loads in Stage 2!)
    {
        __half* KsT_dst = ws_KsT + ch_idx * DK * CL;
        for (int idx = tid; idx < DK * (CL / 4); idx += 256) {
            const int d  = idx / (CL / 4);
            const int i0 = (idx - d * (CL / 4)) * 4;
            uint2 out4;
            out4.x = f32x2_to_f16x2_u32(static_cast<float>(sh_K.K_i16[i0 + 0][d]) * kGdpKsScale,
                                        static_cast<float>(sh_K.K_i16[i0 + 1][d]) * kGdpKsScale);
            out4.y = f32x2_to_f16x2_u32(static_cast<float>(sh_K.K_i16[i0 + 2][d]) * kGdpKsScale,
                                        static_cast<float>(sh_K.K_i16[i0 + 3][d]) * kGdpKsScale);
            *reinterpret_cast<uint2*>(KsT_dst + d * CL + i0) = out4;
        }
    }

    // 3a) Exact 2-Term BF16 QK[32, 96] = Q @ K^T -> exact FP32 ws_QK!
    {
        float* QK_dst = ws_QK + ch_idx * CT * CL;
        for (int t_idx = warp; t_idx < 24; t_idx += 8) {
            const int tm = t_idx / 12;
            const int tn = t_idx - tm * 12;
            const int m0 = tm * 16;
            const int n0 = tn * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < DK; ks += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.hi[m0 + g][ks + tr * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.hi[m0 + g + 8][ks + tr * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.hi[m0 + g][ks + 8 + tr * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.hi[m0 + g + 8][ks + 8 + tr * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.lo[m0 + g][ks + tr * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.lo[m0 + g + 8][ks + tr * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.lo[m0 + g][ks + 8 + tr * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_aux.q.lo[m0 + g + 8][ks + 8 + tr * 2]);
                uint32_t bh0, bl0, bh1, bl1;
                i16x2_to_bf16x2_hi_lo_raw(*reinterpret_cast<const uint32_t*>(&sh_K.K_i16[n0 + g][ks + tr * 2]),     bh0, bl0);
                i16x2_to_bf16x2_hi_lo_raw(*reinterpret_cast<const uint32_t*>(&sh_K.K_i16[n0 + g][ks + 8 + tr * 2]), bh1, bl1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
            }
            const int r0 = m0 + g, r1 = r0 + 8;
            const int c0 = n0 + tr * 2, c1 = c0 + 1;
            auto scale_qk = [&](int r, int j, float dot_raw) -> float {
                const int i_q = r * P + (P - 1);
                return (r < L_tok && j <= i_q) ? (expf(sh_G[i_q] - sh_G[j]) * (dot_raw * kGdpKsScale)) : 0.0f;
            };
            *reinterpret_cast<float2*>(QK_dst + r0 * CL + c0) = make_float2(scale_qk(r0, c0, d0), scale_qk(r0, c1, d1));
            *reinterpret_cast<float2*>(QK_dst + r1 * CL + c0) = make_float2(scale_qk(r1, c0, d2), scale_qk(r1, c1, d3));
        }
    }
    __syncthreads();

    // Convert sh_K.K_i16 -> FP16 sh_K.K_f16 in place AND zero sh_aux.T[96][104]
    for (int i = warp; i < CL; i += 8) {
        const uint2 ki = *reinterpret_cast<const uint2*>(&sh_K.K_i16[i][lane * 4]);
        const float k0 = static_cast<float>(static_cast<int16_t>(ki.x & 0xFFFFu)) * kGdpKsScale;
        const float k1 = static_cast<float>(static_cast<int16_t>(ki.x >> 16))      * kGdpKsScale;
        const float k2 = static_cast<float>(static_cast<int16_t>(ki.y & 0xFFFFu)) * kGdpKsScale;
        const float k3 = static_cast<float>(static_cast<int16_t>(ki.y >> 16))      * kGdpKsScale;
        uint2 kh;
        kh.x = f32x2_to_f16x2_u32(k0, k1);
        kh.y = f32x2_to_f16x2_u32(k2, k3);
        *reinterpret_cast<uint2*>(&sh_K.K_f16[i][lane * 4]) = kh;
    }
    for (int idx = tid; idx < (CL * CL_PAD) / 8; idx += 256) {
        reinterpret_cast<uint4*>(&sh_aux.T[0][0])[idx] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 3b) Compute lower-triangular L = beta * exp(G_r - G_c) * (K @ K^T) + I -> sh_aux.T
    {
        for (int t_idx = warp; t_idx < 42; t_idx += 8) {
            int tm = 5, tn = t_idx - 30;
            if      (t_idx <  2) { tm = 0; tn = t_idx; }
            else if (t_idx <  6) { tm = 1; tn = t_idx -  2; }
            else if (t_idx < 12) { tm = 2; tn = t_idx -  6; }
            else if (t_idx < 20) { tm = 3; tn = t_idx - 12; }
            else if (t_idx < 30) { tm = 4; tn = t_idx - 20; }
            const int m0 = tm * 16;
            const int n0 = tn * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < DK; ks += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_K.K_f16[m0 + g][ks + tr * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_K.K_f16[m0 + g + 8][ks + tr * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_K.K_f16[m0 + g][ks + 8 + tr * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_K.K_f16[m0 + g + 8][ks + 8 + tr * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_K.K_f16[n0 + g][ks + tr * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_K.K_f16[n0 + g][ks + 8 + tr * 2]);
                mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const int r0 = m0 + g, r1 = r0 + 8;
            const int c0 = n0 + tr * 2, c1 = c0 + 1;
            auto make_t = [&](int r, int c, float dot) -> float {
                if (r == c) return 1.0f;
                if (r < L && c < r) return sh_beta[r] * expf(sh_G[r] - sh_G[c]) * dot;
                return 0.0f;
            };
            *reinterpret_cast<uint32_t*>(&sh_aux.T[r0][c0]) =
                f32x2_to_f16x2_u32(make_t(r0, c0, d0), make_t(r0, c1, d1));
            *reinterpret_cast<uint32_t*>(&sh_aux.T[r1][c0]) =
                f32x2_to_f16x2_u32(make_t(r1, c0, d2), make_t(r1, c1, d3));
        }
    }
    __syncthreads();

    // Scale sh_K.K_f16 in place by beta[i] * exp(G[i]) -> K_beta for W = T_inv @ K_beta!
    for (int i = warp; i < L; i += 8) {
        const float w_sc = sh_beta[i] * sh_eg[i];
        const uint2 kh = *reinterpret_cast<const uint2*>(&sh_K.K_f16[i][lane * 4]);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
        uint2 nh;
        nh.x = f32x2_to_f16x2_u32(f0.x * w_sc, f0.y * w_sc);
        nh.y = f32x2_to_f16x2_u32(f1.x * w_sc, f1.y * w_sc);
        *reinterpret_cast<uint2*>(&sh_K.K_f16[i][lane * 4]) = nh;
    }

    // 4) 3-Level Block Inversion of 96x96 Unit Lower-Triangular sh_aux.T (6x16 -> 3x32 -> 96x96)
    if (warp < 6) {
        const int base = warp * 16;
        for (int i = 1; i < 16; ++i) {
            float val = 0.0f;
            if (lane < i) {
                float sum = 0.0f;
                for (int m = lane; m < i; ++m) {
                    sum = fmaf(__half2float(sh_aux.T[base + i][base + m]),
                               __half2float(sh_aux.T[base + m][base + lane]), sum);
                }
                val = -sum;
            }
            __syncwarp();
            if (lane < i) sh_aux.T[base + i][base + lane] = __float2half_rn(val);
            __syncwarp();
        }
    }
    __syncthreads();

    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int pair = warp >> 1;
        const int hn   = warp & 1;
        const int p0   = pair * 32;
        const int p1   = p0 + 16;
        const int col  = p0 + hn * 8 + g;
        if (warp < 6) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[p1 + g][p0 + tr * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[p1 + g + 8][p0 + tr * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[p1 + g][p0 + 8 + tr * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[p1 + g + 8][p0 + 8 + tr * 2]);
            const uint32_t b0 = pack_half2_u32(sh_aux.T[p0 + tr * 2][col],     sh_aux.T[p0 + tr * 2 + 1][col]);
            const uint32_t b1 = pack_half2_u32(sh_aux.T[p0 + 8 + tr * 2][col], sh_aux.T[p0 + 8 + tr * 2 + 1][col]);
            mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
        if (warp < 6) {
            *reinterpret_cast<uint32_t*>(&sh_aux.T[p1 + g][p0 + hn * 8 + tr * 2])     = f32x2_to_f16x2_u32(d0, d1);
            *reinterpret_cast<uint32_t*>(&sh_aux.T[p1 + g + 8][p0 + hn * 8 + tr * 2]) = f32x2_to_f16x2_u32(d2, d3);
        }
        __syncthreads();
        d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
        if (warp < 6) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[p1 + g][p1 + tr * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[p1 + g + 8][p1 + tr * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[p1 + g][p1 + 8 + tr * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[p1 + g + 8][p1 + 8 + tr * 2]);
            const uint32_t b0 = pack_half2_u32(sh_aux.T[p1 + tr * 2][col],     sh_aux.T[p1 + tr * 2 + 1][col]);
            const uint32_t b1 = pack_half2_u32(sh_aux.T[p1 + 8 + tr * 2][col], sh_aux.T[p1 + 8 + tr * 2 + 1][col]);
            mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
        if (warp < 6) {
            *reinterpret_cast<uint32_t*>(&sh_aux.T[p1 + g][p0 + hn * 8 + tr * 2])     = f32x2_to_f16x2_u32(-d0, -d1);
            *reinterpret_cast<uint32_t*>(&sh_aux.T[p1 + g + 8][p0 + hn * 8 + tr * 2]) = f32x2_to_f16x2_u32(-d2, -d3);
        }
    }
    __syncthreads();

    {
        const int tm = warp >> 2;
        const int tn = warp & 3;
        const int mo = tm * 16;
        const int no = tn * 8;

        auto mm32 = [&](int ar0, int ac0, int br0, int bc0, float& d0, float& d1, float& d2, float& d3) {
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[ar0 + mo + g][ac0 + ks + tr * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[ar0 + mo + g + 8][ac0 + ks + tr * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[ar0 + mo + g][ac0 + ks + 8 + tr * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[ar0 + mo + g + 8][ac0 + ks + 8 + tr * 2]);
                const int bcol = bc0 + no + g;
                const uint32_t b0 = pack_half2_u32(sh_aux.T[br0 + ks + tr * 2][bcol],
                                                   sh_aux.T[br0 + ks + tr * 2 + 1][bcol]);
                const uint32_t b1 = pack_half2_u32(sh_aux.T[br0 + ks + 8 + tr * 2][bcol],
                                                   sh_aux.T[br0 + ks + 8 + tr * 2 + 1][bcol]);
                mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        };
        auto st32 = [&](int dr0, int dc0, float d0, float d1, float d2, float d3) {
            *reinterpret_cast<uint32_t*>(&sh_aux.T[dr0 + mo + g][dc0 + no + tr * 2])     = f32x2_to_f16x2_u32(d0, d1);
            *reinterpret_cast<uint32_t*>(&sh_aux.T[dr0 + mo + g + 8][dc0 + no + tr * 2]) = f32x2_to_f16x2_u32(d2, d3);
        };

        float m10_0 = 0.f, m10_1 = 0.f, m10_2 = 0.f, m10_3 = 0.f;
        float m20_0 = 0.f, m20_1 = 0.f, m20_2 = 0.f, m20_3 = 0.f;
        float m21_0 = 0.f, m21_1 = 0.f, m21_2 = 0.f, m21_3 = 0.f;
        mm32(32, 0,  0, 0,  m10_0, m10_1, m10_2, m10_3);
        mm32(64, 0,  0, 0,  m20_0, m20_1, m20_2, m20_3);
        mm32(64, 32, 32, 32, m21_0, m21_1, m21_2, m21_3);
        st32(0, 32,  m10_0, m10_1, m10_2, m10_3);
        st32(0, 64,  m20_0, m20_1, m20_2, m20_3);
        st32(32, 64, m21_0, m21_1, m21_2, m21_3);
        __syncthreads();

        float x10_0 = 0.f, x10_1 = 0.f, x10_2 = 0.f, x10_3 = 0.f;
        mm32(32, 32, 0, 32, x10_0, x10_1, x10_2, x10_3);
        st32(32, 0, -x10_0, -x10_1, -x10_2, -x10_3);
        __syncthreads();

        float x21_0 = 0.f, x21_1 = 0.f, x21_2 = 0.f, x21_3 = 0.f;
        mm32(64, 64, 32, 64, x21_0, x21_1, x21_2, x21_3);
        const uint32_t m20_lo = *reinterpret_cast<const uint32_t*>(&sh_aux.T[0 + mo + g][64 + no + tr * 2]);
        const uint32_t m20_hi = *reinterpret_cast<const uint32_t*>(&sh_aux.T[0 + mo + g + 8][64 + no + tr * 2]);
        const float2 f_lo = __half22float2(*reinterpret_cast<const __half2*>(&m20_lo));
        const float2 f_hi = __half22float2(*reinterpret_cast<const __half2*>(&m20_hi));
        float t20_0 = f_lo.x, t20_1 = f_lo.y, t20_2 = f_hi.x, t20_3 = f_hi.y;
        mm32(64, 32, 32, 0, t20_0, t20_1, t20_2, t20_3);
        st32(0, 32, -x21_0, -x21_1, -x21_2, -x21_3);
        st32(64, 0,  t20_0,  t20_1,  t20_2,  t20_3);
        __syncthreads();

        float x20_0 = 0.f, x20_1 = 0.f, x20_2 = 0.f, x20_3 = 0.f;
        mm32(64, 64, 64, 0, x20_0, x20_1, x20_2, x20_3);
        const uint32_t x21_lo = *reinterpret_cast<const uint32_t*>(&sh_aux.T[0 + mo + g][32 + no + tr * 2]);
        const uint32_t x21_hi = *reinterpret_cast<const uint32_t*>(&sh_aux.T[0 + mo + g + 8][32 + no + tr * 2]);
        __syncthreads();
        st32(64, 0, -x20_0, -x20_1, -x20_2, -x20_3);
        *reinterpret_cast<uint32_t*>(&sh_aux.T[64 + mo + g][32 + no + tr * 2])     = x21_lo;
        *reinterpret_cast<uint32_t*>(&sh_aux.T[64 + mo + g + 8][32 + no + tr * 2]) = x21_hi;
        *reinterpret_cast<uint32_t*>(&sh_aux.T[0 + mo + g][32 + no + tr * 2])      = 0u;
        *reinterpret_cast<uint32_t*>(&sh_aux.T[0 + mo + g + 8][32 + no + tr * 2])  = 0u;
        *reinterpret_cast<uint32_t*>(&sh_aux.T[0 + mo + g][64 + no + tr * 2])      = 0u;
        *reinterpret_cast<uint32_t*>(&sh_aux.T[0 + mo + g + 8][64 + no + tr * 2])  = 0u;
        *reinterpret_cast<uint32_t*>(&sh_aux.T[32 + mo + g][64 + no + tr * 2])     = 0u;
        *reinterpret_cast<uint32_t*>(&sh_aux.T[32 + mo + g + 8][64 + no + tr * 2]) = 0u;
    }
    __syncthreads();

    // 5) Compute W[96, 128] = T_inv @ K_beta -> FP16 ws_W
    {
        __half* W_dst = ws_W + ch_idx * CL * DK;
        for (int t_idx = warp; t_idx < 96; t_idx += 8) {
            const int tm = t_idx >> 4;
            const int tn = t_idx & 15;
            const int m0 = tm * 16;
            const int n0 = tn * 8;
            const int k_lim = (tm + 1) * 16;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int ks = 0; ks < k_lim; ks += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[m0 + g][ks + tr * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[m0 + g + 8][ks + tr * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[m0 + g][ks + 8 + tr * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_aux.T[m0 + g + 8][ks + 8 + tr * 2]);
                const int col = n0 + g;
                const uint32_t b0 = pack_half2_u32(sh_K.K_f16[ks + tr * 2][col],     sh_K.K_f16[ks + tr * 2 + 1][col]);
                const uint32_t b1 = pack_half2_u32(sh_K.K_f16[ks + 8 + tr * 2][col], sh_K.K_f16[ks + 8 + tr * 2 + 1][col]);
                mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const int r0 = m0 + g, r1 = r0 + 8;
            const int c0 = n0 + tr * 2;
            const bool v0 = (r0 < L), v1 = (r1 < L);
            *reinterpret_cast<uint32_t*>(W_dst + r0 * DK + c0) = v0 ? f32x2_to_f16x2_u32(d0, d1) : 0u;
            *reinterpret_cast<uint32_t*>(W_dst + r1 * DK + c0) = v1 ? f32x2_to_f16x2_u32(d2, d3) : 0u;
        }
    }
    __syncthreads();

    // 6) Reuse sh_K.VT.hi/lo[64][104] = 2-term BF16 (beta * V)^T -> exact UT[64, 96] -> per-row 15-bit ws_UT!
    for (int idx = tid; idx < CL * DV; idx += 256) {
        const int i = idx >> 6;
        const int d = idx & 63;
        float val = 0.0f;
        if (i < L) {
            const int r = i / P;
            const int p = i - r * P;
            val = sh_beta[i] * to_f32(v_tilde[((static_cast<size_t>(t0 + r) * H + h) * P + p) * DV + d]);
        }
        const __nv_bfloat16 vh = __float2bfloat16_rn(val);
        sh_K.VT.hi[d][i] = vh;
        sh_K.VT.lo[d][i] = __float2bfloat16_rn(val - __bfloat162float(vh));
    }
    if (tid < DV) sh_ks_sc[tid] = 0.0f;
    __syncthreads();

    {
        const int warp_m = warp >> 1; // 0..3
        const int warp_n = warp & 1;  // 0..1
        const int m0     = warp_m * 16;
        const int tn0    = warp_n * 6;
        const int r0     = m0 + g;
        const int r1     = r0 + 8;

        float acc[6][4];
        float amax0 = 0.0f, amax1 = 0.0f;
        #pragma unroll
        for (int lt = 0; lt < 6; ++lt) {
            const int tn    = tn0 + lt;
            const int n0    = tn * 8;
            const int k_lim = ((tn >> 1) + 1) * 16;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int ks = 0; ks < k_lim; ks += 16) {
                const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_K.VT.hi[m0 + g][ks + tr * 2]);
                const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_K.VT.hi[m0 + g + 8][ks + tr * 2]);
                const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_K.VT.hi[m0 + g][ks + 8 + tr * 2]);
                const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_K.VT.hi[m0 + g + 8][ks + 8 + tr * 2]);
                const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_K.VT.lo[m0 + g][ks + tr * 2]);
                const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_K.VT.lo[m0 + g + 8][ks + tr * 2]);
                const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_K.VT.lo[m0 + g][ks + 8 + tr * 2]);
                const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_K.VT.lo[m0 + g + 8][ks + 8 + tr * 2]);
                const float2 bf0 = __half22float2(*reinterpret_cast<const __half2*>(&sh_aux.T[n0 + g][ks + tr * 2]));
                const float2 bf1 = __half22float2(*reinterpret_cast<const __half2*>(&sh_aux.T[n0 + g][ks + 8 + tr * 2]));
                uint32_t bh0, bl0, bh1, bl1;
                f32x2_to_bf16x2_hi_lo(bf0.x, bf0.y, bh0, bl0);
                f32x2_to_bf16x2_hi_lo(bf1.x, bf1.y, bh1, bl1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
            }
            const int c0 = n0 + tr * 2, c1 = c0 + 1;
            acc[lt][0] = (c0 < L) ? d0 : 0.0f;
            acc[lt][1] = (c1 < L) ? d1 : 0.0f;
            acc[lt][2] = (c0 < L) ? d2 : 0.0f;
            acc[lt][3] = (c1 < L) ? d3 : 0.0f;
            amax0 = fmaxf(amax0, fmaxf(fabsf(acc[lt][0]), fabsf(acc[lt][1])));
            amax1 = fmaxf(amax1, fmaxf(fabsf(acc[lt][2]), fabsf(acc[lt][3])));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
        if (tr == 0 && warp_n == 0) {
            sh_ks_sc[r0] = amax0;
            sh_ks_sc[r1] = amax1;
        }
        __syncthreads();
        if (tr == 0 && warp_n == 1) {
            sh_ks_sc[r0] = fmaxf(sh_ks_sc[r0], amax0);
            sh_ks_sc[r1] = fmaxf(sh_ks_sc[r1], amax1);
        }
        __syncthreads();

        const float sc0 = fmaxf(sh_ks_sc[r0], 1e-12f) * (1.0f / 32767.0f);
        const float sc1 = fmaxf(sh_ks_sc[r1], 1e-12f) * (1.0f / 32767.0f);
        const float inv0 = 1.0f / sc0;
        const float inv1 = 1.0f / sc1;
        if (tr == 0 && warp_n == 0) {
            ws_U_scale[ch_idx * DV + r0] = sc0;
            ws_U_scale[ch_idx * DV + r1] = sc1;
        }
        int16_t* UT_dst = ws_UT + ch_idx * DV * CL;
        #pragma unroll
        for (int lt = 0; lt < 6; ++lt) {
            const int c0 = (tn0 + lt) * 8 + tr * 2;
            *reinterpret_cast<uint32_t*>(UT_dst + r0 * CL + c0) =
                pack_i16x2_u32(f32_to_i16_sat(acc[lt][0] * inv0), f32_to_i16_sat(acc[lt][1] * inv0));
            *reinterpret_cast<uint32_t*>(UT_dst + r1 * CL + c0) =
                pack_i16x2_u32(f32_to_i16_sat(acc[lt][2] * inv1), f32_to_i16_sat(acc[lt][3] * inv1));
        }
    }
}

// Stage 2 (Fallback — Non-Cluster 24 CTAs = 1 CTA/head, pre-sm90 compatible!):
// CT=32 (CL=96), 1-term FP16 S@W^T, 2-term BF16 O (exact FP32 Qs/QK), 2-MMA FP16 S!
// Static SMEM = 46,720 B (45.625 KB <= 48 KB), 256 threads (8 warps), 0B spills!
template <typename GateT, typename OutT>
__global__ __launch_bounds__(256, 2)
void gdp_prefill_wy_ct32_stage2_kernel(
    const int16_t* __restrict__ ws_UT,    // [nc, H, 64, 96]
    const __half* __restrict__ ws_W,      // [nc, H, 96, 128]
    const __half* __restrict__ ws_KsT,    // [nc, H, 128, 96] (FP16 raw K_norm^T)
    const float* __restrict__ ws_Qs,      // [nc, H, 32, 128] (FP32 Q_norm * exp(G))
    const float* __restrict__ ws_QK,      // [nc, H, 32, 96]  (FP32 causal Q@K^T)
    const float* __restrict__ ws_U_scale, // [nc, H, 64]
    const float* __restrict__ ws_ks_sc,   // [nc, H, 96]
    const float* __restrict__ ws_G_last,  // [nc, H]
    const GateT* __restrict__ z_gate,     // [T, H, 64]
    const float* __restrict__ o_norm_w,   // [H, 64]
    const float* __restrict__ S_in,       // [H, 64, 128] or nullptr
    float* __restrict__ S_out,            // [H, 64, 128] or nullptr
    OutT* __restrict__ out,               // [T, H, 64]
    int T, int H, int num_chunks,
    float rms_norm_eps
) {
    constexpr int CT     = 32;
    constexpr int CL     = 96;
    constexpr int DK     = 128;
    constexpr int DV     = 64;
    constexpr int P      = 3;
    constexpr int DK_PAD = 136;
    constexpr int CL_PAD = 104;

    const int h = static_cast<int>(blockIdx.x);
    if (h >= H) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tr     = lane & 3;
    const int warp_v = warp >> 1;
    const int warp_k = warp & 1;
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

    const float ow0 = o_norm_w[static_cast<size_t>(h) * DV + lane];
    const float ow1 = o_norm_w[static_cast<size_t>(h) * DV + lane + 32];

    // Total static SMEM = 26,624 + 13,312 + 6,144 + 256 + 384 = 46,720 B (45.625 KB <= 48 KB!)
    union MatSmem32 {
        __half W[CL][DK_PAD];                                                   // 26,112 B
        struct { __nv_bfloat16 hi[CT][DK_PAD]; __nv_bfloat16 lo[CT][DK_PAD]; } Qs; // 17,408 B
        struct { __nv_bfloat16 hi[CT][CL_PAD]; __nv_bfloat16 lo[CT][CL_PAD]; } QK; // 13,312 B
        __half Kn[DK][CL_PAD];                                                  // 26,624 B
    };
    __shared__ MatSmem32 sh_mat;
    __shared__ int16_t   sh_delta_i16[DV][CL_PAD];
    __shared__ float     sh_part[DV][24];
    __shared__ float     sh_d_scale[DV];
    __shared__ float     sh_ks_sc[CL];

    auto load_f32x4_to_bf_hi_lo = [](const float* src, __nv_bfloat16* dst_hi, __nv_bfloat16* dst_lo) {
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

        const int16_t* UT_src  = ws_UT  + ch_idx * DV * CL;
        const __half*  W_src   = ws_W   + ch_idx * CL * DK;
        const __half*  KsT_src = ws_KsT + ch_idx * DK * CL;
        const float*   Qs_src  = ws_Qs  + ch_idx * CT * DK;
        const float*   QK_src  = ws_QK  + ch_idx * CT * CL;
        const float*   Usc_src = ws_U_scale + ch_idx * DV;

        #pragma unroll
        for (int iter = 0; iter < 6; ++iter) {
            const int idx8 = tid + iter * 256;
            const int row  = idx8 >> 4;
            const int col  = (idx8 & 15) * 8;
            *reinterpret_cast<uint4*>(&sh_mat.W[row][col]) =
                *reinterpret_cast<const uint4*>(W_src + idx8 * 8);
        }
        if (tid < DV) sh_d_scale[tid] = fmaxf(Usc_src[tid] * 4.0f, 4.0f / 32767.0f);
        if (tid < CL) sh_ks_sc[tid]   = ws_ks_sc[ch_idx * CL + tid];
        __syncthreads();

        for (int sub = 0; sub < 4; ++sub) {
            const int n_sub = sub * 24;
            float ws_acc[3][4];
            #pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                ws_acc[nt][0] = 0.0f; ws_acc[nt][1] = 0.0f; ws_acc[nt][2] = 0.0f; ws_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const uint32_t a0 = f32x2_to_f16x2_u32(s[2 * kb][0],     s[2 * kb][1]);
                const uint32_t a1 = f32x2_to_f16x2_u32(s[2 * kb][2],     s[2 * kb][3]);
                const uint32_t a2 = f32x2_to_f16x2_u32(s[2 * kb + 1][0], s[2 * kb + 1][1]);
                const uint32_t a3 = f32x2_to_f16x2_u32(s[2 * kb + 1][2], s[2 * kb + 1][3]);
                const int kc = k0 + kb * 16;
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const int row_w = n_sub + nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_mat.W[row_w][kc + tr * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_mat.W[row_w][kc + 8 + tr * 2]);
                    mma_m16n8k16_f16(ws_acc[nt][0], ws_acc[nt][1], ws_acc[nt][2], ws_acc[nt][3], a0, a1, a2, a3, b0, b1);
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
                const float usc0 = Usc_src[r0], usc1 = Usc_src[r1];
                const float dinv0 = 1.0f / sh_d_scale[r0], dinv1 = 1.0f / sh_d_scale[r1];
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const int lc0 = nt * 8 + tr * 2;
                    const int c0  = n_sub + lc0, c1 = c0 + 1;
                    const uint32_t u01_raw = *reinterpret_cast<const uint32_t*>(UT_src + r0 * CL + c0);
                    const uint32_t u23_raw = *reinterpret_cast<const uint32_t*>(UT_src + r1 * CL + c0);
                    const float u0 = static_cast<float>(static_cast<int16_t>(u01_raw & 0xFFFFu)) * usc0;
                    const float u1 = static_cast<float>(static_cast<int16_t>(u01_raw >> 16))      * usc0;
                    const float u2 = static_cast<float>(static_cast<int16_t>(u23_raw & 0xFFFFu)) * usc1;
                    const float u3 = static_cast<float>(static_cast<int16_t>(u23_raw >> 16))      * usc1;
                    const float d0 = (c0 < L) ? (u0 - (sh_part[r0][lc0 + 0] + ws_acc[nt][0])) : 0.0f;
                    const float d1 = (c1 < L) ? (u1 - (sh_part[r0][lc0 + 1] + ws_acc[nt][1])) : 0.0f;
                    const float d2 = (c0 < L) ? (u2 - (sh_part[r1][lc0 + 0] + ws_acc[nt][2])) : 0.0f;
                    const float d3 = (c1 < L) ? (u3 - (sh_part[r1][lc0 + 1] + ws_acc[nt][3])) : 0.0f;
                    *reinterpret_cast<uint32_t*>(&sh_delta_i16[r0][c0]) =
                        pack_i16x2_u32(f32_to_i16_sat(d0 * dinv0), f32_to_i16_sat(d1 * dinv0));
                    *reinterpret_cast<uint32_t*>(&sh_delta_i16[r1][c0]) =
                        pack_i16x2_u32(f32_to_i16_sat(d2 * dinv1), f32_to_i16_sat(d3 * dinv1));
                }
            }
            __syncthreads();
        }

        // 3a) Coalesced float4 load of FP32 Qs[32, 128] -> 2-term BF16
        for (int idx4 = tid; idx4 < (CT * DK) / 4; idx4 += 256) {
            const int row = idx4 >> 5;
            const int col = (idx4 & 31) * 4;
            load_f32x4_to_bf_hi_lo(Qs_src + idx4 * 4, &sh_mat.Qs.hi[row][col], &sh_mat.Qs.lo[row][col]);
        }
        __syncthreads();

        // 4a) Compute S @ Qs^T via 2-term BF16 TC
        float o_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
            f32x2_to_bf16x2_hi_lo(s[2 * kb][0],     s[2 * kb][1],     ah0, al0);
            f32x2_to_bf16x2_hi_lo(s[2 * kb][2],     s[2 * kb][3],     ah1, al1);
            f32x2_to_bf16x2_hi_lo(s[2 * kb + 1][0], s[2 * kb + 1][1], ah2, al2);
            f32x2_to_bf16x2_hi_lo(s[2 * kb + 1][2], s[2 * kb + 1][3], ah3, al3);
            const int kc = k0 + kb * 16;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_mat.Qs.hi[nt * 8 + g][kc + tr * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_mat.Qs.hi[nt * 8 + g][kc + 8 + tr * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_mat.Qs.lo[nt * 8 + g][kc + tr * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_mat.Qs.lo[nt * 8 + g][kc + 8 + tr * 2]);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], al0, al1, al2, al3, bh0, bh1);
            }
        }
        __syncthreads();

        // 3b) Coalesced float4 load of FP32 QK[32, 96] -> 2-term BF16 (ZERO int div!)
        if (lane < 24) {
            #pragma unroll
            for (int rp = 0; rp < 4; ++rp) {
                const int row = warp * 4 + rp;
                const int col = lane * 4;
                load_f32x4_to_bf_hi_lo(QK_src + row * CL + col, &sh_mat.QK.hi[row][col], &sh_mat.QK.lo[row][col]);
            }
        }
        __syncthreads();

        // 4b) Add Delta^T @ QK^T via 2-term BF16 TC
        {
            const float dsc0 = sh_d_scale[v0 + g];
            const float dsc1 = sh_d_scale[v0 + g + 8];
            const int ks_beg = warp_k * 48;
            #pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
                const int ks = ks_beg + kk * 16;
                uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
                i16x2_to_bf16x2_hi_lo(*reinterpret_cast<const uint32_t*>(&sh_delta_i16[v0 + g][ks + tr * 2]),     dsc0, ah0, al0);
                i16x2_to_bf16x2_hi_lo(*reinterpret_cast<const uint32_t*>(&sh_delta_i16[v0 + g + 8][ks + tr * 2]), dsc1, ah1, al1);
                i16x2_to_bf16x2_hi_lo(*reinterpret_cast<const uint32_t*>(&sh_delta_i16[v0 + g][ks + 8 + tr * 2]), dsc0, ah2, al2);
                i16x2_to_bf16x2_hi_lo(*reinterpret_cast<const uint32_t*>(&sh_delta_i16[v0 + g + 8][ks + 8 + tr * 2]), dsc1, ah3, al3);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_mat.QK.hi[nt * 8 + g][ks + tr * 2]);
                    const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_mat.QK.hi[nt * 8 + g][ks + 8 + tr * 2]);
                    const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_mat.QK.lo[nt * 8 + g][ks + tr * 2]);
                    const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_mat.QK.lo[nt * 8 + g][ks + 8 + tr * 2]);
                    mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bh0, bh1);
                    mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bl0, bl1);
                    mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], al0, al1, al2, al3, bh0, bh1);
                }
            }
        }

        // 5) Reduce O + gate-first RMSNorm
        float* sh_O = &sh_part[0][0];
        #pragma unroll
        for (int oh = 0; oh < 2; ++oh) {
            if (warp_k == 0) {
                const int r0 = v0 + g, r1 = r0 + 8;
                #pragma unroll
                for (int lt = 0; lt < 2; ++lt) {
                    const int nt = oh * 2 + lt;
                    const int tok0 = lt * 8 + tr * 2;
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
                for (int lt = 0; lt < 2; ++lt) {
                    const int nt = oh * 2 + lt;
                    const int tok0 = lt * 8 + tr * 2;
                    sh_O[(tok0 + 0) * DV + r0] += o_acc[nt][0];
                    sh_O[(tok0 + 1) * DV + r0] += o_acc[nt][1];
                    sh_O[(tok0 + 0) * DV + r1] += o_acc[nt][2];
                    sh_O[(tok0 + 1) * DV + r1] += o_acc[nt][3];
                }
            }
            __syncthreads();
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int lr = warp + pass * 8;
                const int r  = oh * 16 + lr;
                if (r < L_tok) {
                    const size_t tok_h_off = (static_cast<size_t>(t0 + r) * H + h) * DV;
                    const float z0 = to_f32(z_gate[tok_h_off + lane]);
                    const float z1 = to_f32(z_gate[tok_h_off + lane + 32]);
                    const float u0 = sh_O[lr * DV + lane]      * silu_f32(z0);
                    const float u1 = sh_O[lr * DV + lane + 32] * silu_f32(z1);
                    float ss = fmaf(u0, u0, u1 * u1);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
                    out[tok_h_off + lane]      = from_f32<OutT>(u0 * inv * ow0);
                    out[tok_h_off + lane + 32] = from_f32<OutT>(u1 * inv * ow1);
                }
            }
            __syncthreads();
        }

        // 6) Update FP32 state S = decay_chunk * S + (Delta * ks_sc) @ Kn via fast 2-MMA FP16 TC
        const float decay_chunk = expf(ws_G_last[ch_idx]);
        float ds_lo[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] *= decay_chunk; s[nt][1] *= decay_chunk;
            s[nt][2] *= decay_chunk; s[nt][3] *= decay_chunk;
            ds_lo[nt][0] = 0.0f; ds_lo[nt][1] = 0.0f; ds_lo[nt][2] = 0.0f; ds_lo[nt][3] = 0.0f;
        }
        {
            const int r_off  = (lane >= 12) ? 1 : 0;
            const int c_off8 = (lane >= 12) ? (lane - 12) : lane;
            if (lane < 24) {
                #pragma unroll
                for (int rp = 0; rp < 8; ++rp) {
                    const int d = (warp * 8 + rp) * 2 + r_off;
                    *reinterpret_cast<uint4*>(&sh_mat.Kn[d][c_off8 * 8]) =
                        *reinterpret_cast<const uint4*>(KsT_src + d * CL + c_off8 * 8);
                }
            }
        }
        __syncthreads();
        {
            const float dsc0 = sh_d_scale[v0 + g];
            const float dsc1 = sh_d_scale[v0 + g + 8];
            auto unpack_ks_s1024 = [](uint32_t p, float dsc, float ks0, float ks1, uint32_t& h_u, uint32_t& l_u) {
                const float a = static_cast<float>(static_cast<int16_t>(p & 0xFFFFu)) * dsc * ks0;
                const float b = static_cast<float>(static_cast<int16_t>(p >> 16))      * dsc * ks1;
                f32x2_to_f16x2_hi_lo_s1024(a, b, h_u, l_u);
            };
            for (int kk = 0; kk < 6; ++kk) {
                const int ks = kk * 16;
                const float ks_a0 = sh_ks_sc[ks + tr * 2 + 0], ks_a1 = sh_ks_sc[ks + tr * 2 + 1];
                const float ks_b0 = sh_ks_sc[ks + 8 + tr * 2 + 0], ks_b1 = sh_ks_sc[ks + 8 + tr * 2 + 1];
                uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
                unpack_ks_s1024(*reinterpret_cast<const uint32_t*>(&sh_delta_i16[v0 + g][ks + tr * 2]),     dsc0, ks_a0, ks_a1, ah0, al0);
                unpack_ks_s1024(*reinterpret_cast<const uint32_t*>(&sh_delta_i16[v0 + g + 8][ks + tr * 2]), dsc1, ks_a0, ks_a1, ah1, al1);
                unpack_ks_s1024(*reinterpret_cast<const uint32_t*>(&sh_delta_i16[v0 + g][ks + 8 + tr * 2]), dsc0, ks_b0, ks_b1, ah2, al2);
                unpack_ks_s1024(*reinterpret_cast<const uint32_t*>(&sh_delta_i16[v0 + g + 8][ks + 8 + tr * 2]), dsc1, ks_b0, ks_b1, ah3, al3);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d_col = k0 + nt * 8 + g;
                    const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_mat.Kn[d_col][ks + tr * 2]);
                    const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_mat.Kn[d_col][ks + 8 + tr * 2]);
                    mma_m16n8k16_f16(s[nt][0],     s[nt][1],     s[nt][2],     s[nt][3],     ah0, ah1, ah2, ah3, bh0, bh1);
                    mma_m16n8k16_f16(ds_lo[nt][0], ds_lo[nt][1], ds_lo[nt][2], ds_lo[nt][3], al0, al1, al2, al3, bh0, bh1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] = fmaf(1.0f / 1024.0f, ds_lo[nt][0], s[nt][0]);
                s[nt][1] = fmaf(1.0f / 1024.0f, ds_lo[nt][1], s[nt][1]);
                s[nt][2] = fmaf(1.0f / 1024.0f, ds_lo[nt][2], s[nt][2]);
                s[nt][3] = fmaf(1.0f / 1024.0f, ds_lo[nt][3], s[nt][3]);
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

// Stage 2 (Fast Path — 4-CTA Cluster Dv-Split = 96 CTAs = 4 CTAs/head, 16 Dv rows/CTA!):
// CT=32 (CL=96), compact CT=32 workspace (-81 MiB @ T=2048, out<6.5e-4 & >1ulp=0 & S<7e-5!),
// 1-term FP16 S@W^T (2 sub-passes, uint4), exact 2-term BF16 O (coalesced float4 Qs/QK),
// and ULTRA-FAST 2-MMA FP16 State Update (ALL 96 cols of FP16 KnT via 1 coalesced uint4 pass, 0 decode, 0 int div!).
// Static SMEM = 47,488 B (46.375 KB <= 48 KB), 0B spills!
template <typename GateT, typename OutT>
__global__ __cluster_dims__(4, 1, 1) __launch_bounds__(256, 2)
void gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel(
    const int16_t* __restrict__ ws_UT,    // [nc, H, 64, 96]
    const __half* __restrict__ ws_W,      // [nc, H, 96, 128]
    const __half* __restrict__ ws_KsT,    // [nc, H, 128, 96] (FP16 raw K_norm^T)
    const float* __restrict__ ws_Qs,      // [nc, H, 32, 128] (FP32 Q_norm * exp(G))
    const float* __restrict__ ws_QK,      // [nc, H, 32, 96]  (FP32 causal Q@K^T)
    const float* __restrict__ ws_U_scale, // [nc, H, 64]
    const float* __restrict__ ws_ks_sc,   // [nc, H, 96]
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
    constexpr int CT       = 32;
    constexpr int CL       = 96;
    constexpr int DK       = 128;
    constexpr int DV       = 64;
    constexpr int DV_SLICE = 16;
    constexpr int P        = 3;
    constexpr int DK_PAD   = 136;
    constexpr int CL_PAD   = 104;

    const int v_slice = static_cast<int>(blockIdx.x); // 0..3
    const int h       = static_cast<int>(blockIdx.y); // 0..H-1
    if (h >= H) return;
    const int v_base  = v_slice * DV_SLICE;

    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int warp   = tid >> 5;                      // 0..7 (16 Dk cols/warp -> ZERO kb loop!)
    const int lane   = tid & 31;
    const int g      = lane >> 2;                     // 0..7
    const int tr     = lane & 3;                      // 0..3
    const int k0     = warp * 16;
    const int dv_loc = tid & 15;                      // 0..15 (1:1 for Step 5 & 7!)
    const int tok0_t = (tid >> 4) * 2;                // 0, 2, ..., 30

    // Persistent register-resident FP32 state S[16, 16] per warp = ONLY 8 FP32 regs!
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

    // Total static SMEM = 38,144 + 6,656 + 2,048 + 256 + 384 = 47,488 B (46.375 KB <= 48 KB!)
    union WorkSmem32 {
        struct {
            __half W48[48][DK_PAD];              // 13,056 B
            float  part48[8][DV_SLICE][49];      // 25,088 B
        } sw;                                    // 38,144 B
        struct { __nv_bfloat16 hi[CT][DK_PAD]; __nv_bfloat16 lo[CT][DK_PAD]; } Qs; // 17,408 B
        struct { __nv_bfloat16 hi[CT][CL_PAD]; __nv_bfloat16 lo[CT][CL_PAD]; } QK; // 13,312 B
        float  part32[8][DV_SLICE][33];                                            // 16,896 B
        __half Kn[DK][CL_PAD];                                                     // 26,624 B
    };
    union DeltaSmem32 {
        struct { __nv_bfloat16 hi[DV_SLICE][CL_PAD]; __nv_bfloat16 lo[DV_SLICE][CL_PAD]; } bf;
        struct { __half        hi[DV_SLICE][CL_PAD]; __half        lo[DV_SLICE][CL_PAD]; } f16;
    };
    __shared__ WorkSmem32  sh_work;          // 38,144 B
    __shared__ DeltaSmem32 sh_delta;         //  6,656 B
    __shared__ float       sh_u[CT][DV_SLICE]; // 2,048 B
    __shared__ float       sh_ssq[2][CT];    //    256 B
    __shared__ float       sh_ks_sc[CL];     //    384 B

    auto load_f32x4_to_bf_hi_lo = [](const float* src, __nv_bfloat16* dst_hi, __nv_bfloat16* dst_lo) {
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

        const int16_t* UT_src  = ws_UT  + ch_idx * DV * CL;
        const __half*  W_src   = ws_W   + ch_idx * CL * DK;
        const __half*  KsT_src = ws_KsT + ch_idx * DK * CL;
        const float*   Qs_src  = ws_Qs  + ch_idx * CT * DK;
        const float*   QK_src  = ws_QK  + ch_idx * CT * CL;
        const float*   Usc_src = ws_U_scale + ch_idx * DV;

        if (tid < CL) sh_ks_sc[tid] = ws_ks_sc[ch_idx * CL + tid];

        // 1+2) Delta^T[16, 96] = U^T - S @ W^T in 2 sub-passes of 48 cols (1-term FP16 = 6 MMAs/pass!)
        const uint32_t sf0 = f32x2_to_f16x2_u32(s[0][0], s[0][1]);
        const uint32_t sf1 = f32x2_to_f16x2_u32(s[0][2], s[0][3]);
        const uint32_t sf2 = f32x2_to_f16x2_u32(s[1][0], s[1][1]);
        const uint32_t sf3 = f32x2_to_f16x2_u32(s[1][2], s[1][3]);

        for (int sub = 0; sub < 2; ++sub) {
            const int n_sub = sub * 48;
            const __half* W_sub_src = W_src + n_sub * DK;
            #pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int idx8 = tid + iter * 256;
                const int row  = idx8 >> 4;
                const int col  = (idx8 & 15) * 8;
                *reinterpret_cast<uint4*>(&sh_work.sw.W48[row][col]) =
                    *reinterpret_cast<const uint4*>(W_sub_src + idx8 * 8);
            }
            __syncthreads();

            float ws_acc[6][4];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                ws_acc[nt][0] = 0.0f; ws_acc[nt][1] = 0.0f; ws_acc[nt][2] = 0.0f; ws_acc[nt][3] = 0.0f;
                const int row_w = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_work.sw.W48[row_w][k0 + tr * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_work.sw.W48[row_w][k0 + 8 + tr * 2]);
                mma_m16n8k16_f16(ws_acc[nt][0], ws_acc[nt][1], ws_acc[nt][2], ws_acc[nt][3],
                                 sf0, sf1, sf2, sf3, b0, b1);
            }
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int lc0 = nt * 8 + tr * 2;
                sh_work.sw.part48[warp][g][lc0 + 0]     = ws_acc[nt][0];
                sh_work.sw.part48[warp][g][lc0 + 1]     = ws_acc[nt][1];
                sh_work.sw.part48[warp][g + 8][lc0 + 0] = ws_acc[nt][2];
                sh_work.sw.part48[warp][g + 8][lc0 + 1] = ws_acc[nt][3];
            }
            __syncthreads();

            for (int p = tid; p < DV_SLICE * 24; p += 256) {
                const int r   = p & 15;
                const int lc0 = (p >> 4) * 2;
                const int c0  = n_sub + lc0, c1 = c0 + 1;
                float sw0 = 0.0f, sw1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    sw0 += sh_work.sw.part48[w][r][lc0 + 0];
                    sw1 += sh_work.sw.part48[w][r][lc0 + 1];
                }
                const int gr = v_base + r;
                const float usc = Usc_src[gr];
                const uint32_t u01 = *reinterpret_cast<const uint32_t*>(UT_src + gr * CL + c0);
                const float u0 = static_cast<float>(static_cast<int16_t>(u01 & 0xFFFFu)) * usc;
                const float u1 = static_cast<float>(static_cast<int16_t>(u01 >> 16))      * usc;
                const float d0 = (c0 < L) ? (u0 - sw0) : 0.0f;
                const float d1 = (c1 < L) ? (u1 - sw1) : 0.0f;
                uint32_t h01, l01;
                f32x2_to_bf16x2_hi_lo(d0, d1, h01, l01);
                *reinterpret_cast<uint32_t*>(&sh_delta.bf.hi[r][c0]) = h01;
                *reinterpret_cast<uint32_t*>(&sh_delta.bf.lo[r][c0]) = l01;
            }
            __syncthreads();
        }

        // 3a) Coalesced float4 load of FP32 Qs[32, 128] -> 2-term BF16 sh_work.Qs.hi/lo
        for (int idx4 = tid; idx4 < (CT * DK) / 4; idx4 += 256) {
            const int row = idx4 >> 5;
            const int col = (idx4 & 31) * 4;
            load_f32x4_to_bf_hi_lo(Qs_src + idx4 * 4, &sh_work.Qs.hi[row][col], &sh_work.Qs.lo[row][col]);
        }
        __syncthreads();

        // 4a) Compute S @ Qs^T via 2-term BF16 TC across all 32 tokens (ZERO kb loop!)
        uint32_t s_ah0, s_al0, s_ah1, s_al1, s_ah2, s_al2, s_ah3, s_al3;
        f32x2_to_bf16x2_hi_lo(s[0][0], s[0][1], s_ah0, s_al0);
        f32x2_to_bf16x2_hi_lo(s[0][2], s[0][3], s_ah1, s_al1);
        f32x2_to_bf16x2_hi_lo(s[1][0], s[1][1], s_ah2, s_al2);
        f32x2_to_bf16x2_hi_lo(s[1][2], s[1][3], s_ah3, s_al3);

        float o_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
            const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_work.Qs.hi[nt * 8 + g][k0 + tr * 2]);
            const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_work.Qs.hi[nt * 8 + g][k0 + 8 + tr * 2]);
            const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_work.Qs.lo[nt * 8 + g][k0 + tr * 2]);
            const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_work.Qs.lo[nt * 8 + g][k0 + 8 + tr * 2]);
            mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], s_ah0, s_ah1, s_ah2, s_ah3, bh0, bh1);
            mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], s_ah0, s_ah1, s_ah2, s_ah3, bl0, bl1);
            mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], s_al0, s_al1, s_al2, s_al3, bh0, bh1);
        }
        __syncthreads();

        // 3b) Coalesced float4 load of FP32 QK[32, 96] -> 2-term BF16 sh_work.QK.hi/lo (ZERO int div!)
        if (lane < 24) {
            #pragma unroll
            for (int rp = 0; rp < 4; ++rp) {
                const int row = warp * 4 + rp;
                const int col = lane * 4;
                load_f32x4_to_bf_hi_lo(QK_src + row * CL + col, &sh_work.QK.hi[row][col], &sh_work.QK.lo[row][col]);
            }
        }
        __syncthreads();

        // 4b) Add Delta^T @ QK^T via 2-term BF16 TC (warps 0..5 = 6 x 16 = 96 cols!)
        if (warp < 6) {
            const int ks = warp * 16;
            const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_delta.bf.hi[g][ks + tr * 2]);
            const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_delta.bf.hi[g + 8][ks + tr * 2]);
            const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_delta.bf.hi[g][ks + 8 + tr * 2]);
            const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_delta.bf.hi[g + 8][ks + 8 + tr * 2]);
            const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_delta.bf.lo[g][ks + tr * 2]);
            const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_delta.bf.lo[g + 8][ks + tr * 2]);
            const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_delta.bf.lo[g][ks + 8 + tr * 2]);
            const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_delta.bf.lo[g + 8][ks + 8 + tr * 2]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_work.QK.hi[nt * 8 + g][ks + tr * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_work.QK.hi[nt * 8 + g][ks + 8 + tr * 2]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_work.QK.lo[nt * 8 + g][ks + tr * 2]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_work.QK.lo[nt * 8 + g][ks + 8 + tr * 2]);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], ah0, ah1, ah2, ah3, bl0, bl1);
                mma_m16n8k16_bf16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], al0, al1, al2, al3, bh0, bh1);
            }
        }
        __syncthreads();

        // 5) Reduce ALL 32 tokens of O in ONE single pass + gate + partial ssq!
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tok0 = nt * 8 + tr * 2;
            sh_work.part32[warp][g][tok0 + 0]     = o_acc[nt][0];
            sh_work.part32[warp][g][tok0 + 1]     = o_acc[nt][1];
            sh_work.part32[warp][g + 8][tok0 + 0] = o_acc[nt][2];
            sh_work.part32[warp][g + 8][tok0 + 1] = o_acc[nt][3];
        }
        __syncthreads();

        const int buf = chunk & 1;
        {
            const int tok1_t = tok0_t + 1;
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum0 += sh_work.part32[w][dv_loc][tok0_t];
                sum1 += sh_work.part32[w][dv_loc][tok1_t];
            }
            float u0 = 0.0f, u1 = 0.0f;
            if (tok0_t < L_tok) {
                const float z0 = to_f32(z_gate[(static_cast<size_t>(t0 + tok0_t) * H + h) * DV + v_base + dv_loc]);
                u0 = sum0 * silu_f32(z0);
            }
            if (tok1_t < L_tok) {
                const float z1 = to_f32(z_gate[(static_cast<size_t>(t0 + tok1_t) * H + h) * DV + v_base + dv_loc]);
                u1 = sum1 * silu_f32(z1);
            }
            sh_u[tok0_t][dv_loc] = u0;
            sh_u[tok1_t][dv_loc] = u1;
            float ss0 = u0 * u0, ss1 = u1 * u1;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                ss0 += __shfl_xor_sync(0xffffffffu, ss0, o);
                ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
            }
            if (dv_loc == 0) {
                sh_ssq[buf][tok0_t] = ss0;
                sh_ssq[buf][tok1_t] = ss1;
            }
        }
        __syncthreads();

        // Overlap 4-CTA cluster barrier with Step 6 ULTRA-FAST 2-MMA FP16 state update!
        auto arr_tok = cluster.barrier_arrive();

        // Scale sh_delta (BF16 -> scaled-lo FP16 in-place!) by sh_ks_sc[c] AND load ALL 96 cols of FP16 KnT via coalesced uint4!
        #pragma unroll
        for (int iter = 0; iter < 3; ++iter) {
            const int p  = tid + iter * 256;
            const int r  = p & 15;
            const int c0 = (p >> 4) * 2;
            const uint32_t hd = *reinterpret_cast<const uint32_t*>(&sh_delta.bf.hi[r][c0]);
            const uint32_t ld = *reinterpret_cast<const uint32_t*>(&sh_delta.bf.lo[r][c0]);
            const float2 fh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hd));
            const float2 fl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ld));
            const float d0 = (fh.x + fl.x) * sh_ks_sc[c0 + 0];
            const float d1 = (fh.y + fl.y) * sh_ks_sc[c0 + 1];
            uint32_t nh, nl;
            f32x2_to_f16x2_hi_lo_s1024(d0, d1, nh, nl);
            *reinterpret_cast<uint32_t*>(&sh_delta.f16.hi[r][c0]) = nh;
            *reinterpret_cast<uint32_t*>(&sh_delta.f16.lo[r][c0]) = nl;
        }
        {
            const int r_off  = (lane >= 12) ? 1 : 0;
            const int c_off8 = (lane >= 12) ? (lane - 12) : lane;
            if (lane < 24) {
                #pragma unroll
                for (int rp = 0; rp < 8; ++rp) {
                    const int d = (warp * 8 + rp) * 2 + r_off;
                    *reinterpret_cast<uint4*>(&sh_work.Kn[d][c_off8 * 8]) =
                        *reinterpret_cast<const uint4*>(KsT_src + d * CL + c_off8 * 8);
                }
            }
        }
        __syncthreads();

        // 6) Update FP32 state S = decay_chunk * S + (Delta * ks_sc) @ Kn via 2-MMA FP16 TC (24 MMAs vs 36, 1 pass!)
        const float decay_chunk = expf(ws_G_last[ch_idx]);
        s[0][0] *= decay_chunk; s[0][1] *= decay_chunk; s[0][2] *= decay_chunk; s[0][3] *= decay_chunk;
        s[1][0] *= decay_chunk; s[1][1] *= decay_chunk; s[1][2] *= decay_chunk; s[1][3] *= decay_chunk;
        float ds_lo[2][4];
        ds_lo[0][0] = 0.0f; ds_lo[0][1] = 0.0f; ds_lo[0][2] = 0.0f; ds_lo[0][3] = 0.0f;
        ds_lo[1][0] = 0.0f; ds_lo[1][1] = 0.0f; ds_lo[1][2] = 0.0f; ds_lo[1][3] = 0.0f;

        #pragma unroll
        for (int kk = 0; kk < 6; ++kk) {
            const int ks = kk * 16;
            const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_delta.f16.hi[g][ks + tr * 2]);
            const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_delta.f16.hi[g + 8][ks + tr * 2]);
            const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_delta.f16.hi[g][ks + 8 + tr * 2]);
            const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_delta.f16.hi[g + 8][ks + 8 + tr * 2]);
            const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_delta.f16.lo[g][ks + tr * 2]);
            const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_delta.f16.lo[g + 8][ks + tr * 2]);
            const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_delta.f16.lo[g][ks + 8 + tr * 2]);
            const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_delta.f16.lo[g + 8][ks + 8 + tr * 2]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int d_col = k0 + nt * 8 + g;
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_work.Kn[d_col][ks + tr * 2]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_work.Kn[d_col][ks + 8 + tr * 2]);
                mma_m16n8k16_f16(s[nt][0],     s[nt][1],     s[nt][2],     s[nt][3],     ah0, ah1, ah2, ah3, bh0, bh1);
                mma_m16n8k16_f16(ds_lo[nt][0], ds_lo[nt][1], ds_lo[nt][2], ds_lo[nt][3], al0, al1, al2, al3, bh0, bh1);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            s[nt][0] = fmaf(1.0f / 1024.0f, ds_lo[nt][0], s[nt][0]);
            s[nt][1] = fmaf(1.0f / 1024.0f, ds_lo[nt][1], s[nt][1]);
            s[nt][2] = fmaf(1.0f / 1024.0f, ds_lo[nt][2], s[nt][2]);
            s[nt][3] = fmaf(1.0f / 1024.0f, ds_lo[nt][3], s[nt][3]);
        }

        // 7) Finish overlapped cluster barrier & emit normalized out from sh_u!
        cluster.barrier_wait(std::move(arr_tok));
        {
            const int tok1_t = tok0_t + 1;
            float tot0 = 0.0f, tot1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float* pssq = cluster.map_shared_rank(sh_ssq[buf], r);
                tot0 += pssq[tok0_t];
                tot1 += pssq[tok1_t];
            }
            if (tok0_t < L_tok) {
                const float inv0 = rsqrtf(tot0 * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
                out[(static_cast<size_t>(t0 + tok0_t) * H + h) * DV + v_base + dv_loc] =
                    from_f32<OutT>(sh_u[tok0_t][dv_loc] * inv0 * my_ow);
            }
            if (tok1_t < L_tok) {
                const float inv1 = rsqrtf(tot1 * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
                out[(static_cast<size_t>(t0 + tok1_t) * H + h) * DV + v_base + dv_loc] =
                    from_f32<OutT>(sh_u[tok1_t][dv_loc] * inv1 * my_ow);
            }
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
    if (T <= 0 || H <= 0) return;
    const int num_chunks = (T + kGdpPrefillChunkT32 - 1) / kGdpPrefillChunkT32;
    const GdpPrefillWorkspaceF16 ws = gdp_bind_prefill_workspace_ct32_f16(workspace, T, H, 128, 64, 3);
    dim3 g1(num_chunks, H);
    gdp_prefill_wy_ct32_stage1_kernel<QkvT, GateT><<<g1, 256, 0, stream>>>(
        q_tilde, k_tilde, v_tilde, b_raw, a_raw, A_log, dt_bias,
        ws.UT, ws.W, ws.KsT, ws.Qs, ws.QK, ws.U_scale, ws.ks_sc, ws.G_last,
        T, H, has_decay_lower_bound, decay_lower_bound);
    if (nemo_pdl_supported()) {
        dim3 g2(4, H);
        gdp_prefill_wy_ct32_stage2_dv4_cluster_kernel<GateT, OutT><<<g2, 256, 0, stream>>>(
            ws.UT, ws.W, ws.KsT, ws.Qs, ws.QK, ws.U_scale, ws.ks_sc, ws.G_last,
            z_gate, o_norm_w, S_in, S_out, out,
            T, H, num_chunks, rms_norm_eps);
    } else {
        gdp_prefill_wy_ct32_stage2_kernel<GateT, OutT><<<H, 256, 0, stream>>>(
            ws.UT, ws.W, ws.KsT, ws.Qs, ws.QK, ws.U_scale, ws.ks_sc, ws.G_last,
            z_gate, o_norm_w, S_in, S_out, out,
            T, H, num_chunks, rms_norm_eps);
    }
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

// Warp-32 descending bitonic sort on (val, idx, score) with exact lowest-index tie-breaking (15 shuffles, 0 barriers!)
__device__ __forceinline__ void router_warp32_bitonic_desc(
    float& val, int32_t& idx, float& score, int lane
) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_better_lo = (k == 32) ? true : ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, val,   j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx,   j);
            const float   os = __shfl_xor_sync(0xffffffffu, score, j);
            const bool i_am_lo      = ((lane & j) == 0);
            const bool want_better  = (i_am_lo == dir_better_lo);
            const bool other_better = (ov > val) || (ov == val && oi < idx);
            if (want_better ? other_better : !other_better) {
                val = ov; idx = oi; score = os;
            }
        }
    }
}

// Single-warp 16-way merge of 16 pre-sorted descending lists (length K <= 16) -> exact Top-K + normalized weights!
__device__ __forceinline__ void router_warp16_merge_topk(
    const float sh_v[16][16],
    const int32_t sh_e[16][16],
    const float sh_s[16][16],
    int E, int K, float routed_scale, int lane,
    int32_t& out_e, float& out_w
) {
    int cur = 0;
    float   cv = (lane < 16) ? sh_v[lane][0] : -1e31f;
    int32_t ce = (lane < 16) ? sh_e[lane][0] : 2000000;
    float   cs = (lane < 16) ? sh_s[lane][0] : 0.0f;

    int32_t my_e = 0;
    float   my_s = 0.0f;
    for (int k = 0; k < K; ++k) {
        float   bv = cv;
        int32_t be = ce;
        float   bs = cs;
        int     bw = lane;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, be, o);
            const float   os = __shfl_xor_sync(0xffffffffu, bs, o);
            const int     ow = __shfl_xor_sync(0xffffffffu, bw, o);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov; be = oe; bs = os; bw = ow;
            }
        }
        if (lane == k) {
            my_e = (be < E) ? be : 0;
            my_s = bs;
        }
        if (lane < 16 && lane == bw) {
            ++cur;
            if (cur < K) {
                cv = sh_v[lane][cur];
                ce = sh_e[lane][cur];
                cs = sh_s[lane][cur];
            } else {
                cv = -1e31f;
                ce = 2000000;
                cs = 0.0f;
            }
        }
    }

    const float w_u = (lane < K) ? my_s : 0.0f;
    float w_sum = w_u;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) w_sum += __shfl_xor_sync(0xffffffffu, w_sum, o);

    out_e = my_e;
    out_w = (lane < K) ? ((w_u / (w_sum + 1e-20f)) * routed_scale) : 0.0f;
}

// Stage B (Decode T == 1): 1-Barrier 512-thread Warp-Bitonic + 16-Way Merge Top-K + Register Rank-Sort CSR + PDL!
// Cuts CTA barriers from 20 -> 1 (zero iterative warp-0 sync loop!) with 100% bit-exact tie-breaking.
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

    // Preload read-only router_biases BEFORE pdl_wait()!
    const float bias_v = (MODE == RouterMode::DS3_SIGMOID_SCORE_BIAS && router_biases != nullptr && tid < E)
                             ? router_biases[tid] : 0.0f;
    nemo_pdl_wait();

    __shared__ float   sh_v[16][16];
    __shared__ int32_t sh_e[16][16];
    __shared__ float   sh_s[16][16];
    __shared__ float   sh_wv[16];

    float lv = (tid < E) ? logits[tid] : -1e30f;
    if (!isfinite(lv)) lv = -1e30f;
    float my_sel   = -1e30f;
    float my_score = 0.0f;

    if constexpr (MODE == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
        if (tid < E) {
            my_score = sigmoid_f32(lv);
            my_sel   = my_score + bias_v;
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

    int32_t my_idx = (tid < E) ? tid : (1000000 + lane);
    router_warp32_bitonic_desc(my_sel, my_idx, my_score, lane);
    if (lane < K) {
        sh_v[warp][lane] = my_sel;
        sh_e[warp][lane] = my_idx;
        sh_s[warp][lane] = my_score;
    }
    __syncthreads();

    // Warp 0: 16-way merge + normalize + register rank-sort CSR (0 extra barriers!)
    if (warp == 0) {
        int32_t my_e = 0;
        float   my_w = 0.0f;
        router_warp16_merge_topk(sh_v, sh_e, sh_s, E, K, routed_scale, lane, my_e, my_w);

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
    nemo_pdl_trigger();
}

// Wave N3 Lever N3-E: Multi-CTA Cluster Router Top-K + Fused DSMEM CSR (`T = 2..16`, `E <= 512`, `K <= 16`)!
// - `CLUSTER_SZ == 4` (`T = 2..4`):  1 token/CTA (512 threads/token = 1 thread/expert, 1 CTA barrier!)
// - `CLUSTER_SZ == 8` (`T = 5..16`): 2 tokens/CTA (256 threads/token = 8 warps x 2 experts, 1 CTA barrier!)
// CTA 0 gathers all `T * K <= 160` (e, w) via DSMEM in 1 cluster.sync() and builds deterministic CSR with PDL!
template <RouterMode MODE, int CLUSTER_SZ>
__global__ __cluster_dims__(CLUSTER_SZ, 1, 1) __launch_bounds__(512)
void nemochonk_router_topk_csr_cluster_kernel(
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(CLUSTER_SZ == 4 || CLUSTER_SZ == 8, "Supported router cluster sizes: 4 (T<=4) or 8 (T<=16)");
    constexpr int TOKS_PER_CTA = (CLUSTER_SZ == 4) ? 1 : 2;

    const int rank = static_cast<int>(blockIdx.x);  // 0..CLUSTER_SZ-1
    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    __shared__ float   sh_v[TOKS_PER_CTA][16][16];
    __shared__ int32_t sh_e[TOKS_PER_CTA][16][16];
    __shared__ float   sh_s[TOKS_PER_CTA][16][16];
    __shared__ int32_t sh_out_e[TOKS_PER_CTA][16];
    __shared__ float   sh_out_w[TOKS_PER_CTA][16];
    __shared__ float   sh_sm[TOKS_PER_CTA][16];
    // CTA 0 CSR scratch (total SMEM <= 13 KB!)
    __shared__ int32_t sh_raw_e[256];
    __shared__ float   sh_raw_w[256];
    __shared__ int32_t sh_cnt[512];
    __shared__ int32_t sh_cur[512];
    __shared__ int32_t sh_warp_u[16];
    __shared__ int32_t sh_warp_s[16];

    if constexpr (CLUSTER_SZ == 4) {
        const float bias_v = (MODE == RouterMode::DS3_SIGMOID_SCORE_BIAS && router_biases != nullptr && tid < E)
                                 ? router_biases[tid] : 0.0f;
        nemo_pdl_wait();

        if (rank < T) {
            const float* lrow = logits + static_cast<size_t>(rank) * E;
            float lv = (tid < E) ? lrow[tid] : -1e30f;
            if (!isfinite(lv)) lv = -1e30f;
            float my_sel   = -1e30f;
            float my_score = 0.0f;
            if constexpr (MODE == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
                if (tid < E) {
                    my_score = sigmoid_f32(lv);
                    my_sel   = my_score + bias_v;
                }
            } else {
                float mx = lv;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                if (lane == 0) sh_sm[0][warp] = mx;
                __syncthreads();
                if (warp == 0) {
                    float m = (lane < 16) ? sh_sm[0][lane] : -1e30f;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
                    if (lane == 0) sh_sm[0][0] = m;
                }
                __syncthreads();
                const float gmax = sh_sm[0][0];
                const float p = (tid < E) ? expf(lv - gmax) : 0.0f;
                float sm = p;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
                if (lane == 0) sh_sm[0][warp] = sm;
                __syncthreads();
                if (warp == 0) {
                    float s = (lane < 16) ? sh_sm[0][lane] : 0.0f;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                    if (lane == 0) sh_sm[0][0] = 1.0f / fmaxf(s, 1e-20f);
                }
                __syncthreads();
                my_score = p * sh_sm[0][0];
                my_sel   = (tid < E) ? my_score : -1e30f;
            }
            int32_t my_idx = (tid < E) ? tid : (1000000 + lane);
            router_warp32_bitonic_desc(my_sel, my_idx, my_score, lane);
            if (lane < K) {
                sh_v[0][warp][lane] = my_sel;
                sh_e[0][warp][lane] = my_idx;
                sh_s[0][warp][lane] = my_score;
            }
        }
        __syncthreads();
        if (rank < T && warp == 0) {
            int32_t my_e = 0;
            float   my_w = 0.0f;
            router_warp16_merge_topk(sh_v[0], sh_e[0], sh_s[0], E, K, routed_scale, lane, my_e, my_w);
            if (lane < K) {
                sh_out_e[0][lane] = my_e;
                sh_out_w[0][lane] = my_w;
                const int idx = rank * K + lane;
                if (raw_exp != nullptr) raw_exp[idx] = my_e;
                if (raw_w   != nullptr) raw_w[idx]   = my_w;
            }
        }
    } else {
        // CLUSTER_SZ == 8: 2 tokens/CTA, 8 warps (256 threads)/token, 2 experts/thread!
        const int tok_loc = warp >> 3; // 0..1
        const int w_loc   = warp & 7;  // 0..7
        const int e0      = w_loc * 32 + lane; // 0..255
        const int e1      = e0 + 256;          // 256..511
        const int t       = rank * 2 + tok_loc;

        const float b0 = (MODE == RouterMode::DS3_SIGMOID_SCORE_BIAS && router_biases != nullptr && e0 < E)
                             ? router_biases[e0] : 0.0f;
        const float b1 = (MODE == RouterMode::DS3_SIGMOID_SCORE_BIAS && router_biases != nullptr && e1 < E)
                             ? router_biases[e1] : 0.0f;
        nemo_pdl_wait();

        if (t < T) {
            const float* lrow = logits + static_cast<size_t>(t) * E;
            float lv0 = (e0 < E) ? lrow[e0] : -1e30f;
            float lv1 = (e1 < E) ? lrow[e1] : -1e30f;
            if (!isfinite(lv0)) lv0 = -1e30f;
            if (!isfinite(lv1)) lv1 = -1e30f;

            float sel0 = -1e30f, sc0 = 0.0f;
            float sel1 = -1e30f, sc1 = 0.0f;
            if constexpr (MODE == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
                if (e0 < E) { sc0 = sigmoid_f32(lv0); sel0 = sc0 + b0; }
                if (e1 < E) { sc1 = sigmoid_f32(lv1); sel1 = sc1 + b1; }
            } else {
                float mx = fmaxf(lv0, lv1);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                if (lane == 0) sh_sm[tok_loc][w_loc] = mx;
                __syncthreads();
                if (w_loc == 0) {
                    float m = (lane < 8) ? sh_sm[tok_loc][lane] : -1e30f;
                    #pragma unroll
                    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
                    if (lane == 0) sh_sm[tok_loc][0] = m;
                }
                __syncthreads();
                const float gmax = sh_sm[tok_loc][0];
                const float p0 = (e0 < E) ? expf(lv0 - gmax) : 0.0f;
                const float p1 = (e1 < E) ? expf(lv1 - gmax) : 0.0f;
                float sm = p0 + p1;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
                if (lane == 0) sh_sm[tok_loc][w_loc] = sm;
                __syncthreads();
                if (w_loc == 0) {
                    float s = (lane < 8) ? sh_sm[tok_loc][lane] : 0.0f;
                    #pragma unroll
                    for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                    if (lane == 0) sh_sm[tok_loc][0] = 1.0f / fmaxf(s, 1e-20f);
                }
                __syncthreads();
                const float inv_s = sh_sm[tok_loc][0];
                sc0  = p0 * inv_s; sc1  = p1 * inv_s;
                sel0 = (e0 < E) ? sc0 : -1e30f;
                sel1 = (e1 < E) ? sc1 : -1e30f;
            }
            int32_t idx0 = (e0 < E) ? e0 : (1000000 + lane);
            int32_t idx1 = (e1 < E) ? e1 : (1000000 + lane);
            router_warp32_bitonic_desc(sel0, idx0, sc0, lane);
            router_warp32_bitonic_desc(sel1, idx1, sc1, lane);
            if (lane < K) {
                sh_v[tok_loc][w_loc * 2 + 0][lane] = sel0;
                sh_e[tok_loc][w_loc * 2 + 0][lane] = idx0;
                sh_s[tok_loc][w_loc * 2 + 0][lane] = sc0;
                sh_v[tok_loc][w_loc * 2 + 1][lane] = sel1;
                sh_e[tok_loc][w_loc * 2 + 1][lane] = idx1;
                sh_s[tok_loc][w_loc * 2 + 1][lane] = sc1;
            }
        } else if constexpr (MODE == RouterMode::SOFTMAX_TOPK) {
            // Keep CTA barriers aligned when rank*2+1 >= T in SOFTMAX_TOPK mode!
            __syncthreads();
            __syncthreads();
            __syncthreads();
            __syncthreads();
        }
        __syncthreads();
        if (t < T && w_loc == 0) {
            int32_t my_e = 0;
            float   my_w = 0.0f;
            router_warp16_merge_topk(sh_v[tok_loc], sh_e[tok_loc], sh_s[tok_loc], E, K, routed_scale, lane, my_e, my_w);
            if (lane < K) {
                sh_out_e[tok_loc][lane] = my_e;
                sh_out_w[tok_loc][lane] = my_w;
                const int idx = t * K + lane;
                if (raw_exp != nullptr) raw_exp[idx] = my_e;
                if (raw_w   != nullptr) raw_w[idx]   = my_w;
            }
        }
    }

    if (rank == 0) sh_cnt[tid] = 0;
    __syncthreads();

    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    cluster.sync();

    if (rank == 0) {
        const int total = T * K;
        if (tid < total) {
            const int tok      = tid / K;
            const int k        = tid - tok * K;
            const int src_rank = (CLUSTER_SZ == 4) ? tok : (tok >> 1);
            const int loc_t    = (CLUSTER_SZ == 4) ? 0   : (tok & 1);
            const int32_t e = cluster.map_shared_rank(&sh_out_e[0][0], src_rank)[loc_t * 16 + k];
            const float   w = cluster.map_shared_rank(&sh_out_w[0][0], src_rank)[loc_t * 16 + k];
            sh_raw_e[tid] = e;
            sh_raw_w[tid] = w;
            atomicAdd(&sh_cnt[e], 1);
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

        if (tid < total) {
            const int ej = sh_raw_e[tid];
            int rank_i = 0;
            if (sh_cnt[ej] > 1) {
                for (int j = 0; j < tid; ++j) rank_i += (sh_raw_e[j] == ej);
            }
            const int dst = sh_cur[ej] + rank_i;
            tok_ids[dst]      = tid / K;
            tok_weights[dst]  = sh_raw_w[tid];
            tok_slot_map[tid] = dst;
        }
    }
    nemo_pdl_trigger();
    cluster.sync();
#endif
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

// Stage B (Prefill T > 16): Zero-sync, zero-cudaMemsetAsync 3-kernel Top-K + SMEM-Histogram CSR + PDL!
// `expert_counts` may be nullptr (default Wave N5 path: eliminates 28x cudaMemsetAsync & 20K global atomics/layer;
// `nemochonk_router_csr_hist_scan_kernel` builds the 512-bin histogram in SMEM directly from L2-hot `raw_exp`!).
template <RouterMode MODE>
__global__ __launch_bounds__(256)
void nemochonk_router_topk_prefill_kernel(
    const float* __restrict__ logits,        // [T, E] FP32
    const float* __restrict__ router_biases, // optional [E] FP32
    int32_t* __restrict__ raw_exp,           // [T * K]
    float* __restrict__ raw_w,               // [T * K]
    int32_t* __restrict__ expert_counts,     // optional [E] (nullptr -> SMEM histogram in csr_hist_scan!)
    int T, int E, int K, float routed_scale
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * 8 + warp;
    nemo_pdl_wait();
    if (t >= T) {
        nemo_pdl_trigger();
        return;
    }

    int32_t my_e = 0;
    float   my_w = 0.0f;
    router_warp_select_topk_e512<MODE>(
        logits + static_cast<size_t>(t) * E, router_biases, E, K, routed_scale, lane, my_e, my_w);

    if (lane < K) {
        const int idx = t * K + lane;
        raw_exp[idx] = my_e;
        raw_w[idx]   = my_w;
        if (expert_counts != nullptr) {
            atomicAdd(&expert_counts[my_e], 1);
        }
    }
    nemo_pdl_trigger();
}

// Wave N5: Self-contained 1-CTA SMEM-histogram + CSR prefix scan from L2-hot `raw_exp` (ZERO cudaMemsetAsync!).
static __global__ __launch_bounds__(512)
void nemochonk_router_csr_hist_scan_kernel(
    const int32_t* __restrict__ raw_exp,       // [total] L2-hot from topk_prefill
    int32_t* __restrict__ d_U_active,          // [1]
    int32_t* __restrict__ active_exp,          // [E]
    int32_t* __restrict__ tok_offsets,         // [E + 1]
    int32_t* __restrict__ expert_cursor,       // [E]
    int total, int E
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                      // 0..15
    const int lane = tid & 31;

    __shared__ int32_t sh_cnt[512];
    __shared__ int32_t sh_warp_u[16];
    __shared__ int32_t sh_warp_s[16];

    sh_cnt[tid] = 0;
    nemo_pdl_wait();
    __syncthreads();

    // Vectorized int4 accumulation into SMEM histogram (80 KB L2-hot @ T=2048,K=10 -> ~10 iters/thread!)
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(raw_exp) & 15u) == 0u);
    const int n4 = aligned16 ? (total >> 2) : 0;
    for (int i4 = tid; i4 < n4; i4 += 512) {
        const int4 v = *reinterpret_cast<const int4*>(raw_exp + i4 * 4);
        atomicAdd(&sh_cnt[v.x], 1);
        atomicAdd(&sh_cnt[v.y], 1);
        atomicAdd(&sh_cnt[v.z], 1);
        atomicAdd(&sh_cnt[v.w], 1);
    }
    for (int i = (n4 << 2) + tid; i < total; i += 512) {
        atomicAdd(&sh_cnt[raw_exp[i]], 1);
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
        active_exp[u_idx]   = tid;
        tok_offsets[u_idx]  = s_off;
        expert_cursor[tid]  = s_off;
    }
    nemo_pdl_trigger();
}

static __global__ __launch_bounds__(512)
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

static __global__ __launch_bounds__(256)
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
    nemo_pdl_wait();
    if (idx >= total) {
        nemo_pdl_trigger();
        return;
    }
    const int e   = raw_exp[idx];
    const int dst = atomicAdd(&expert_cursor[e], 1);
    tok_ids[dst]      = idx / K;
    tok_weights[dst]  = raw_w[idx];
    tok_slot_map[idx] = dst;
    nemo_pdl_trigger();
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
            nemo_launch_pdl(
                dim3(1), dim3(512), 0, stream,
                nemochonk_router_topk_csr_t1_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS>,
                logits, router_biases, raw_exp, raw_w, d_U_active, active_exp,
                tok_offsets, tok_ids, tok_weights, tok_slot_map, E, K, routed_scale);
        } else {
            nemo_launch_pdl(
                dim3(1), dim3(512), 0, stream,
                nemochonk_router_topk_csr_t1_kernel<RouterMode::SOFTMAX_TOPK>,
                logits, nullptr, raw_exp, raw_w, d_U_active, active_exp,
                tok_offsets, tok_ids, tok_weights, tok_slot_map, E, K, routed_scale);
        }
    } else if (T <= 4 && E <= 512 && K <= 16 && nemo_pdl_supported()) {
        if (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
            nemo_launch_pdl(
                dim3(4), dim3(512), 0, stream,
                nemochonk_router_topk_csr_cluster_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS, 4>,
                logits, router_biases, raw_exp, raw_w, d_U_active, active_exp,
                tok_offsets, tok_ids, tok_weights, tok_slot_map, T, E, K, routed_scale);
        } else {
            nemo_launch_pdl(
                dim3(4), dim3(512), 0, stream,
                nemochonk_router_topk_csr_cluster_kernel<RouterMode::SOFTMAX_TOPK, 4>,
                logits, nullptr, raw_exp, raw_w, d_U_active, active_exp,
                tok_offsets, tok_ids, tok_weights, tok_slot_map, T, E, K, routed_scale);
        }
    } else if (T <= 16 && E <= 512 && K <= 16 && nemo_pdl_supported()) {
        if (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
            nemo_launch_pdl(
                dim3(8), dim3(512), 0, stream,
                nemochonk_router_topk_csr_cluster_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS, 8>,
                logits, router_biases, raw_exp, raw_w, d_U_active, active_exp,
                tok_offsets, tok_ids, tok_weights, tok_slot_map, T, E, K, routed_scale);
        } else {
            nemo_launch_pdl(
                dim3(8), dim3(512), 0, stream,
                nemochonk_router_topk_csr_cluster_kernel<RouterMode::SOFTMAX_TOPK, 8>,
                logits, nullptr, raw_exp, raw_w, d_U_active, active_exp,
                tok_offsets, tok_ids, tok_weights, tok_slot_map, T, E, K, routed_scale);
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
        // Wave N5: ZERO cudaMemsetAsync! `topk_prefill` writes `raw_exp` without global atomics,
        // and `csr_hist_scan` builds the 512-bin SMEM histogram from L2-hot `raw_exp` with PDL!
        const int g_topk = (T + 7) / 8;
        const int total  = T * K;
        if (mode == RouterMode::DS3_SIGMOID_SCORE_BIAS) {
            nemo_launch_pdl(
                dim3(g_topk), dim3(256), 0, stream,
                nemochonk_router_topk_prefill_kernel<RouterMode::DS3_SIGMOID_SCORE_BIAS>,
                logits, router_biases, raw_exp, raw_w, static_cast<int32_t*>(nullptr), T, E, K, routed_scale);
        } else {
            nemo_launch_pdl(
                dim3(g_topk), dim3(256), 0, stream,
                nemochonk_router_topk_prefill_kernel<RouterMode::SOFTMAX_TOPK>,
                logits, nullptr, raw_exp, raw_w, static_cast<int32_t*>(nullptr), T, E, K, routed_scale);
        }
        nemo_launch_pdl(
            dim3(1), dim3(512), 0, stream,
            nemochonk_router_csr_hist_scan_kernel,
            raw_exp, d_U_active, active_exp, tok_offsets, cursor, total, E);
        nemo_launch_pdl(
            dim3((total + 255) / 256), dim3(256), 0, stream,
            nemochonk_router_csr_scatter_kernel,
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
static __global__ __launch_bounds__(256)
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

// Wave N3 Lever N3-G: Persistent Grid-Stride FP8 Tensor-Core Decode Scorer (`T == 1`)!
// 0.5 KB SMEM (max occupancy!), ZERO SMEM reads in inner loop, 100% coalesced `ldg_stream_u4` (L2::evict_first!),
// 1 page-table lookup per 16 keys, and ONLY 4 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` per 16 keys!
// Wave N5: 768-thread (24 warps/CTA) FP8 TC T=1 DSA Scorer at <= 170 CTAs (1 CTA/SM, 384 keys/tile/CTA)!
// 170 x 384 = 65,280 keys in ONE balanced wave (eliminates 362 empty CTAs on short ctx & tail wave @ 64K)!
template <bool DEV_POS_ONLY, typename QIdxT, typename WIdxT>
__global__ __launch_bounds__(768, 1)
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
    if (topk_bypass > 0 && pos_q + 1 <= topk_bypass) {
        nemo_pdl_trigger();
        return;
    }

    const int k_limit = DEV_POS_ONLY ? (pos_q + 1) : kv_len;
    const int tile0   = static_cast<int>(blockIdx.x) * 384;
    if (tile0 >= k_limit) {
        nemo_pdl_trigger();
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x); // 0..767 (24 warps x 16 keys = 384 keys/tile!)
    const int warp = tid >> 5;                      // 0..23
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    __shared__ alignas(16) uint8_t sh_q_fp8[HI][DI]; // 512 B!
    __shared__ float sh_w[HI];                       //  16 B!

    // Warps 0..3 quantize Q[0, warp, 0..127] -> E4M3 + UE8M0 ONCE per CTA!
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
        *reinterpret_cast<uint32_t*>(&sh_q_fp8[warp][c]) =
            f32x4_to_e4m3x4_u32(q0 * q_inv, q1 * q_inv, q2 * q_inv, q3 * q_inv);
        if (lane == 0) {
            sh_w[warp] = to_f32(w_idx[warp]) * weight_scale * ue8m0_to_f32(q_ue8);
        }
    }
    __syncthreads();

    uint32_t qb00 = 0u, qb01 = 0u, qb10 = 0u, qb11 = 0u;
    uint32_t qb20 = 0u, qb21 = 0u, qb30 = 0u, qb31 = 0u;
    if (g < HI) {
        const uint4 qlo = *reinterpret_cast<const uint4*>(&sh_q_fp8[g][tr * 16]);
        const uint4 qhi = *reinterpret_cast<const uint4*>(&sh_q_fp8[g][64 + tr * 16]);
        qb00 = qlo.x; qb01 = qlo.y;
        qb10 = qlo.z; qb11 = qlo.w;
        qb20 = qhi.x; qb21 = qhi.y;
        qb30 = qhi.z; qb31 = qhi.w;
    }
    const float w0 = sh_w[0], w1 = sh_w[1], w2 = sh_w[2], w3 = sh_w[3];
    const uint64_t pol = optc_l2_evict_first_policy();
    const int grid_step = static_cast<int>(gridDim.x) * 384;

    nemo_pdl_wait();

    for (int tile_base = tile0; tile_base < k_limit; tile_base += grid_step) {
        const int s_base = tile_base + warp * 16; // always multiple of 16 -> single 512-tok page!
        if (s_base >= k_limit) continue;
        if (DEV_POS_ONLY && s_base > pos_q) continue;

        const int s_lo = s_base + g;
        const int s_hi = s_base + g + 8;
        const bool v_lo = (s_lo < k_limit) && (s_lo <= pos_q);
        const bool v_hi = (s_hi < k_limit) && (s_hi <= pos_q);

        uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = u0, u2 = u0, u3 = u0;
        uint8_t sc_lo_u8 = 127u, sc_hi_u8 = 127u;
        if (s_base <= pos_q) {
            const int page_id = __ldg(page_table + (s_base >> 9));
            const size_t page_base = static_cast<size_t>(page_id) * 512 + (s_base & 511);
            const size_t key_idx_lo = page_base + g;
            const size_t key_idx_hi = page_base + g + 8;
            if (v_lo) {
                const uint8_t* kp_lo = K_idx_pages_fp8 + key_idx_lo * DI;
                u0 = ldg_stream_u4(reinterpret_cast<const uint4*>(kp_lo + tr * 16), pol);
                u1 = ldg_stream_u4(reinterpret_cast<const uint4*>(kp_lo + 64 + tr * 16), pol);
                if (tr == 0) sc_lo_u8 = __ldg(K_idx_scales_ue8 + key_idx_lo);
            }
            if (v_hi) {
                const uint8_t* kp_hi = K_idx_pages_fp8 + key_idx_hi * DI;
                u2 = ldg_stream_u4(reinterpret_cast<const uint4*>(kp_hi + tr * 16), pol);
                u3 = ldg_stream_u4(reinterpret_cast<const uint4*>(kp_hi + 64 + tr * 16), pol);
                if (tr == 0) sc_hi_u8 = __ldg(K_idx_scales_ue8 + key_idx_hi);
            }
        }

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u0.x), "r"(u2.x), "r"(u0.y), "r"(u2.y), "r"(qb00), "r"(qb01));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u0.z), "r"(u2.z), "r"(u0.w), "r"(u2.w), "r"(qb10), "r"(qb11));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u1.x), "r"(u3.x), "r"(u1.y), "r"(u3.y), "r"(qb20), "r"(qb21));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(u1.z), "r"(u3.z), "r"(u1.w), "r"(u3.w), "r"(qb30), "r"(qb31));

        const float wa = (tr == 0) ? w0 : ((tr == 1) ? w2 : 0.0f);
        const float wb = (tr == 0) ? w1 : ((tr == 1) ? w3 : 0.0f);
        float p_lo = fmaf(wa, fmaxf(d0, 0.0f), wb * fmaxf(d1, 0.0f));
        float p_hi = fmaf(wa, fmaxf(d2, 0.0f), wb * fmaxf(d3, 0.0f));
        p_lo += __shfl_xor_sync(0xffffffffu, p_lo, 1);
        p_hi += __shfl_xor_sync(0xffffffffu, p_hi, 1);

        if (tr == 0) {
            if (v_lo) {
                scores[s_lo] = p_lo * ue8m0_to_f32(sc_lo_u8);
            } else if (!DEV_POS_ONLY && s_lo < kv_len) {
                scores[s_lo] = __uint_as_float(0xFF800000u);
            }
            if (v_hi) {
                scores[s_hi] = p_hi * ue8m0_to_f32(sc_hi_u8);
            } else if (!DEV_POS_ONLY && s_hi < kv_len) {
                scores[s_hi] = __uint_as_float(0xFF800000u);
            }
        }
    }
    nemo_pdl_trigger();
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
        // Wave N5: 768-thr (24 warps/CTA, 384 keys/tile) capped at <= 170 CTAs -> 1 balanced wave @ 64K!
        const int k_tiles  = (kv_len + 383) / 384;
        const int k_blocks = (k_tiles < 170) ? ((k_tiles > 0) ? k_tiles : 1) : 170;
        nemo_launch_pdl(
            dim3(k_blocks), dim3(768), 0, stream,
            dsa_indexer_score_fp8_t1_kernel<false, QIdxT, WIdxT>,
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
        const int k_tiles  = (max_ctx + 383) / 384;
        const int k_blocks = (k_tiles < 170) ? ((k_tiles > 0) ? k_tiles : 1) : 170;
        nemo_launch_pdl(
            dim3(k_blocks), dim3(768), 0, stream,
            dsa_indexer_score_fp8_t1_kernel<true, QIdxT, WIdxT>,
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
static constexpr int kDsaTopkMultiMaxC0  = 16384; // Prevents 1-CTA fallback on skewed/ReLU-clustered 64K scores!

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
        nemo_pdl_trigger();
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
    nemo_pdl_wait();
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
    nemo_pdl_trigger();
}

// Fast 2-pass (<=65536) / 3-pass (<=16M) 8-bit SMEM Radix Sort of `2048` non-negative int32 indices
// using hardware `__match_any_sync` (ONLY 8 CTA barriers for 64K vs 27 barriers for bitonic sort!).
__device__ __forceinline__ int32_t* dsa_smem_radix_sort_asc_2048(
    int32_t* __restrict__ sh_a,
    int32_t* __restrict__ sh_b,
    uint16_t sh_w_cnt[8][256],
    int32_t* __restrict__ sh_warp_scan,
    int n_passes, int tid, int warp, int lane
) {
    int32_t* cur_in  = sh_a;
    int32_t* cur_out = sh_b;
    for (int pass = 0; pass < n_passes; ++pass) {
        const int shift = pass * 8;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            sh_w_cnt[warp][lane + b * 32] = 0u;
        }
        __syncwarp();

        int32_t  my_val[8];
        uint16_t my_rank[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int32_t v = cur_in[warp * 256 + r * 32 + lane];
            const uint32_t b = (static_cast<uint32_t>(v) >> shift) & 0xFFu;
            const uint32_t eq_mask = __match_any_sync(0xffffffffu, b);
            const int32_t  local_r = __popc(eq_mask & ((1u << lane) - 1u));
            const int32_t  cnt_b   = __popc(eq_mask);
            const uint16_t base_b  = sh_w_cnt[warp][b];
            my_val[r]  = v;
            my_rank[r] = static_cast<uint16_t>(base_b + local_r);
            __syncwarp();
            if (local_r == 0) sh_w_cnt[warp][b] = static_cast<uint16_t>(base_b + cnt_b);
            __syncwarp();
        }
        __syncthreads();

        uint16_t w_off[8];
        uint16_t tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            w_off[w] = tot;
            tot = static_cast<uint16_t>(tot + sh_w_cnt[w][tid]);
        }
        int32_t scan = static_cast<int32_t>(tot);
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan += up;
        }
        if (lane == 31) sh_warp_scan[warp] = scan;
        __syncthreads();
        if (warp == 0) {
            const int32_t wv = (lane < 8) ? sh_warp_scan[lane] : 0;
            int32_t ws = wv;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t up = __shfl_up_sync(0xffffffffu, ws, o);
                if (lane >= o) ws += up;
            }
            if (lane < 8) sh_warp_scan[lane] = ws - wv;
        }
        __syncthreads();

        const uint16_t g_off = static_cast<uint16_t>(sh_warp_scan[warp] + (scan - static_cast<int32_t>(tot)));
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sh_w_cnt[w][tid] = static_cast<uint16_t>(g_off + w_off[w]);
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t b = (static_cast<uint32_t>(my_val[r]) >> shift) & 0xFFu;
            cur_out[sh_w_cnt[warp][b] + my_rank[r]] = my_val[r];
        }
        __syncthreads();

        int32_t* tmp = cur_in;
        cur_in  = cur_out;
        cur_out = tmp;
    }
    return cur_in;
}

// Wave N3 Lever N3-G: Lean Pass 2 (`20.6 KB` SMEM <= 24 KB -> 4+ CTAs/SM vs 41 KB 1 CTA/SM!),
// L2-resident `cand_key/idx` (supports `c0 <= 16,384`!), zero-barrier warp compaction,
// 2-pass `__match_any_sync` 8-bit SMEM Radix Sort (8 barriers vs 27!), and PDL!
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

    nemo_pdl_wait();

    const int causal_len = DEV_POS_SKIP_SHORT ? (pos_ids[t] + 1) : min(kv_len, pos_ids[t] + 1);
    if (causal_len <= topk) {
        nemo_pdl_trigger();
        return;
    }

    DsaTopkMultiSlot& slot = g_dsa_topk_multi_ws[t];
    const uint32_t bin0     = __ldcg(&slot.bin0);
    const int32_t  gt0      = __ldcg(&slot.gt0);
    const int32_t  c0       = __ldcg(&slot.c0);
    const int32_t  rem0     = __ldcg(&slot.rem0);
    const int32_t  fallback = __ldcg(&slot.fallback);

    const float* srow = scores + static_cast<size_t>(t) * score_stride;
    int32_t* out_row  = topk_indices + static_cast<size_t>(t) * topk;

    // Total static SMEM = 8,192 + 8,192 + 4,096 + ~128 = 20,608 B (20.1 KB <= 24 KB -> 4+ CTAs/SM!)
    __shared__ uint32_t sh_hist[2048];      // 8,192 B (aliased with sh_sort_a[2048]!)
    __shared__ int32_t  sh_sort_b[2048];    // 8,192 B
    __shared__ uint16_t sh_w_cnt[8][256];   // 4,096 B
    __shared__ int32_t  sh_warp_gt[8];
    __shared__ int32_t  sh_warp_eq[8];
    __shared__ int32_t  sh_base_gt;
    __shared__ int32_t  sh_base_eq;
    __shared__ uint32_t sh_bin;
    __shared__ int32_t  sh_gt;
    __shared__ int32_t  sh_cnt;
    __shared__ int32_t  sh_rem;
    __shared__ int32_t  sh_is_last;

    // Rare fallback when boundary 12-bit bin has > 16,384 items (e.g. ReLU-zero or all-equal 64K scores!)
    // Wave N5: 4x float4 vectorized scans + zero-barrier warp-ballot `gt` compaction + early-stop `eq` collection!
    if (fallback != 0) {
        if (b != 0) { nemo_pdl_trigger(); return; }
        const bool aligned16_fb = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
        const int n4_fb = aligned16_fb ? (causal_len >> 2) : 0;
        const int tail_fb = n4_fb << 2;

        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int s4 = tid; s4 < n4_fb; s4 += 256) {
            const float4 v = *reinterpret_cast<const float4*>(srow + s4 * 4);
            const uint32_t k0 = float_to_sortable_u32(v.x);
            const uint32_t k1 = float_to_sortable_u32(v.y);
            const uint32_t k2 = float_to_sortable_u32(v.z);
            const uint32_t k3 = float_to_sortable_u32(v.w);
            if ((k0 >> 20) == bin0) atomicAdd(&sh_hist[(k0 >> 10) & 0x3FFu], 1u);
            if ((k1 >> 20) == bin0) atomicAdd(&sh_hist[(k1 >> 10) & 0x3FFu], 1u);
            if ((k2 >> 20) == bin0) atomicAdd(&sh_hist[(k2 >> 10) & 0x3FFu], 1u);
            if ((k3 >> 20) == bin0) atomicAdd(&sh_hist[(k3 >> 10) & 0x3FFu], 1u);
        }
        for (int s = tail_fb + tid; s < causal_len; s += 256) {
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
        for (int s4 = tid; s4 < n4_fb; s4 += 256) {
            const float4 v = *reinterpret_cast<const float4*>(srow + s4 * 4);
            const uint32_t k0 = float_to_sortable_u32(v.x);
            const uint32_t k1 = float_to_sortable_u32(v.y);
            const uint32_t k2 = float_to_sortable_u32(v.z);
            const uint32_t k3 = float_to_sortable_u32(v.w);
            if ((k0 >> 10) == prefix22) atomicAdd(&sh_hist[k0 & 0x3FFu], 1u);
            if ((k1 >> 10) == prefix22) atomicAdd(&sh_hist[k1 & 0x3FFu], 1u);
            if ((k2 >> 10) == prefix22) atomicAdd(&sh_hist[k2 & 0x3FFu], 1u);
            if ((k3 >> 10) == prefix22) atomicAdd(&sh_hist[k3 & 0x3FFu], 1u);
        }
        for (int s = tail_fb + tid; s < causal_len; s += 256) {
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
        for (int s0 = 0; s0 < causal_len; s0 += 1024) {
            const int sb = s0 + tid * 4;
            uint32_t m_gt = 0u, m_eq = 0u;
            const bool need_eq = (sh_base_eq < rem_eq);
            if (aligned16_fb && sb + 4 <= causal_len) {
                const float4 v = *reinterpret_cast<const float4*>(srow + sb);
                const uint32_t k0 = float_to_sortable_u32(v.x);
                const uint32_t k1 = float_to_sortable_u32(v.y);
                const uint32_t k2 = float_to_sortable_u32(v.z);
                const uint32_t k3 = float_to_sortable_u32(v.w);
                m_gt = ((k0 > thresh) ? 1u : 0u) | ((k1 > thresh) ? 2u : 0u) |
                       ((k2 > thresh) ? 4u : 0u) | ((k3 > thresh) ? 8u : 0u);
                if (need_eq) {
                    m_eq = ((k0 == thresh) ? 1u : 0u) | ((k1 == thresh) ? 2u : 0u) |
                           ((k2 == thresh) ? 4u : 0u) | ((k3 == thresh) ? 8u : 0u);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (sb + u < causal_len) {
                        const uint32_t ku = float_to_sortable_u32(srow[sb + u]);
                        if (ku > thresh) m_gt |= (1u << u);
                        else if (need_eq && ku == thresh) m_eq |= (1u << u);
                    }
                }
            }
            // Zero-barrier warp-atomic emit for ALL `gt` elements (sorted ascending immediately after!)
            if (__any_sync(0xffffffffu, m_gt != 0u)) {
                const int32_t my_gt = __popc(m_gt);
                int32_t w_gt = my_gt;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int32_t ug = __shfl_up_sync(0xffffffffu, w_gt, o);
                    if (lane >= o) w_gt += ug;
                }
                int32_t w_base = 0;
                if (lane == 31 && w_gt > 0) w_base = atomicAdd(&sh_base_gt, w_gt);
                w_base = __shfl_sync(0xffffffffu, w_base, 31);
                int32_t dst_gt = w_base + (w_gt - my_gt);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (m_gt & (1u << u)) {
                        if (dst_gt < gt_cnt) out_row[dst_gt] = sb + u;
                        ++dst_gt;
                    }
                }
            }
            // Exact smallest-index order ONLY while `sh_base_eq < rem_eq`!
            if (need_eq) {
                const int32_t my_eq = __popc(m_eq);
                int32_t w_eq = my_eq;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int32_t ue = __shfl_up_sync(0xffffffffu, w_eq, o);
                    if (lane >= o) w_eq += ue;
                }
                if (lane == 31) sh_warp_eq[warp] = w_eq;
                __syncthreads();
                if (warp == 0) {
                    const int32_t we = (lane < 8) ? sh_warp_eq[lane] : 0;
                    int32_t se = we;
                    #pragma unroll
                    for (int o = 1; o < 8; o <<= 1) {
                        const int32_t ue = __shfl_up_sync(0xffffffffu, se, o);
                        if (lane >= o) se += ue;
                    }
                    if (lane < 8) sh_warp_eq[lane] = se - we;
                }
                __syncthreads();
                const int32_t beq = sh_base_eq;
                if (m_eq != 0u) {
                    int32_t ep = beq + sh_warp_eq[warp] + (w_eq - my_eq);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (m_eq & (1u << u)) {
                            if (ep < rem_eq) out_row[gt_cnt + ep] = sb + u;
                            ++ep;
                        }
                    }
                }
                __syncthreads();
                if (tid == 255) {
                    sh_base_eq = beq + sh_warp_eq[7] + w_eq;
                }
                __syncthreads();
            }
        }
        if (topk <= 2048) {
            __syncthreads();
            int32_t* sh_sort_a = reinterpret_cast<int32_t*>(sh_hist);
            const int n_passes = (causal_len <= 65536 && topk == 2048) ? 2
                               : (causal_len <= 65535) ? 2
                               : (causal_len <= 16777215) ? 3 : 4;
            const int32_t sent = (n_passes == 2) ? 0x0000FFFF : ((n_passes == 3) ? 0x00FFFFFF : 0x7FFFFFFF);
            for (int i = tid; i < 2048; i += 256) sh_sort_a[i] = (i < topk) ? out_row[i] : sent;
            __syncthreads();
            int32_t* sorted = dsa_smem_radix_sort_asc_2048(sh_sort_a, sh_sort_b, sh_w_cnt, sh_warp_gt, n_passes, tid, warp, lane);
            for (int i = tid; i < topk; i += 256) out_row[i] = sorted[i];
        }
        nemo_pdl_trigger();
        return;
    }

    // Normal multi-CTA parallel gather + FUSED 10-bit middle histogram `(key >> 10) & 0x3FF`!
    // Reuses `slot.hist[0..1023]` (already zeroed by pass1) so the last CTA skips the entire `c0` pass-1 scan!
    const bool do_mid_hist = (rem0 < c0);
    if (do_mid_hist) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
    }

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
        if (do_mid_hist && m_eq != 0u) {
            if (m_eq & 1u) atomicAdd(&sh_hist[(k0 >> 10) & 0x3FFu], 1u);
            if (m_eq & 2u) atomicAdd(&sh_hist[(k1 >> 10) & 0x3FFu], 1u);
            if (m_eq & 4u) atomicAdd(&sh_hist[(k2 >> 10) & 0x3FFu], 1u);
            if (m_eq & 8u) atomicAdd(&sh_hist[(k3 >> 10) & 0x3FFu], 1u);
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

    if (do_mid_hist) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const uint32_t c = sh_hist[idx];
            if (c != 0u) atomicAdd(&slot.hist[idx], c);
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&slot.done_p2, 1u);
        sh_is_last = (prev == static_cast<uint32_t>(G - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) {
        nemo_pdl_trigger();
        return;
    }

    // Last CTA: read L2-resident slot.cand_key/idx directly (ZERO 32 KB SMEM staging -> 20 KB total SMEM!)
    int32_t* sh_sort_a = reinterpret_cast<int32_t*>(sh_hist);
    const bool sort_in_smem = (topk <= 2048);
    if (rem0 == c0) {
        if (sort_in_smem) {
            for (int i = tid; i < c0; i += 256) sh_sort_a[gt0 + i] = __ldcg(&slot.cand_idx[i]);
        } else {
            for (int i = tid; i < c0; i += 256) out_row[gt0 + i] = __ldcg(&slot.cand_idx[i]);
        }
    } else {
        // Pass 1 ALREADY DONE IN PARALLEL across all G CTAs! Load 10-bit middle hist & zero `slot.hist[0..1023]`!
        {
            const uint4 v = __ldcg(reinterpret_cast<const uint4*>(slot.hist) + tid);
            reinterpret_cast<uint4*>(sh_hist)[tid] = v;
            reinterpret_cast<uint4*>(slot.hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem0, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t prefix22 = (bin0 << 10) | sh_bin;
        const int32_t  rem1     = sh_rem;

        // Pass 2: 10-bit LSB radix (key & 0x3FF) with 4x vectorized uint4 __ldcg!
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        const int c0_n4 = c0 >> 2;
        for (int i4 = tid; i4 < c0_n4; i4 += 256) {
            const uint4 kv = __ldcg(reinterpret_cast<const uint4*>(slot.cand_key) + i4);
            if ((kv.x >> 10) == prefix22) atomicAdd(&sh_hist[kv.x & 0x3FFu], 1u);
            if ((kv.y >> 10) == prefix22) atomicAdd(&sh_hist[kv.y & 0x3FFu], 1u);
            if ((kv.z >> 10) == prefix22) atomicAdd(&sh_hist[kv.z & 0x3FFu], 1u);
            if ((kv.w >> 10) == prefix22) atomicAdd(&sh_hist[kv.w & 0x3FFu], 1u);
        }
        for (int i = (c0_n4 << 2) + tid; i < c0; i += 256) {
            const uint32_t k = __ldcg(&slot.cand_key[i]);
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
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_hist[tid + i * 256] = 0u;
            __syncthreads();
            for (int i = tid; i < c0; i += 256) {
                if (__ldcg(&slot.cand_key[i]) == thresh) {
                    atomicAdd(&sh_hist[(static_cast<uint32_t>(__ldcg(&slot.cand_idx[i])) >> 20) & 0x7FFu], 1u);
                }
            }
            __syncthreads();
            dsa_radix_find_bin_asc<2048>(sh_hist, rem_eq, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
            const uint32_t ip11 = sh_bin;
            const int32_t  ir1  = sh_rem;

            #pragma unroll
            for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
            __syncthreads();
            for (int i = tid; i < c0; i += 256) {
                if (__ldcg(&slot.cand_key[i]) == thresh) {
                    const uint32_t u = static_cast<uint32_t>(__ldcg(&slot.cand_idx[i]));
                    if ((u >> 20) == ip11) atomicAdd(&sh_hist[(u >> 10) & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            dsa_radix_find_bin_asc<1024>(sh_hist, ir1, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
            const uint32_t ip21 = (ip11 << 10) | sh_bin;
            const int32_t  ir2  = sh_rem;

            #pragma unroll
            for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
            __syncthreads();
            for (int i = tid; i < c0; i += 256) {
                if (__ldcg(&slot.cand_key[i]) == thresh) {
                    const uint32_t u = static_cast<uint32_t>(__ldcg(&slot.cand_idx[i]));
                    if ((u >> 10) == ip21) atomicAdd(&sh_hist[u & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            dsa_radix_find_bin_asc<1024>(sh_hist, ir2, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
            idx_thresh = static_cast<int32_t>((ip21 << 10) | sh_bin);
        }

        // Zero-barrier warp-ballot compaction directly into SMEM `sh_sort_a[gt0..topk-1]` when `topk <= 2048`
        // (eliminates global write+read round-trip AND removes `__threadfence()` before radix sort!)
        int32_t* dst_buf = sort_in_smem ? sh_sort_a : out_row;
        if (tid == 0) { sh_base_gt = 0; sh_base_eq = 0; }
        __syncthreads();

        for (int i4 = tid; i4 < c0_n4; i4 += 256) {
            const uint4 kv = __ldcg(reinterpret_cast<const uint4*>(slot.cand_key) + i4);
            const int4  iv = __ldcg(reinterpret_cast<const int4*>(slot.cand_idx) + i4);
            const uint32_t ks[4] = {kv.x, kv.y, kv.z, kv.w};
            const int32_t  is[4] = {iv.x, iv.y, iv.z, iv.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const bool is_gt = (ks[u] > thresh);
                const bool is_eq = (ks[u] == thresh) && (is[u] <= idx_thresh);
                const uint32_t m_gt = __ballot_sync(__activemask(), is_gt);
                const uint32_t m_eq = __ballot_sync(__activemask(), is_eq);
                if (is_gt) {
                    const int32_t cnt_w  = __popc(m_gt);
                    const int32_t l_gt   = __popc(m_gt & ((1u << lane) - 1u));
                    const int32_t leader = __ffs(m_gt) - 1;
                    int32_t base = 0;
                    if (lane == leader) base = atomicAdd(&sh_base_gt, cnt_w);
                    base = __shfl_sync(m_gt, base, leader);
                    const int32_t dst = base + l_gt;
                    if (dst < gt1) dst_buf[gt0 + dst] = is[u];
                } else if (is_eq) {
                    const int32_t cnt_w  = __popc(m_eq);
                    const int32_t l_eq   = __popc(m_eq & ((1u << lane) - 1u));
                    const int32_t leader = __ffs(m_eq) - 1;
                    int32_t base = 0;
                    if (lane == leader) base = atomicAdd(&sh_base_eq, cnt_w);
                    base = __shfl_sync(m_eq, base, leader);
                    const int32_t ep = base + l_eq;
                    if (ep < rem_eq) dst_buf[gt0 + gt1 + ep] = is[u];
                }
            }
        }
        for (int i = (c0_n4 << 2) + tid; i < c0; i += 256) {
            const uint32_t k = __ldcg(&slot.cand_key[i]);
            const int32_t  orig_s = __ldcg(&slot.cand_idx[i]);
            const bool is_gt = (k > thresh);
            const bool is_eq = (k == thresh) && (orig_s <= idx_thresh);
            const uint32_t m_gt = __ballot_sync(__activemask(), is_gt);
            const uint32_t m_eq = __ballot_sync(__activemask(), is_eq);
            if (is_gt) {
                const int32_t cnt_w = __popc(m_gt);
                const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
                const int32_t leader = __ffs(m_gt) - 1;
                int32_t base = 0;
                if (lane == leader) base = atomicAdd(&sh_base_gt, cnt_w);
                base = __shfl_sync(m_gt, base, leader);
                const int32_t dst = base + l_gt;
                if (dst < gt1) dst_buf[gt0 + dst] = orig_s;
            } else if (is_eq) {
                const int32_t cnt_w = __popc(m_eq);
                const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
                const int32_t leader = __ffs(m_eq) - 1;
                int32_t base = 0;
                if (lane == leader) base = atomicAdd(&sh_base_eq, cnt_w);
                base = __shfl_sync(m_eq, base, leader);
                const int32_t ep = base + l_eq;
                if (ep < rem_eq) dst_buf[gt0 + gt1 + ep] = orig_s;
            }
        }
    }

    // Fast deterministic ascending 8-bit SMEM Radix Sort of out_row[0..topk-1] (8 barriers at 64K vs 27!)
    if (sort_in_smem) {
        const int n_passes = (causal_len <= 65536 && topk == 2048) ? 2
                           : (causal_len <= 65535) ? 2
                           : (causal_len <= 16777215) ? 3 : 4;
        const int32_t sent = (n_passes == 2) ? 0x0000FFFF : ((n_passes == 3) ? 0x00FFFFFF : 0x7FFFFFFF);
        // `sh_sort_a[gt0..topk-1]` is ALREADY populated in SMEM; load ONLY `0..gt0-1` + sentinels!
        for (int i = tid; i < gt0; i += 256) {
            sh_sort_a[i] = __ldcg(out_row + i);
        }
        for (int i = topk + tid; i < 2048; i += 256) {
            sh_sort_a[i] = sent;
        }
        __syncthreads();

        int32_t* sorted = dsa_smem_radix_sort_asc_2048(sh_sort_a, sh_sort_b, sh_w_cnt, sh_warp_gt, n_passes, tid, warp, lane);
        for (int i = tid; i < topk; i += 256) {
            out_row[i] = sorted[i];
        }
    }

    if (tid == 0) {
        slot.gt_cursor = 0;
        slot.eq_cursor = 0;
        slot.done_p2   = 0u;
    }
    nemo_pdl_trigger();
}

inline int choose_dsa_topk_multi_ctas(int T, int max_len) {
    // Wave N5: 64 CTAs @ 64K gives 100% active 256-thread float4 waves (1024 floats/CTA),
    // 2x lower global atomic contention on slot.hist/cursors, and 2x fewer empty CTAs on short ctx!
    if (T <= 1) return (max_len >= 32768) ? 64 : ((max_len >= 16384) ? 32 : 16);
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
        nemo_launch_pdl(
            grid, dim3(256), 0, stream,
            dsa_topk_multi_pass1_kernel<false>,
            scores, pos_ids, topk_indices, T, kv_len, score_stride, topk, G);
        nemo_launch_pdl(
            grid, dim3(256), 0, stream,
            dsa_topk_multi_pass2_kernel<false>,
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
        nemo_launch_pdl(
            grid, dim3(256), 0, stream,
            dsa_topk_multi_pass1_kernel<true>,
            scores, pos_ids, topk_indices, T, score_stride, score_stride, topk, G);
        nemo_launch_pdl(
            grid, dim3(256), 0, stream,
            dsa_topk_multi_pass2_kernel<true>,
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
//     Wave N3 Lever N3-G: 128-Split FlashDecode (`75%` RTX 5090 SM occupancy vs 19% at 32!),
//     BK=16 (1 warp/KV token, uint2 K8V8 / uint4 FP16 L2::evict_first loads), empty-split early exit,
//     SMEM active-split combine compaction, and PDL!
static constexpr int kNopeMqaDecodeSplits = 128;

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
    constexpr int BK = 16;

    const int sp   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    if (t >= T || sp >= n_splits) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int hq   = tid >> 5;                      // 0..15 (1 warp per Q head & 1 warp per KV token!)
    const int lane = tid & 31;                      // 0..31 (8 dims/lane)

    // Wave N5: Check `sp >= active_splits` BEFORE `nemo_pdl_wait()` so inactive splits exit immediately!
    constexpr int kSplitTile = 16; // matches BK = 16 -> 1 full KV tile per active split!
    const int causal_len    = pos_ids[t] + 1;
    const bool use_sparse   = (sparse_idx != nullptr) && (causal_len > topk);
    const int total_items   = use_sparse ? topk : causal_len;
    const int active_splits = min(n_splits, max(1, (total_items + kSplitTile - 1) / kSplitTile));

    if (sp >= active_splits) {
        nemo_pdl_trigger();
        return;
    }

    nemo_pdl_wait();

    const int chunk = (total_items + active_splits - 1) / active_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);
    const size_t sp_idx = (static_cast<size_t>(t) * HQ + hq) * n_splits + sp;

    if (beg >= end) {
        if (lane == 0) {
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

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

    __shared__ float sh_K[BK][D];  // 16,384 B
    __shared__ float sh_V[BK][D];  // 16,384 B (total 32.8 KB <= 48 KB!)
    __shared__ int32_t sh_valid[BK];

    const int32_t* srow = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;
    const uint64_t pol  = optc_l2_evict_first_policy();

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

        // 1 warp per KV token (16 warps x 32 lanes x 8 dims = 16 x 256): 1 page lookup + 1 scale lookup per warp!
        const int k_j = hq;         // 0..15
        const int d0  = lane * 8;   // 0, 8, ..., 248
        const int pos = sh_valid[k_j];
        if (pos >= 0) {
            const int page_id = __ldg(page_table + (pos >> 9));
            const int slot    = pos & 511;
            const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
            const size_t off     = tok_idx * D + d0;
            if constexpr (!USE_K8V8) {
                const uint4 kr = ldg_stream_u4(reinterpret_cast<const uint4*>(K_pages_f16 + off), pol);
                const uint4 vr = ldg_stream_u4(reinterpret_cast<const uint4*>(V_pages_f16 + off), pol);
                const __half2* kh = reinterpret_cast<const __half2*>(&kr);
                const __half2* vh = reinterpret_cast<const __half2*>(&vr);
                const float2 k0 = __half22float2(kh[0]), k1 = __half22float2(kh[1]);
                const float2 k2 = __half22float2(kh[2]), k3 = __half22float2(kh[3]);
                const float2 v0 = __half22float2(vh[0]), v1 = __half22float2(vh[1]);
                const float2 v2 = __half22float2(vh[2]), v3 = __half22float2(vh[3]);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(k0.x, k0.y, k1.x, k1.y);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(k2.x, k2.y, k3.x, k3.y);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(v0.x, v0.y, v1.x, v1.y);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(v2.x, v2.y, v3.x, v3.y);
            } else {
                const float ksc = __ldg(K_scales + tok_idx);
                const float vsc = __ldg(V_scales + tok_idx);
                const uint2 kr = ldg_stream_u2(reinterpret_cast<const uint2*>(K_pages_i8 + off), pol);
                const uint2 vr = ldg_stream_u2(reinterpret_cast<const uint2*>(V_pages_i8 + off), pol);
                const char4 k0 = *reinterpret_cast<const char4*>(&kr.x);
                const char4 k1 = *reinterpret_cast<const char4*>(&kr.y);
                const char4 v0 = *reinterpret_cast<const char4*>(&vr.x);
                const char4 v1 = *reinterpret_cast<const char4*>(&vr.y);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) =
                    make_float4(k0.x * ksc, k0.y * ksc, k0.z * ksc, k0.w * ksc);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) =
                    make_float4(k1.x * ksc, k1.y * ksc, k1.z * ksc, k1.w * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) =
                    make_float4(v0.x * vsc, v0.y * vsc, v0.z * vsc, v0.w * vsc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) =
                    make_float4(v1.x * vsc, v1.y * vsc, v1.z * vsc, v1.w * vsc);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < BK; ++j) {
            if (j >= n_cur || sh_valid[j] < 0) continue;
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
        if (base + BK < end) __syncthreads();
    }

    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    *reinterpret_cast<float4*>(op + 0) = o_lo;
    *reinterpret_cast<float4*>(op + 4) = o_hi;
    nemo_pdl_trigger();
}

// K4V4 Split-KV FlashDecode kernel (`BK = 16`, 1 warp/token, uint32 4B = 8 nibbles/thread, early exit, PDL!)
template <typename QInT = __half>
__global__ __launch_bounds__(512)
void nope_mqa_decode_k4v4_split_kernel(
    const QInT* __restrict__ Q,             // [T, Hq, 256]
    const uint8_t* __restrict__ K_pages_u4, // [P, 512, 128]
    const uint8_t* __restrict__ V_pages_u4, // [P, 512, 128]
    const float* __restrict__ K_scales,     // [P, 512]
    const float* __restrict__ V_scales,     // [P, 512]
    const int32_t* __restrict__ page_table, // [max_pages]
    const int32_t* __restrict__ pos_ids,    // [T]
    const int32_t* __restrict__ sparse_idx, // optional [T, topk]
    int topk, int n_splits,
    float* __restrict__ part_m,             // [T, Hq, n_splits]
    float* __restrict__ part_l,             // [T, Hq, n_splits]
    float* __restrict__ part_o,             // [T, Hq, n_splits, 256]
    int T, int Hq, float scale
) {
    constexpr int D  = 256;
    constexpr int BK = 16;

    const int sp = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    if (t >= T || sp >= n_splits) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int hq   = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    constexpr int kSplitTile = 16;
    const int causal_len    = pos_ids[t] + 1;
    const bool use_sparse   = (sparse_idx != nullptr) && (causal_len > topk);
    const int total_items   = use_sparse ? topk : causal_len;
    const int active_splits = min(n_splits, max(1, (total_items + kSplitTile - 1) / kSplitTile));

    if (sp >= active_splits) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    nemo_pdl_wait();

    const int chunk = (total_items + active_splits - 1) / active_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);

    if (beg >= end) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    float4 q_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    if (hq < Hq) {
        const QInT* qptr = Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
        q_lo = make_float4(to_f32(qptr[0]) * scale, to_f32(qptr[1]) * scale,
                           to_f32(qptr[2]) * scale, to_f32(qptr[3]) * scale);
        q_hi = make_float4(to_f32(qptr[4]) * scale, to_f32(qptr[5]) * scale,
                           to_f32(qptr[6]) * scale, to_f32(qptr[7]) * scale);
    }

    float4 o_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 o_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float sh_K[BK][D];
    __shared__ float sh_V[BK][D];
    __shared__ int32_t sh_valid[BK];

    const int32_t* srow = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;
    const uint64_t pol  = optc_l2_evict_first_policy();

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

        const int k_j = hq;
        const int b0  = lane * 4; // 4 packed bytes = 8 nibbles -> 8 dims!
        const int d0  = lane * 8;
        const int pos = sh_valid[k_j];
        if (pos >= 0) {
            const int page_id = __ldg(page_table + (pos >> 9));
            const int slot    = pos & 511;
            const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
            const float ksc = __ldg(K_scales + tok_idx);
            const float vsc = __ldg(V_scales + tok_idx);
            const uint32_t kw = ldg_stream_u32(reinterpret_cast<const uint32_t*>(K_pages_u4 + tok_idx * 128 + b0), pol);
            const uint32_t vw = ldg_stream_u32(reinterpret_cast<const uint32_t*>(V_pages_u4 + tok_idx * 128 + b0), pol);
            *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(
                static_cast<float>(static_cast<int>((kw >> 0)  & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 4)  & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 8)  & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 12) & 0xFu) - 8) * ksc);
            *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(
                static_cast<float>(static_cast<int>((kw >> 16) & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 20) & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 24) & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 28) & 0xFu) - 8) * ksc);
            *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(
                static_cast<float>(static_cast<int>((vw >> 0)  & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 4)  & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 8)  & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 12) & 0xFu) - 8) * vsc);
            *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(
                static_cast<float>(static_cast<int>((vw >> 16) & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 20) & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 24) & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 28) & 0xFu) - 8) * vsc);
        }
        __syncthreads();

        if (hq < Hq) {
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (j >= n_cur || sh_valid[j] < 0) continue;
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
        }
        if (base + BK < end) __syncthreads();
    }

    if (hq < Hq) {
        const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
        if (lane == 0) { part_m[sp_idx] = m_i; part_l[sp_idx] = l_i; }
        float* op = part_o + sp_idx * D + lane * 8;
        *reinterpret_cast<float4*>(op + 0) = o_lo;
        *reinterpret_cast<float4*>(op + 4) = o_hi;
    }
    nemo_pdl_trigger();
}

// Fast SMEM active-split combine kernel (zero redundant part_m/part_l reads, skips empty splits, PDL!)
template <typename OutT>
__global__ __launch_bounds__(256)
void nope_mqa_decode_combine_kernel(
    const float* __restrict__ part_m, // [T, Hq, n_splits]
    const float* __restrict__ part_l, // [T, Hq, n_splits]
    const float* __restrict__ part_o, // [T, Hq, n_splits, 256]
    OutT* __restrict__ out,           // [T, Hq, 256]
    int T, int Hq, int n_splits
) {
    const int hq  = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(threadIdx.x); // 0..255
    if (t >= T || hq >= Hq) return;

    nemo_pdl_wait();

    const size_t base = (static_cast<size_t>(t) * Hq + hq) * n_splits;

    if (n_splits <= 256) {
        const int warp = d >> 5;
        const int lane = d & 31;
        __shared__ float sh_m[256];
        __shared__ float sh_l[256];
        __shared__ float sh_act_a[256];
        __shared__ int   sh_act_s[256];
        __shared__ float sh_red[8];
        __shared__ int   sh_w_cnt[8];
        __shared__ int   sh_n_act;
        __shared__ float sh_inv_l;

        const float ls = (d < n_splits) ? part_l[base + d] : 0.0f;
        const float ms = (d < n_splits && ls > 0.0f) ? part_m[base + d] : -1e30f;
        sh_l[d] = ls;
        sh_m[d] = ms;

        float wm = ms;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
        if (lane == 0) sh_red[warp] = wm;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? sh_red[lane] : -1e30f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (lane == 0) sh_red[0] = m;
        }
        __syncthreads();
        const float m_max = sh_red[0];

        const bool is_act = (d < n_splits) && (ls > 0.0f);
        const float a_val = is_act ? expf(ms - m_max) : 0.0f;
        float wl = a_val * ls;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) wl += __shfl_xor_sync(0xffffffffu, wl, o);
        const uint32_t act_mask = __ballot_sync(0xffffffffu, is_act);
        const int l_off = __popc(act_mask & ((1u << lane) - 1u));
        if (lane == 0) {
            sh_red[warp]   = wl;
            sh_w_cnt[warp] = __popc(act_mask);
        }
        __syncthreads();
        if (warp == 0) {
            float sl = (lane < 8) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) sl += __shfl_xor_sync(0xffffffffu, sl, o);
            if (lane == 0) sh_inv_l = (sl > 0.0f) ? (1.0f / sl) : 0.0f;

            const int wc = (lane < 8) ? sh_w_cnt[lane] : 0;
            int sc = wc;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, sc, o);
                if (lane >= o) sc += up;
            }
            if (lane < 8) sh_w_cnt[lane] = sc - wc;
            if (lane == 7) sh_n_act = sc;
        }
        __syncthreads();
        if (is_act) {
            const int dst = sh_w_cnt[warp] + l_off;
            sh_act_s[dst] = d;
            sh_act_a[dst] = a_val;
        }
        __syncthreads();

        const int n_act = sh_n_act;
        const float inv_l = sh_inv_l;
        float o_acc = 0.0f;
        for (int k = 0; k < n_act; ++k) {
            const int s = sh_act_s[k];
            o_acc = fmaf(sh_act_a[k], part_o[(base + s) * 256 + d], o_acc);
        }
        nemo_pdl_trigger();
        out[(static_cast<size_t>(t) * Hq + hq) * 256 + d] = from_f32<OutT>(o_acc * inv_l);
        return;
    }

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
    nemo_pdl_trigger();
    out[(static_cast<size_t>(t) * Hq + hq) * 256 + d] = from_f32<OutT>(o_acc * inv_l);
}

// Wave N5: Adaptive-Split Split-Parallel float4 Combine Kernel (`dim3(Hq * 4, T)`, 256 thr = 16 split-groups x 16 float4s)!
//   - Computes exact on-device `active_splits = min(n_splits, max(1, cdiv(total_items, 16)))` matching `split_kernel`
//     (at pos=61, reduces ONLY 4 splits instead of 62..128!).
//   - 4x more CTAs (`64` vs `16` @ T=1) + 16-way split-parallel coalesced `float4` loads -> ~3x faster at 64K too!
//   - Fixed ascending `sg = 0..15` reduction order -> 100% deterministic `diff_bits=0`, 4.8 KB SMEM, 0B spills, PDL!
template <typename OutT, bool IS_TREE = false>
__global__ __launch_bounds__(256, 4)
void nope_mqa_decode_combine_adaptive_kernel(
    const float* __restrict__ part_m,          // [T, Hq, n_splits]
    const float* __restrict__ part_l,          // [T, Hq, n_splits]
    const float* __restrict__ part_o,          // [T, Hq, n_splits, 256]
    const int32_t* __restrict__ pos_ids,       // linear: [T]; tree: d_anchor_pos [1]
    const int32_t* __restrict__ d_tree_depth,  // tree only: [T]
    const int32_t* __restrict__ d_tree_size,   // tree only: optional [1]
    int has_sparse, int topk,
    OutT* __restrict__ out,                    // [T, Hq, 256]
    int T, int Hq, int n_splits
) {
    const int hq_tile = static_cast<int>(blockIdx.x); // 0..Hq*4-1
    const int hq      = hq_tile >> 2;                 // 0..Hq-1
    const int d_tile  = hq_tile & 3;                  // 0..3 (each owns 64 dims = 16 float4s!)
    const int t       = static_cast<int>(blockIdx.y);
    if (t >= T || hq >= Hq) {
        nemo_pdl_trigger();
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    nemo_pdl_wait();

    int active_splits = n_splits;
    if constexpr (IS_TREE) {
        int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T;
        if (T_eff > T) T_eff = T;
        if (T_eff > 32) T_eff = 32;
        if (t >= T_eff) {
            nemo_pdl_trigger();
            return;
        }
        const int valid_len   = __ldg(pos_ids) + __ldg(d_tree_depth + t) + 1;
        const int total_items = (has_sparse != 0 && valid_len > topk) ? topk : valid_len;
        active_splits = min(n_splits, max(1, (total_items + 15) / 16));
    } else if (pos_ids != nullptr) {
        const int causal_len  = __ldg(pos_ids + t) + 1;
        const int total_items = (has_sparse != 0 && causal_len > topk) ? topk : causal_len;
        active_splits = min(n_splits, max(1, (total_items + 15) / 16));
    }

    const size_t base = (static_cast<size_t>(t) * Hq + hq) * n_splits;

    __shared__ alignas(16) float  sh_a[256];      // 1,024 B (weight exp(m_s - m_max) or 0 if inactive)
    __shared__ alignas(16) float  sh_red[8];      //    32 B
    __shared__ alignas(16) float  sh_inv_l;       //     4 B
    __shared__ alignas(16) float4 sh_acc[16][16]; // 4,096 B (16 split-groups x 16 float4s = 64 dims!)

    const float ls = (tid < active_splits) ? part_l[base + tid] : 0.0f;
    const float ms = (tid < active_splits && ls > 0.0f) ? part_m[base + tid] : -1e30f;

    float wm = ms;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
    if (lane == 0) sh_red[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sh_red[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) sh_red[0] = m;
    }
    __syncthreads();
    const float m_max = sh_red[0];

    const bool is_act = (tid < active_splits) && (ls > 0.0f);
    const float a_val = is_act ? expf(ms - m_max) : 0.0f;
    sh_a[tid] = a_val;

    float wl = a_val * ls;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wl += __shfl_xor_sync(0xffffffffu, wl, o);
    if (lane == 0) sh_red[warp] = wl;
    __syncthreads();
    if (warp == 0) {
        float sl = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) sl += __shfl_xor_sync(0xffffffffu, sl, o);
        if (lane == 0) sh_inv_l = (sl > 0.0f) ? (1.0f / sl) : 0.0f;
    }
    __syncthreads();

    const int sg  = tid >> 4; // 0..15 split group
    const int dl  = tid & 15; // 0..15 float4 within d_tile (64 dims)
    const int d0  = d_tile * 64 + dl * 4;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = sg; s < active_splits; s += 16) {
        const float aw = sh_a[s];
        if (aw != 0.0f) {
            const float4 vo = *reinterpret_cast<const float4*>(part_o + (base + s) * 256 + d0);
            acc.x = fmaf(aw, vo.x, acc.x);
            acc.y = fmaf(aw, vo.y, acc.y);
            acc.z = fmaf(aw, vo.z, acc.z);
            acc.w = fmaf(aw, vo.w, acc.w);
        }
    }
    sh_acc[sg][dl] = acc;
    __syncthreads();

    // Fixed ascending sg=0..15 reduction by threads 0..15 -> 100% deterministic `diff_bits=0`!
    const int active_sg = (active_splits < 16) ? active_splits : 16;
    if (sg == 0) {
        float4 tot = sh_acc[0][dl];
        for (int g_i = 1; g_i < active_sg; ++g_i) {
            const float4 v = sh_acc[g_i][dl];
            tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
        }
        const float inv_l = sh_inv_l;
        wr_store4_f32(
            out + (static_cast<size_t>(t) * Hq + hq) * 256 + d0,
            tot.x * inv_l, tot.y * inv_l, tot.z * inv_l, tot.w * inv_l);
    }
    nemo_pdl_trigger();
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
    if (T <= 0) return;
    const int eff_splits = (T > 4 && n_splits > 64) ? 64 : n_splits;
    const NopeMqaDecodeScratch sc = nope_mqa_bind_decode_scratch(scratch, T, 16, 256, eff_splits);
    dim3 g_sp(eff_splits, T);
    nemo_launch_pdl(
        g_sp, dim3(512), 0, stream,
        nope_mqa_decode_split_kernel<USE_K8V8, QInT>,
        Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, eff_splits,
        sc.part_m, sc.part_l, sc.part_o, T, scale);
    if (eff_splits <= 256) {
        dim3 g_cb(16 * 4, T);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_adaptive_kernel<OutT, false>,
            sc.part_m, sc.part_l, sc.part_o,
            pos_ids, static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
            (sparse_idx != nullptr) ? 1 : 0, topk,
            out, T, 16, eff_splits);
    } else {
        dim3 g_cb(16, T);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_kernel<OutT>,
            sc.part_m, sc.part_l, sc.part_o, out, T, 16, eff_splits);
    }
}

template <typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode_k4v4(
    const QInT* Q,
    const uint8_t* K_pages_u4, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T, int Hq = 16, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    const int eff_splits = (T > 4 && n_splits > 64) ? 64 : n_splits;
    const NopeMqaDecodeScratch sc = nope_mqa_bind_decode_scratch(scratch, T, Hq, 256, eff_splits);
    dim3 g_sp(eff_splits, T);
    nemo_launch_pdl(
        g_sp, dim3(512), 0, stream,
        nope_mqa_decode_k4v4_split_kernel<QInT>,
        Q, K_pages_u4, V_pages_u4, K_scales, V_scales,
        page_table, pos_ids, sparse_idx, topk, eff_splits,
        sc.part_m, sc.part_l, sc.part_o, T, Hq, scale);
    if (eff_splits <= 256) {
        dim3 g_cb(Hq * 4, T);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_adaptive_kernel<OutT, false>,
            sc.part_m, sc.part_l, sc.part_o,
            pos_ids, static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
            (sparse_idx != nullptr) ? 1 : 0, topk,
            out, T, Hq, eff_splits);
    } else {
        dim3 g_cb(Hq, T);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_kernel<OutT>,
            sc.part_m, sc.part_l, sc.part_o, out, T, Hq, eff_splits);
    }
}

// 5e-2) Track A A3 + Track E E8-1: DEFECT-544 (`136 B/tok/L`, `-48.5%` Main KV VRAM)
//       - Mode 0 (`USE_CB=false`, `cb_k==nullptr`): Zero-Cal H128*D_128 + Lloyd-Max 2-bit (`32.1 KiB` SMEM)
//       - Mode 1 (`USE_CB=true`,  `cb_k!=nullptr`): NoPE (`N_ROT=0`) DKM1 2D-VQ K (8 KiB SMEM codebook, 0 RoPE trig)
//                                                   + H64*D_64 LM2 V with 4x FP16 quarter-scales (`40.1 KiB` SMEM)
//       Split-KV FlashDecode kernel (`BK = 16`, 2 B/lane coalesced K/V load, 0 WHT inside KV loop, PDL!).
//       Reuses `nope_mqa_decode_combine_adaptive_kernel` / `nope_mqa_decode_combine_kernel` unchanged!
template <typename QInT = __half, bool USE_CB = false>
__global__ __launch_bounds__(512)
void nope_mqa_decode_defect_split_kernel(
    const QInT* __restrict__ Q,             // [T, Hq, 256]
    const uint8_t* __restrict__ K_pages_u2, // [P, 512, 64]
    const uint8_t* __restrict__ V_pages_u2, // [P, 512, 64]
    const float* __restrict__ K_scales,     // [P, 512] (Mode 0: K half0/1 RMS; Mode 1: V qtr0/1 RMS)
    const float* __restrict__ V_scales,     // [P, 512] (Mode 0: V half0/1 RMS; Mode 1: V qtr2/3 RMS)
    const int32_t* __restrict__ page_table, // [max_pages]
    const int32_t* __restrict__ pos_ids,    // [T]
    const int32_t* __restrict__ sparse_idx, // optional [T, topk]
    int topk, int n_splits,
    float* __restrict__ part_m,             // [T, Hq, n_splits]
    float* __restrict__ part_l,             // [T, Hq, n_splits]
    float* __restrict__ part_o,             // [T, Hq, n_splits, 256]
    int T, int Hq, float scale,
    const __half2* __restrict__ cb_k        // optional [128, 16] __half2 (DKM1 Mode 1)
) {
    constexpr int D  = 256;
    constexpr int BK = 16;

    const int sp = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    if (t >= T || sp >= n_splits) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int hq   = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    constexpr int kSplitTile = 16;
    const int causal_len    = pos_ids[t] + 1;
    const bool use_sparse   = (sparse_idx != nullptr) && (causal_len > topk);
    const int total_items   = use_sparse ? topk : causal_len;
    const int active_splits = min(n_splits, max(1, (total_items + kSplitTile - 1) / kSplitTile));

    if (sp >= active_splits) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    nemo_pdl_wait();

    const int chunk = (total_items + active_splits - 1) / active_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);

    if (beg >= end) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    __shared__ __align__(16) __half2 sh_cb_k[USE_CB ? optc::kernels::qsa_defect::kCodebookElemsPerHkv : 1];
    if constexpr (USE_CB) {
        optc::kernels::qsa_defect::detail::load_cb_k_smem(sh_cb_k, cb_k, tid, 512);
    }

    float4 q_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    if (hq < Hq) {
        const QInT* qptr = Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
        float qf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = to_f32(qptr[i]) * scale;
        if constexpr (!USE_CB) {
            optc::kernels::qsa_defect::detail::apply_rademacher_8(qf, lane * 8);
            optc::kernels::qsa_defect::detail::wht128_half_warp_8(qf, lane);
        }
        q_lo = make_float4(qf[0], qf[1], qf[2], qf[3]);
        q_hi = make_float4(qf[4], qf[5], qf[6], qf[7]);
    }

    float4 o_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 o_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float   sh_K[BK][D];
    __shared__ float   sh_V[BK][D];
    __shared__ int32_t sh_valid[BK];

    const int32_t* srow = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;
    const bool is_hi    = (lane >= 16);
    const int  qtr_id   = lane >> 3; // 0..3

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

        const int k_j = hq;
        const int d0  = lane * 8;
        const int pos = sh_valid[k_j];
        if (pos >= 0) {
            const int page_id    = __ldg(page_table + (pos >> 9));
            const int slot       = pos & 511;
            const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
            const uint32_t kw32  = __ldg(reinterpret_cast<const uint32_t*>(K_pages_u2 + tok_idx * 64) + (lane >> 1));
            const uint32_t vw32  = __ldg(reinterpret_cast<const uint32_t*>(V_pages_u2 + tok_idx * 64) + (lane >> 1));
            const uint32_t kw    = (lane & 1) ? (kw32 >> 16) : (kw32 & 0xFFFFu);
            const uint32_t vw    = (lane & 1) ? (vw32 >> 16) : (vw32 & 0xFFFFu);
            float kf[8], vf[8];
            if constexpr (!USE_CB) {
                const uint32_t ks_u32 = __ldg(reinterpret_cast<const uint32_t*>(K_scales + tok_idx));
                const uint32_t vs_u32 = __ldg(reinterpret_cast<const uint32_t*>(V_scales + tok_idx));
                const float2 ksc2 = __half22float2(*reinterpret_cast<const __half2*>(&ks_u32));
                const float2 vsc2 = __half22float2(*reinterpret_cast<const __half2*>(&vs_u32));
                const float ksc = is_hi ? ksc2.y : ksc2.x;
                const float vsc = is_hi ? vsc2.y : vsc2.x;
                optc::kernels::qsa_defect::detail::unpack8_lm2(kw, ksc, kf);
                optc::kernels::qsa_defect::detail::unpack8_lm2(vw, vsc, vf);
            } else {
                const int cb_base = lane * 64;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float2 cv = __half22float2(sh_cb_k[cb_base + s * 16 + ((kw >> (4 * s)) & 0xFu)]);
                    kf[2 * s + 0] = cv.x;
                    kf[2 * s + 1] = cv.y;
                }
                const uint32_t vs_u32 = __ldg(reinterpret_cast<const uint32_t*>(
                    ((qtr_id >= 2) ? V_scales : K_scales) + tok_idx));
                const float2 vsc2 = __half22float2(*reinterpret_cast<const __half2*>(&vs_u32));
                const float vsc   = (qtr_id & 1) ? vsc2.y : vsc2.x;
                optc::kernels::qsa_defect::detail::unpack8_lm2(vw, vsc, vf);
            }
            *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(kf[0], kf[1], kf[2], kf[3]);
            *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(kf[4], kf[5], kf[6], kf[7]);
            *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(vf[0], vf[1], vf[2], vf[3]);
            *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(vf[4], vf[5], vf[6], vf[7]);
        }
        __syncthreads();

        if (hq < Hq) {
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (j >= n_cur || sh_valid[j] < 0) continue;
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
        }
        if (base + BK < end) __syncthreads();
    }

    if (hq < Hq) {
        float of[8] = {o_lo.x, o_lo.y, o_lo.z, o_lo.w, o_hi.x, o_hi.y, o_hi.z, o_hi.w};
        if constexpr (!USE_CB) {
            optc::kernels::qsa_defect::detail::wht128_half_warp_8(of, lane);
        } else {
            optc::kernels::qsa_defect::detail::wht64_qtr_warp_8(of, lane);
        }
        optc::kernels::qsa_defect::detail::apply_rademacher_8(of, lane * 8);
        const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
        if (lane == 0) { part_m[sp_idx] = m_i; part_l[sp_idx] = l_i; }
        float* op = part_o + sp_idx * D + lane * 8;
        *reinterpret_cast<float4*>(op + 0) = make_float4(of[0], of[1], of[2], of[3]);
        *reinterpret_cast<float4*>(op + 4) = make_float4(of[4], of[5], of[6], of[7]);
    }
    nemo_pdl_trigger();
}

template <typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode_defect(
    const QInT* Q,
    const uint8_t* K_pages_u2, const uint8_t* V_pages_u2,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T, int Hq = 16, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr,
    const __half2* cb_k = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hq > 16) return;
    int eff_splits = (T > 4 && n_splits > 64) ? 64 : n_splits;
    if (eff_splits > 256) eff_splits = 256;
    const NopeMqaDecodeScratch sc = nope_mqa_bind_decode_scratch(scratch, T, Hq, 256, eff_splits);
    dim3 g_sp(eff_splits, T);
    if (cb_k != nullptr) {
        nemo_launch_pdl(
            g_sp, dim3(512), 0, stream,
            nope_mqa_decode_defect_split_kernel<QInT, true>,
            Q, K_pages_u2, V_pages_u2, K_scales, V_scales,
            page_table, pos_ids, sparse_idx, topk, eff_splits,
            sc.part_m, sc.part_l, sc.part_o, T, Hq, scale, cb_k);
    } else {
        nemo_launch_pdl(
            g_sp, dim3(512), 0, stream,
            nope_mqa_decode_defect_split_kernel<QInT, false>,
            Q, K_pages_u2, V_pages_u2, K_scales, V_scales,
            page_table, pos_ids, sparse_idx, topk, eff_splits,
            sc.part_m, sc.part_l, sc.part_o, T, Hq, scale, static_cast<const __half2*>(nullptr));
    }
    if (eff_splits <= 256) {
        dim3 g_cb(Hq * 4, T);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_adaptive_kernel<OutT, false>,
            sc.part_m, sc.part_l, sc.part_o,
            pos_ids, static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
            (sparse_idx != nullptr) ? 1 : 0, topk,
            out, T, Hq, eff_splits);
    } else {
        dim3 g_cb(Hq, T);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_kernel<OutT>,
            sc.part_m, sc.part_l, sc.part_o, out, T, Hq, eff_splits);
    }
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

// 5h) Track A A3 + Track E E8-1: DEFECT-544 Paged KV Scatter + Blackwell Tensor-Core Prefill
//     - Mode 0 (`USE_CB=false`, `cb_k==nullptr`): Zero-Cal H128*D_128 + LM2 (`28.2 KiB` prefill SMEM)
//     - Mode 1 (`USE_CB=true`,  `cb_k!=nullptr`): NoPE (`N_ROT=0`) DKM1 2D-VQ K + H64*D_64 LM2 V (`36.2 KiB` prefill SMEM)
template <typename InT, bool USE_CB = false>
__global__ __launch_bounds__(32, 8)
void nope_mqa_kv_scatter_defect_kernel(
    const InT* __restrict__ K_in,          // [T, 256]
    const InT* __restrict__ V_in,          // [T, 256]
    uint8_t* __restrict__ K_pages_u2,      // [num_pages, 512, 64]
    uint8_t* __restrict__ V_pages_u2,      // [num_pages, 512, 64]
    float* __restrict__ K_scales,          // [num_pages, 512] (Mode 0: K half0/1; Mode 1: V qtr0/1)
    float* __restrict__ V_scales,          // [num_pages, 512] (Mode 0: V half0/1; Mode 1: V qtr2/3)
    const int32_t* __restrict__ page_table,// [max_pages]
    const int32_t* __restrict__ pos_ids,   // [T]
    int T,
    const __half2* __restrict__ cb_k       // optional [128, 16] __half2 (DKM1 Mode 1)
) {
    const int t    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 (8 dims/lane)
    if (t >= T) return;

    const int pos        = pos_ids[t];
    const int page_id    = page_table[pos >> 9];
    const int slot       = pos & 511;
    const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
    const int d0         = lane * 8;
    const size_t src_off = static_cast<size_t>(t) * 256 + d0;

    float kf[8], vf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        kf[i] = to_f32(K_in[src_off + i]);
        vf[i] = to_f32(V_in[src_off + i]);
    }

    if constexpr (!USE_CB) {
        optc::kernels::qsa_defect::detail::apply_rademacher_8(kf, d0);
        optc::kernels::qsa_defect::detail::apply_rademacher_8(vf, d0);
        optc::kernels::qsa_defect::detail::wht128_half_warp_8(kf, lane);
        optc::kernels::qsa_defect::detail::wht128_half_warp_8(vf, lane);

        const float k_sc_f = optc::kernels::qsa_defect::detail::compute_rms_half128(kf);
        const float v_sc_f = optc::kernels::qsa_defect::detail::compute_rms_half128(vf);
        const float k_sc_h = __half2float(__float2half_rn(k_sc_f));
        const float v_sc_h = __half2float(__float2half_rn(v_sc_f));

        const uint16_t k_u16 = optc::kernels::qsa_defect::detail::pack8_lm2(kf, 1.0f / fmaxf(k_sc_h, 1e-7f));
        const uint16_t v_u16 = optc::kernels::qsa_defect::detail::pack8_lm2(vf, 1.0f / fmaxf(v_sc_h, 1e-7f));

        optc::kernels::qsa_defect::detail::store_warp_u16_as_u32x16(
            reinterpret_cast<uint32_t*>(K_pages_u2 + tok_idx * 64), k_u16, lane);
        optc::kernels::qsa_defect::detail::store_warp_u16_as_u32x16(
            reinterpret_cast<uint32_t*>(V_pages_u2 + tok_idx * 64), v_u16, lane);

        const float k_sc_hi = __shfl_sync(0xffffffffu, k_sc_f, 16);
        const float v_sc_hi = __shfl_sync(0xffffffffu, v_sc_f, 16);
        if (lane == 0) {
            reinterpret_cast<uint32_t*>(K_scales)[tok_idx] =
                optc::kernels::qsa_defect::detail::pack_f2_half2_u32(k_sc_f, k_sc_hi);
            reinterpret_cast<uint32_t*>(V_scales)[tok_idx] =
                optc::kernels::qsa_defect::detail::pack_f2_half2_u32(v_sc_f, v_sc_hi);
        }
    } else {
        // Mode 1: Calibrated NoPE (N_ROT=0) DKM1 2D-VQ K + H64*D_64 LM2 V with 4x FP16 quarter-scales
        float px[4], py[4];
        optc::kernels::qsa_defect::detail::gather_4pairs_from_vec8_d256<0>(kf, lane, px, py);
        const uint16_t k_u16 = optc::kernels::qsa_defect::detail::encode_4pairs_vq16(px, py, cb_k, lane);
        optc::kernels::qsa_defect::detail::store_warp_u16_as_u32x16(
            reinterpret_cast<uint32_t*>(K_pages_u2 + tok_idx * 64), k_u16, lane);

        optc::kernels::qsa_defect::detail::apply_rademacher_8(vf, d0);
        optc::kernels::qsa_defect::detail::wht64_qtr_warp_8(vf, lane);
        const float v_sc_f = optc::kernels::qsa_defect::detail::compute_rms_qtr64(vf);
        const float v_sc_h = __half2float(__float2half_rn(v_sc_f));
        const uint16_t v_u16 = optc::kernels::qsa_defect::detail::pack8_lm2(vf, 1.0f / fmaxf(v_sc_h, 1e-7f));
        optc::kernels::qsa_defect::detail::store_warp_u16_as_u32x16(
            reinterpret_cast<uint32_t*>(V_pages_u2 + tok_idx * 64), v_u16, lane);

        const float vs0 = __shfl_sync(0xffffffffu, v_sc_f, 0);
        const float vs1 = __shfl_sync(0xffffffffu, v_sc_f, 8);
        const float vs2 = __shfl_sync(0xffffffffu, v_sc_f, 16);
        const float vs3 = __shfl_sync(0xffffffffu, v_sc_f, 24);
        if (lane == 0) {
            reinterpret_cast<uint32_t*>(K_scales)[tok_idx] =
                optc::kernels::qsa_defect::detail::pack_f2_half2_u32(vs0, vs1);
            reinterpret_cast<uint32_t*>(V_scales)[tok_idx] =
                optc::kernels::qsa_defect::detail::pack_f2_half2_u32(vs2, vs3);
        }
    }
}

template <typename InT = __half>
inline void nope_mqa_kv_scatter_defect(
    const InT* K_in, const InT* V_in,
    uint8_t* K_pages_u2, uint8_t* V_pages_u2,
    float* K_scales, float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    int T, cudaStream_t stream = nullptr,
    const __half2* cb_k = nullptr
) {
    if (T <= 0) return;
    if (cb_k != nullptr) {
        nope_mqa_kv_scatter_defect_kernel<InT, true><<<T, 32, 0, stream>>>(
            K_in, V_in, K_pages_u2, V_pages_u2, K_scales, V_scales, page_table, pos_ids, T, cb_k);
    } else {
        nope_mqa_kv_scatter_defect_kernel<InT, false><<<T, 32, 0, stream>>>(
            K_in, V_in, K_pages_u2, V_pages_u2, K_scales, V_scales, page_table, pos_ids, T, nullptr);
    }
}

template <typename QInT, typename OutT, bool USE_CB = false>
__global__ __launch_bounds__(128)
void nope_mqa_prefill_defect_tc_kernel(
    const QInT* __restrict__ Q,             // [T, Hq, 256]
    const uint8_t* __restrict__ K_pages_u2, // [P, 512, 64]
    const uint8_t* __restrict__ V_pages_u2, // [P, 512, 64]
    const float* __restrict__ K_scales,     // [P, 512] (Mode 0: K half0/1; Mode 1: V qtr0/1)
    const float* __restrict__ V_scales,     // [P, 512] (Mode 0: V half0/1; Mode 1: V qtr2/3)
    const int32_t* __restrict__ page_table, // [max_pages]
    const int32_t* __restrict__ pos_ids,    // [T]
    const int32_t* __restrict__ sparse_idx, // optional [T, topk]
    int topk,
    OutT* __restrict__ out,                 // [T, Hq, 256]
    int T, int Hq, float scale,
    const __half2* __restrict__ cb_k        // optional [128, 16] __half2 (DKM1 Mode 1)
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

    __shared__ __align__(16) __half2 sh_cb_k[USE_CB ? optc::kernels::qsa_defect::kCodebookElemsPerHkv : 1]; // 8,192 B (Mode 1)
    __shared__ __align__(16) __half sh_Q[HQ_MAX][D_PAD]; //  8,448 B
    __shared__ __align__(16) union {
        struct {
            __half K[BK][D_PAD];                         //  8,448 B
            __half V[BK][D_PAD];                         //  8,448 B
        } kv;
        float O_rot[HQ_MAX][D];                          // 16,384 B (aliases K+V at epilogue!)
    } sh_u;
    __shared__ float   sh_S[2][HQ_MAX][BK];              //  2,048 B
    __shared__ __half  sh_P[HQ_MAX][BK];                 //    512 B
    __shared__ float   sh_m[HQ_MAX];                     //     64 B
    __shared__ float   sh_l[HQ_MAX];                     //     64 B
    __shared__ float   sh_alpha[HQ_MAX];                 //     64 B
    __shared__ int32_t sh_valid[BK];                     //     64 B (Mode 0: ~28.2 KB; Mode 1: ~36.4 KB <= 48 KB!)

    if constexpr (USE_CB) {
        optc::kernels::qsa_defect::detail::load_cb_k_smem(sh_cb_k, cb_k, tid, 128);
    }

    // Load Q[0..Hq-1] ONCE (Mode 0: rotate into H128*D_128 space; Mode 1 DKM1: raw NoPE Q * scale!)
    const QInT* q_tok = Q + static_cast<size_t>(t) * Hq * D;
    const int d0_lane = lane * 8;
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = warp * 4 + ri;
        if (r < Hq) {
            float qf[8];
            const QInT* qp = q_tok + static_cast<size_t>(r) * D + d0_lane;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qf[i] = to_f32(qp[i]) * scale;
            if constexpr (!USE_CB) {
                optc::kernels::qsa_defect::detail::apply_rademacher_8(qf, d0_lane);
                optc::kernels::qsa_defect::detail::wht128_half_warp_8(qf, lane);
            }
            uint4 q_u4;
            auto* h2 = reinterpret_cast<__half2*>(&q_u4);
            h2[0] = __floats2half2_rn(qf[0], qf[1]);
            h2[1] = __floats2half2_rn(qf[2], qf[3]);
            h2[2] = __floats2half2_rn(qf[4], qf[5]);
            h2[3] = __floats2half2_rn(qf[6], qf[7]);
            *reinterpret_cast<uint4*>(&sh_Q[r][d0_lane]) = q_u4;
        } else {
            *reinterpret_cast<uint4*>(&sh_Q[r][d0_lane]) = make_uint4(0u, 0u, 0u, 0u);
        }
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

    auto unpack8_lm2_to_u4 = [](uint32_t u16, float sc) -> uint4 {
        float f[8];
        optc::kernels::qsa_defect::detail::unpack8_lm2(u16, sc, f);
        uint4 out_u4;
        auto* h2 = reinterpret_cast<__half2*>(&out_u4);
        h2[0] = __floats2half2_rn(f[0], f[1]);
        h2[1] = __floats2half2_rn(f[2], f[3]);
        h2[2] = __floats2half2_rn(f[4], f[5]);
        h2[3] = __floats2half2_rn(f[6], f[7]);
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

        // Cooperatively load BK=16 DEFECT tokens: 512 u16 chunks / 128 threads = 4 iterations/thread!
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx8  = tid + p * 128; // 0..511
            const int j     = idx8 >> 5;     // 0..15
            const int w_idx = idx8 & 31;     // 0..31 (2 bytes = 8 dims!)
            const int d0    = w_idx << 3;    // 0, 8, ..., 248
            const int pos   = sh_valid[j];
            if (pos >= 0) {
                const int page_id    = __ldg(page_table + (pos >> 9));
                const int slot       = pos & 511;
                const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
                const uint32_t kw32  = __ldg(reinterpret_cast<const uint32_t*>(K_pages_u2 + tok_idx * 64) + (w_idx >> 1));
                const uint32_t vw32  = __ldg(reinterpret_cast<const uint32_t*>(V_pages_u2 + tok_idx * 64) + (w_idx >> 1));
                const uint32_t kw    = (w_idx & 1) ? (kw32 >> 16) : (kw32 & 0xFFFFu);
                const uint32_t vw    = (w_idx & 1) ? (vw32 >> 16) : (vw32 & 0xFFFFu);
                if constexpr (!USE_CB) {
                    const uint32_t ks_u32 = __ldg(reinterpret_cast<const uint32_t*>(K_scales + tok_idx));
                    const uint32_t vs_u32 = __ldg(reinterpret_cast<const uint32_t*>(V_scales + tok_idx));
                    const float2 ksc2     = __half22float2(*reinterpret_cast<const __half2*>(&ks_u32));
                    const float2 vsc2     = __half22float2(*reinterpret_cast<const __half2*>(&vs_u32));
                    const float ksc       = (w_idx >= 16) ? ksc2.y : ksc2.x;
                    const float vsc       = (w_idx >= 16) ? vsc2.y : vsc2.x;
                    *reinterpret_cast<uint4*>(&sh_u.kv.K[j][d0]) = unpack8_lm2_to_u4(kw, ksc);
                    *reinterpret_cast<uint4*>(&sh_u.kv.V[j][d0]) = unpack8_lm2_to_u4(vw, vsc);
                } else {
                    const int cb_base = w_idx * 64;
                    uint4 k_u4;
                    auto* kh2 = reinterpret_cast<__half2*>(&k_u4);
                    kh2[0] = sh_cb_k[cb_base +  0 + ((kw >>  0) & 0xFu)];
                    kh2[1] = sh_cb_k[cb_base + 16 + ((kw >>  4) & 0xFu)];
                    kh2[2] = sh_cb_k[cb_base + 32 + ((kw >>  8) & 0xFu)];
                    kh2[3] = sh_cb_k[cb_base + 48 + ((kw >> 12) & 0xFu)];
                    *reinterpret_cast<uint4*>(&sh_u.kv.K[j][d0]) = k_u4;

                    const int qtr_id      = w_idx >> 3; // 0..3
                    const uint32_t vs_u32 = __ldg(reinterpret_cast<const uint32_t*>(
                        ((qtr_id >= 2) ? V_scales : K_scales) + tok_idx));
                    const float2 vsc2     = __half22float2(*reinterpret_cast<const __half2*>(&vs_u32));
                    const float vsc       = (qtr_id & 1) ? vsc2.y : vsc2.x;
                    *reinterpret_cast<uint4*>(&sh_u.kv.V[j][d0]) = unpack8_lm2_to_u4(vw, vsc);
                }
            } else {
                *reinterpret_cast<uint4*>(&sh_u.kv.K[j][d0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_u.kv.V[j][d0]) = make_uint4(0u, 0u, 0u, 0u);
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
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_u.kv.K[n_off + g][kc + tr * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_u.kv.K[n_off + g][kc + 8 + tr * 2]);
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
            const uint32_t vb0 = pack_half2_u32(sh_u.kv.V[tr * 2][d_col], sh_u.kv.V[tr * 2 + 1][d_col]);
            const uint32_t vb1 = pack_half2_u32(sh_u.kv.V[8 + tr * 2][d_col], sh_u.kv.V[8 + tr * 2 + 1][d_col]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));
        }
        __syncthreads();
    }

    // 4) Normalize into FP32 sh_u.O_rot, then inverse (H128*D_128 for Mode 0 / H64*D_64 for Mode 1) -> OutT[t, Hq, 256]
    const float inv_l0 = (sh_l[g] > 0.0f)     ? (1.0f / sh_l[g])     : 0.0f;
    const float inv_l1 = (sh_l[g + 8] > 0.0f) ? (1.0f / sh_l[g + 8]) : 0.0f;
    const int w_d0 = warp * 64;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = w_d0 + nt * 8 + tr * 2;
        sh_u.O_rot[g][c0 + 0]     = o[nt][0] * inv_l0;
        sh_u.O_rot[g][c0 + 1]     = o[nt][1] * inv_l0;
        sh_u.O_rot[g + 8][c0 + 0] = o[nt][2] * inv_l1;
        sh_u.O_rot[g + 8][c0 + 1] = o[nt][3] * inv_l1;
    }
    __syncthreads();

    OutT* o_tok = out + static_cast<size_t>(t) * Hq * D;
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = warp * 4 + ri;
        if (r < Hq) {
            const float4 v0 = *reinterpret_cast<const float4*>(&sh_u.O_rot[r][d0_lane + 0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sh_u.O_rot[r][d0_lane + 4]);
            float of[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            if constexpr (!USE_CB) {
                optc::kernels::qsa_defect::detail::wht128_half_warp_8(of, lane);
            } else {
                optc::kernels::qsa_defect::detail::wht64_qtr_warp_8(of, lane);
            }
            optc::kernels::qsa_defect::detail::apply_rademacher_8(of, d0_lane);
            OutT* dst = o_tok + static_cast<size_t>(r) * D + d0_lane;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = from_f32<OutT>(of[i]);
        }
    }
}

template <typename QInT = __half, typename OutT = __half>
inline void nope_mqa_prefill_defect(
    const QInT* Q,
    const uint8_t* K_pages_u2, const uint8_t* V_pages_u2,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table, const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk,
    OutT* out,
    int T,
    int Hq = 16,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr,
    const __half2* cb_k = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hq > 16) return;
    if (cb_k != nullptr) {
        nope_mqa_prefill_defect_tc_kernel<QInT, OutT, true><<<T, 128, 0, stream>>>(
            Q, K_pages_u2, V_pages_u2, K_scales, V_scales,
            page_table, pos_ids, sparse_idx, topk, out, T, Hq, scale, cb_k);
    } else {
        nope_mqa_prefill_defect_tc_kernel<QInT, OutT, false><<<T, 128, 0, stream>>>(
            Q, K_pages_u2, V_pages_u2, K_scales, V_scales,
            page_table, pos_ids, sparse_idx, topk, out, T, Hq, scale, nullptr);
    }
}

// ============================================================================
// 6. Wave N4 — Tree-DFlash2 Phase 1 Target-Side Ops (`32x GDP + 8x NoPE MQA/DSA`)
//    Consumes the exact `DFlash2TreePlanDevice` layout from `kernels/dflash2_drafter.cuh`:
//      `size`, `num_forks`, `token_ids[32]`, `parent_idx[32]`, `depth[32]`,
//      `abs_pos[32]`, `kv_slot[32]`, `ancestor_mask[32]`, `conv_tap[32][3]`,
//      `child_offsets[33]`, `children[32]`, `dfs_order[32]`, `dfs_load_slot[32]`,
//      `dfs_save_slot[32]`.
//
//    Deliverables:
//      6a) `gdp_causal_conv1d_silu_tree`              (read-only `conv_live`, 0-ULP `conv_tap[t][0..2]`)
//      6b) `gdp_decode_fused_tree`                    (read-only `S_live`, shared L2-hot DFS fork-stack,
//                                                      96-CTA `Dv`-split cluster / non-cluster, commit cache)
//      6c) `gdp_commit_tree_path_all_layers`          (single-launch `dim3(4, H, 32)` fused `S_live` + `conv_live`)
//      6d) `dsa_indexer_score_fp8_tree`               (FP8 TC scorer with `ancestor_mask` `-INF` gating)
//      6e) `dsa_topk_select_tree`                     (multi-CTA radix Top-K + tree-aware short-ctx bypass)
//      6f) `nope_mqa_decode_tree` & `_k4v4_tree`      (FP16 / K8V8 / K4V4 dense + sparse tree decode)
//      6g) `nope_mqa_compact_tree_kv_all_layers`      (single-launch ascending in-place KV + DSA compaction)
//      6h) `nemochonk_tree_verify_commit`             (1-CTA tree epilogue: `win_path`, `emit_tokens`, `*d_pos`)
//
//    Invariants: `static __global__`, 0B register spills/stack/lmem, <= 48 KB static SMEM,
//                0 `[R+UR]` SASS traps, 100% CUDA-Graph safe (`10x diff_bits == 0`).
// ============================================================================

static constexpr int kTreeDFlashMaxNodes = 32;

inline int gdp_tree_max_forks(int B_max) noexcept {
    return (B_max > 1) ? ((B_max - 1) / 2) : 0;
}

inline size_t gdp_tree_fork_stack_bytes(int B_max, int H = 24, int Dv = 64, int Dk = 128) noexcept {
    const int f_max = gdp_tree_max_forks(B_max);
    if (f_max <= 0) return 256;
    const size_t bytes = static_cast<size_t>(f_max) * H * Dv * Dk * sizeof(float);
    return (bytes + 255) & ~size_t(255);
}

// Per-run multi-layer GDP commit cache populated during `gdp_causal_conv1d_silu_tree` & `gdp_decode_fused_tree`,
// consumed once by `gdp_commit_tree_path_all_layers` to commit `S_live` & `conv_live` across all 32 GDP layers!
//   - `CommitKvT = float`  (default): 0-ULP bit-exact FP32 `S_live` commit (~43.7 MiB @ 32L, B=16 -> -385 MiB vs linear!)
//   - `CommitKvT = __half` (compact): <1e-4 FP16-cached commit (~30.2 MiB @ 32L, B=16 -> -398 MiB vs linear!)
template <typename CommitKvT = float, typename StateT = __nv_bfloat16>
struct GdpTreeCommitCache {
    CommitKvT* k_norm_all     = nullptr; // [n_layers, T_cap, H, 3, 128]
    CommitKvT* v_tilde_all    = nullptr; // [n_layers, T_cap, H, 3, 64]
    float*     beta_decay_all = nullptr; // [n_layers, T_cap, H, 4] ({beta0, beta1, beta2, decay})
    StateT*    conv_in_all    = nullptr; // [n_layers, T_cap, d_tot]
    size_t     k_layer_stride    = 0;
    size_t     v_layer_stride    = 0;
    size_t     bd_layer_stride   = 0;
    size_t     conv_layer_stride = 0;
    int        n_layers = 0;
    int        T_cap    = 0;
    int        H        = 24;
    int        d_tot    = 16896;

    CommitKvT* k_layer(int g) const noexcept {
        return (k_norm_all != nullptr) ? (k_norm_all + static_cast<size_t>(g) * k_layer_stride) : nullptr;
    }
    CommitKvT* v_layer(int g) const noexcept {
        return (v_tilde_all != nullptr) ? (v_tilde_all + static_cast<size_t>(g) * v_layer_stride) : nullptr;
    }
    float* bd_layer(int g) const noexcept {
        return (beta_decay_all != nullptr) ? (beta_decay_all + static_cast<size_t>(g) * bd_layer_stride) : nullptr;
    }
    StateT* conv_layer(int g) const noexcept {
        return (conv_in_all != nullptr) ? (conv_in_all + static_cast<size_t>(g) * conv_layer_stride) : nullptr;
    }
};

template <typename CommitKvT = float, typename StateT = __nv_bfloat16>
inline size_t gdp_tree_commit_cache_bytes(
    int n_layers, int T_cap, int H = 24, int d_tot = 16896, int P_hh = 3, int Dk = 128, int Dv = 64
) noexcept {
    auto align256 = [](size_t n) -> size_t { return (n + 255) & ~size_t(255); };
    const size_t k_bytes  = align256(static_cast<size_t>(n_layers) * T_cap * H * P_hh * Dk * sizeof(CommitKvT));
    const size_t v_bytes  = align256(static_cast<size_t>(n_layers) * T_cap * H * P_hh * Dv * sizeof(CommitKvT));
    const size_t bd_bytes = align256(static_cast<size_t>(n_layers) * T_cap * H * 4 * sizeof(float));
    const size_t c_bytes  = align256(static_cast<size_t>(n_layers) * T_cap * d_tot * sizeof(StateT));
    return k_bytes + v_bytes + bd_bytes + c_bytes;
}

template <typename CommitKvT = float, typename StateT = __nv_bfloat16>
inline GdpTreeCommitCache<CommitKvT, StateT> gdp_tree_bind_commit_cache(
    void* ptr, int n_layers, int T_cap, int H = 24, int d_tot = 16896, int P_hh = 3, int Dk = 128, int Dv = 64
) noexcept {
    auto align256 = [](size_t n) -> size_t { return (n + 255) & ~size_t(255); };
    uint8_t* cur = reinterpret_cast<uint8_t*>(ptr);
    GdpTreeCommitCache<CommitKvT, StateT> cc{};
    cc.n_layers          = n_layers;
    cc.T_cap             = T_cap;
    cc.H                 = H;
    cc.d_tot             = d_tot;
    cc.k_layer_stride    = static_cast<size_t>(T_cap) * H * P_hh * Dk;
    cc.v_layer_stride    = static_cast<size_t>(T_cap) * H * P_hh * Dv;
    cc.bd_layer_stride   = static_cast<size_t>(T_cap) * H * 4;
    cc.conv_layer_stride = static_cast<size_t>(T_cap) * d_tot;

    const size_t k_bytes  = align256(static_cast<size_t>(n_layers) * cc.k_layer_stride * sizeof(CommitKvT));
    const size_t v_bytes  = align256(static_cast<size_t>(n_layers) * cc.v_layer_stride * sizeof(CommitKvT));
    const size_t bd_bytes = align256(static_cast<size_t>(n_layers) * cc.bd_layer_stride * sizeof(float));

    cc.k_norm_all     = reinterpret_cast<CommitKvT*>(cur); cur += k_bytes;
    cc.v_tilde_all    = reinterpret_cast<CommitKvT*>(cur); cur += v_bytes;
    cc.beta_decay_all = reinterpret_cast<float*>(cur);     cur += bd_bytes;
    cc.conv_in_all    = reinterpret_cast<StateT*>(cur);
    return cc;
}

template <typename FieldT, typename PlanT>
inline const FieldT* tree_plan_field_ptr(const PlanT* d_plan, size_t byte_off) noexcept {
    return (d_plan != nullptr)
        ? reinterpret_cast<const FieldT*>(reinterpret_cast<const uint8_t*>(d_plan) + byte_off)
        : nullptr;
}

// Device helper: returns true iff physical KV / DSA slot `s` is visible to tree node with `anc_mask` & prefix `P`.
__device__ __forceinline__ bool dsa_tree_slot_visible(int s, int P, uint32_t anc_mask) {
    if (s < P) return true;
    const int j = s - P;
    return (j < 32) && (((anc_mask >> j) & 1u) != 0u);
}

// Device helper: returns bit index j in [0..31] of the k-th (0-indexed) set bit in `mask`, or -1 if absent.
__device__ __forceinline__ int nth_set_bit_u32(uint32_t mask, int k) {
    while (mask != 0u) {
        const int j = __ffs(mask) - 1;
        if (k == 0) return j;
        --k;
        mask &= (mask - 1u);
    }
    return -1;
}

// ----------------------------------------------------------------------------
// 6a) Read-Only Tree Causal Conv1d (K_conv = 4) + SiLU
//     - 100% Read-Only on `conv_state_in` (`[3, d_tot]`).
//     - Single-pass topological execution with branchless `sh_u[3 + tap][tid]` ring (`0` branches in tap reads!)
//       and 4x-unrolled memory-level-parallel loads (`4` global reads in flight per iteration!).
//     - 128 threads/CTA (`132` CTAs on RTX 5090 = 78% SM occupancy!) & `4.9 KB` (`MAX_T=16`) / `9.0 KB` (`32`) SMEM!
//     - Stores raw channel inputs quantized to `StateT` into `conv_in_cache[t, c]` so every tree node's conv
//       output matches sequential `T=1` `gdp_causal_conv1d_silu` to 0 ULP!
// ----------------------------------------------------------------------------
template <typename InT, typename ConvWT, typename StateT, typename OutT, int MAX_T = 16>
static __global__ __launch_bounds__(128, 4)
void gdp_causal_conv1d_silu_tree_k4_kernel(
    const InT* __restrict__ q_raw,             // [T_cap, d_q] (or packed [T_cap, d_tot] if k_raw == nullptr)
    const InT* __restrict__ k_raw,             // [T_cap, d_k] or nullptr
    const InT* __restrict__ v_raw,             // [T_cap, d_v] or nullptr
    const ConvWT* __restrict__ conv_w,         // [d_tot, 4]
    const float* __restrict__ conv_bias,       // optional [d_tot] FP32
    const StateT* __restrict__ conv_state_in,  // [3, d_tot] READ-ONLY (nullptr -> zeros)
    StateT* __restrict__ conv_in_cache,        // optional [T_cap, d_tot] raw inputs for post-verify commit
    const int32_t* __restrict__ d_conv_tap,    // [32, 3] flattened (`t*3 + 0/1/2`)
    const int32_t* __restrict__ d_tree_size,   // optional [1] device tree size (nullptr -> T_cap)
    OutT* __restrict__ q_out,                  // [T_cap, d_q] (or packed [T_cap, d_tot] if k_out == nullptr)
    OutT* __restrict__ k_out,                  // [T_cap, d_k] or nullptr
    OutT* __restrict__ v_out,                  // [T_cap, d_v] or nullptr
    int T_cap, int d_q, int d_k, int d_v
) {
    static_assert(MAX_T == 16 || MAX_T == 32, "MAX_T must be 16 or 32");
    const int d_tot = d_q + d_k + d_v;
    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    const int c     = static_cast<int>(blockIdx.x) * 128 + tid;

    // Slots 0, 1, 2 hold committed conv_state_in[0, 1, 2] (-3, -2, -1); slots 3..3+MAX_T-1 hold tree nodes 0..MAX_T-1!
    // Accessing `sh_u[tap + 3][tid]` is 100% branchless (0 ifs!) for both committed (<0) and tree (>=0) taps!
    __shared__ alignas(16) StateT sh_u[MAX_T + 3][128]; // 4,864 B (MAX_T=16, bf16) / 8,960 B (MAX_T=32)

    nemo_pdl_wait();

    if (c >= d_tot) {
        nemo_pdl_trigger();
        return;
    }

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > MAX_T) T_eff = MAX_T;
    if (T_eff <= 0) {
        nemo_pdl_trigger();
        return;
    }

    const float w0 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 0));
    const float w1 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 1));
    const float w2 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 2));
    const float w3 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 3));
    const float b  = (conv_bias != nullptr) ? __ldg(conv_bias + c) : 0.0f;

    if (conv_state_in != nullptr) {
        sh_u[0][tid] = __ldg(conv_state_in + static_cast<size_t>(0) * d_tot + c);
        sh_u[1][tid] = __ldg(conv_state_in + static_cast<size_t>(1) * d_tot + c);
        sh_u[2][tid] = __ldg(conv_state_in + static_cast<size_t>(2) * d_tot + c);
    } else {
        const StateT z = from_f32<StateT>(0.0f);
        sh_u[0][tid] = z;
        sh_u[1][tid] = z;
        sh_u[2][tid] = z;
    }

    const InT* in_base  = q_raw;
    int in_stride       = d_tot;
    int in_col          = c;
    if (k_raw != nullptr) {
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
    int out_col    = c;
    if (k_out != nullptr) {
        if (c < d_q) {
            out_base = q_out; out_stride = d_q; out_col = c;
        } else if (c < d_q + d_k) {
            out_base = k_out; out_stride = d_k; out_col = c - d_q;
        } else {
            out_base = v_out; out_stride = d_v; out_col = c - d_q - d_k;
        }
    }

    // ZERO __syncthreads()! Every thread accesses ONLY its own column `tid` of `sh_u`, and `d_conv_tap` hits L1/ULDG!
    // 4-way unrolled batches for 4x memory-level parallelism on `in_base` loads!
    int t = 0;
    for (; t + 4 <= T_eff; t += 4) {
        const float u0 = to_f32(__ldg(in_base + static_cast<size_t>(t + 0) * in_stride + in_col));
        const float u1 = to_f32(__ldg(in_base + static_cast<size_t>(t + 1) * in_stride + in_col));
        const float u2 = to_f32(__ldg(in_base + static_cast<size_t>(t + 2) * in_stride + in_col));
        const float u3 = to_f32(__ldg(in_base + static_cast<size_t>(t + 3) * in_stride + in_col));

        const StateT st0 = from_f32<StateT>(u0);
        const StateT st1 = from_f32<StateT>(u1);
        const StateT st2 = from_f32<StateT>(u2);
        const StateT st3 = from_f32<StateT>(u3);

        sh_u[3 + t + 0][tid] = st0;
        sh_u[3 + t + 1][tid] = st1;
        sh_u[3 + t + 2][tid] = st2;
        sh_u[3 + t + 3][tid] = st3;

        if (conv_in_cache != nullptr) {
            conv_in_cache[static_cast<size_t>(t + 0) * d_tot + c] = st0;
            conv_in_cache[static_cast<size_t>(t + 1) * d_tot + c] = st1;
            conv_in_cache[static_cast<size_t>(t + 2) * d_tot + c] = st2;
            conv_in_cache[static_cast<size_t>(t + 3) * d_tot + c] = st3;
        }

        auto emit_one = [&](int ti, float uf) {
            const int tp0 = __ldg(d_conv_tap + ti * 3 + 0) + 3;
            const int tp1 = __ldg(d_conv_tap + ti * 3 + 1) + 3;
            const int tp2 = __ldg(d_conv_tap + ti * 3 + 2) + 3;
            const float s2 = to_f32(sh_u[tp0][tid]);
            const float s1 = to_f32(sh_u[tp1][tid]);
            const float s0 = to_f32(sh_u[tp2][tid]);
            const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, uf, b))));
            out_base[static_cast<size_t>(ti) * out_stride + out_col] = from_f32<OutT>(silu_f32(acc));
        };
        emit_one(t + 0, u0);
        emit_one(t + 1, u1);
        emit_one(t + 2, u2);
        emit_one(t + 3, u3);
    }
    for (; t < T_eff; ++t) {
        const float uf   = to_f32(__ldg(in_base + static_cast<size_t>(t) * in_stride + in_col));
        const StateT ust = from_f32<StateT>(uf);
        sh_u[3 + t][tid] = ust;
        if (conv_in_cache != nullptr) {
            conv_in_cache[static_cast<size_t>(t) * d_tot + c] = ust;
        }
        const int tp0 = __ldg(d_conv_tap + t * 3 + 0) + 3;
        const int tp1 = __ldg(d_conv_tap + t * 3 + 1) + 3;
        const int tp2 = __ldg(d_conv_tap + t * 3 + 2) + 3;
        const float s2 = to_f32(sh_u[tp0][tid]);
        const float s1 = to_f32(sh_u[tp1][tid]);
        const float s0 = to_f32(sh_u[tp2][tid]);
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, uf, b))));
        out_base[static_cast<size_t>(t) * out_stride + out_col] = from_f32<OutT>(silu_f32(acc));
    }

    nemo_pdl_trigger();
}

template <typename InT = __half, typename ConvWT = __nv_bfloat16, typename StateT = __nv_bfloat16, typename OutT = float>
inline void gdp_causal_conv1d_silu_tree(
    const InT* q_raw, const InT* k_raw, const InT* v_raw,
    const ConvWT* conv_w, const float* conv_bias,
    const StateT* conv_state_in, StateT* conv_in_cache,
    const int32_t* d_conv_tap, const int32_t* d_tree_size,
    OutT* q_out, OutT* k_out, OutT* v_out,
    int T_cap, int d_q, int d_k, int d_v,
    cudaStream_t stream = nullptr
) {
    if (T_cap <= 0) return;
    const int d_tot = d_q + d_k + d_v;
    const int grid = (d_tot + 127) / 128;
    if (T_cap <= 16) {
        nemo_launch_pdl(
            dim3(grid), dim3(128), 0, stream,
            gdp_causal_conv1d_silu_tree_k4_kernel<InT, ConvWT, StateT, OutT, 16>,
            q_raw, k_raw, v_raw, conv_w, conv_bias,
            conv_state_in, conv_in_cache, d_conv_tap, d_tree_size,
            q_out, k_out, v_out, T_cap, d_q, d_k, d_v);
    } else {
        nemo_launch_pdl(
            dim3(grid), dim3(128), 0, stream,
            gdp_causal_conv1d_silu_tree_k4_kernel<InT, ConvWT, StateT, OutT, 32>,
            q_raw, k_raw, v_raw, conv_w, conv_bias,
            conv_state_in, conv_in_cache, d_conv_tap, d_tree_size,
            q_out, k_out, v_out, T_cap, d_q, d_k, d_v);
    }
}

template <typename TreePlanT, typename InT = __half, typename ConvWT = __nv_bfloat16, typename StateT = __nv_bfloat16, typename OutT = float>
inline void gdp_causal_conv1d_silu_tree_plan(
    const InT* q_raw, const InT* k_raw, const InT* v_raw,
    const ConvWT* conv_w, const float* conv_bias,
    const StateT* conv_state_in, StateT* conv_in_cache,
    const TreePlanT* d_plan,
    OutT* q_out, OutT* k_out, OutT* v_out,
    int T_cap, int d_q, int d_k, int d_v,
    cudaStream_t stream = nullptr
) {
    gdp_causal_conv1d_silu_tree<InT, ConvWT, StateT, OutT>(
        q_raw, k_raw, v_raw, conv_w, conv_bias,
        conv_state_in, conv_in_cache,
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, conv_tap)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        q_out, k_out, v_out, T_cap, d_q, d_k, d_v, stream);
}

// ----------------------------------------------------------------------------
// 6b) Shared L2-Hot DFS Fork-Stack Tree GDP Forward (`gdp_decode_fused_tree`)
//     - Supports `B <= 32` (`B=16` primary sweet spot) with 100% READ-ONLY `S_in` (`S_live`).
//     - Uses shared L2-hot `S_fork_stack[F_max, H, 64, 128]` (`5.25 MiB` @ `B=16`, `11.25 MiB` @ `B=32`)
//       reused sequentially across all 32 GDP layers — saving `-385..-398 MiB` VRAM & eliminating `384 MiB/rd`
//       of cold `S_snap` HBM writes!
//     - Writes compact per-node commit cache (`k_norm`, `v_tilde`, `beta_decay`) on the fly during cooperative load
//       so `gdp_commit_tree_path_all_layers` replays ONLY `n_commit` accepted nodes across all 32L in ONE launch!
//     - Provides BOTH 96-CTA 4-CTA Cluster `Dv`-Split (1 launch, DSMEM norm, 11.4 KB SMEM) AND
//       non-cluster 96-CTA `Dv`-Split + PDL epilogue norm (zero cluster sync tax) so paired microbench selects winner!
// ----------------------------------------------------------------------------
static constexpr int kGdpTreeWsMaxH = 32;
static __device__ alignas(16) float    g_gdp_tree_u_ws[kTreeDFlashMaxNodes * kGdpTreeWsMaxH * 64]; // 256 KiB L2-hot
static __device__ alignas(16) float    g_gdp_tree_ssq_ws[kGdpTreeWsMaxH][8][kTreeDFlashMaxNodes];  // 32 KiB L2-hot (supports 4 or 8 slices)
static __device__ alignas(16) uint32_t g_gdp_tree_done_ws[kGdpTreeWsMaxH];                         // 128 B zero-init BSS

// Wave N5: 2-Term BF16 Tensor-Core Read-Only Tree-WY GDP Forward (`MAX_T = 8` @ 24.5 KB SMEM / `MAX_T = 16` @ 45.5 KB <= 48 KB!)
//   - Computes ALL `B` tree nodes in ONE single read pass over `S_in` (ZERO `S_fork_stack` HBM traffic,
//     ZERO sequential Householder updates over `[Dv, Dk]`!).
//   - Uses 2-term BF16 Tensor Cores (`mma.m16n8k16.f32.bf16.bf16.f32`, hi+lo = 15-bit mantissa -> <1e-4 FP32!)
//     with bank-conflict-free XOR-swizzled `DK=128` SMEM for BOTH `P = S_0 @ QK^T` (24 MMAs/warp) AND
//     `Gram = QK @ K^T` (24 MMAs/warp @ B=8, <=72 MMAs/warp @ B=16)!
//   - Carries `P` across Phase B in 4 FP32 registers/thread (ZERO extra SMEM!) before exact FP32 register-resident
//     tree-triangular solve + fused gate-first per-head RMSNorm (1 launch, PDL, Cluster-4 OR Non-Cluster)!
template <typename QkvT, typename GateT, typename OutT, typename CommitKvT = float,
          int MAX_T = 8, bool USE_CLUSTER = true, int DK = 128, int DV = 64, int P_HH = 3>
__device__ __forceinline__ void gdp_decode_fused_tree_wy_body(
    const QkvT* __restrict__ q_tilde,            // [T_cap, H, DK]
    const QkvT* __restrict__ k_tilde,            // [T_cap, H, P_HH, DK]
    const QkvT* __restrict__ v_tilde,            // [T_cap, H, P_HH, DV]
    const GateT* __restrict__ z_gate,            // [T_cap, H, DV]
    const GateT* __restrict__ b_raw,             // [T_cap, H, P_HH]
    const GateT* __restrict__ a_raw,             // [T_cap, H]
    const float* __restrict__ A_log,             // [H] FP32
    const float* __restrict__ dt_bias,           // [H] FP32
    const float* __restrict__ o_norm_w,          // [H, DV] FP32
    const float* __restrict__ S_in,              // [H, DV, DK] FP32 READ-ONLY (nullptr -> zero init)
    CommitKvT* __restrict__ k_norm_cache,        // optional [T_cap, H, P_HH, DK]
    CommitKvT* __restrict__ v_tilde_cache,       // optional [T_cap, H, P_HH, DV]
    float* __restrict__ beta_decay_cache,        // optional [T_cap, H, 4]
    const int32_t* __restrict__ d_parent_idx,    // [32] parent_idx[0] = -1, 0 <= parent_idx[u] < u
    const uint32_t* __restrict__ d_ancestor_mask,// [32] bit j set iff j lies on root->u path (incl. u)
    const int32_t* __restrict__ d_tree_size,     // optional [1]
    OutT* __restrict__ out,                      // [T_cap, H, DV]
    int T_cap, int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "Tree-WY requires Dk=128, Dv=64, P=3");
    static_assert(MAX_T == 8 || MAX_T == 16, "Tree-WY MAX_T must be 8 or 16");
    constexpr int DV_SLICE = 16;
    constexpr int MAX_MK   = 3 * MAX_T; // 24 or 48
    constexpr int MAX_MTOT = 4 * MAX_T; // 32 or 64

    const int v_slice = static_cast<int>(blockIdx.x); // 0..3
    const int h       = static_cast<int>(blockIdx.y); // 0..H-1
    if (h >= H || (!USE_CLUSTER && h >= kGdpTreeWsMaxH)) {
        nemo_pdl_trigger();
        return;
    }
    const int v_base  = v_slice * DV_SLICE;

    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int warp    = tid >> 5;                      // 0..7
    const int lane    = tid & 31;                      // 0..31
    const int g       = lane >> 2;                     // 0..7
    const int tr      = lane & 3;                      // 0..3
    const int v_local = tid >> 4;                      // 0..15
    const int k_grp   = tid & 15;                      // 0..15

    const float neg_exp_a = -expf(__ldg(A_log + h));
    const float dt_b      = __ldg(dt_bias + h);
    constexpr float q_scale = 0.08838834764831845f; // 128^-0.5
    const float my_ow = __ldg(o_norm_w + static_cast<size_t>(h) * DV + v_base + (tid & 15));

    nemo_pdl_wait();

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > MAX_T) T_eff = MAX_T;
    if (T_eff <= 0) {
        nemo_pdl_trigger();
        return;
    }
    const int M_K   = 3 * T_eff;
    const int M_TOT = 4 * T_eff;

    struct TcQkSmem {
        __nv_bfloat16 hi[MAX_MTOT][DK]; //  8 KB (B=8) / 16 KB (B=16)
        __nv_bfloat16 lo[MAX_MTOT][DK]; //  8 KB (B=8) / 16 KB (B=16)
    };
    struct PostSmem {
        float P[MAX_MTOT][DV_SLICE];    //  2 KB (B=8) /  4 KB (B=16)
        float v[MAX_MK][DV_SLICE];      //  1.5 KB     /  3 KB
        float z[MAX_T][DV_SLICE];       //  0.5 KB     /  1 KB
        float u[MAX_T][DV_SLICE];       //  0.5 KB     /  1 KB
    };
    union alignas(16) MainUnion {
        TcQkSmem tc;                    // 16 KB (B=8) / 32 KB (B=16)
        PostSmem post;                  //  4.5 KB     /  9 KB
    };
    struct TcSSmem {
        __nv_bfloat16 hi[DV_SLICE][DK]; //  4 KB
        __nv_bfloat16 lo[DV_SLICE][DK]; //  4 KB
    };
    union alignas(16) SgUnion {
        TcSSmem s;                      //  8 KB
        float   gram[MAX_MTOT][MAX_MK]; //  3 KB (B=8) / 12 KB (B=16)
    };
    __shared__ MainUnion sh_main;
    __shared__ SgUnion   sh_sg;
    __shared__ alignas(16) float    sh_beta[MAX_MK];
    __shared__ alignas(16) float    sh_decay[MAX_T];
    __shared__ alignas(16) float    sh_G_root[MAX_T];
    __shared__ alignas(16) float    sh_rel_G[MAX_T][MAX_T];
    __shared__ alignas(16) int32_t  sh_parent[MAX_T];
    __shared__ alignas(16) uint32_t sh_anc[MAX_T];
    __shared__ alignas(16) float    sh_ssq[MAX_T];
    __shared__ int                  sh_is_last;
    // Total static SMEM: 24.5 KB (MAX_T=8, 4 CTAs/SM!) / 45.5 KB (MAX_T=16 <= 48 KB, 2 CTAs/SM!)

    // 1) Load S_in [16, 128] ONCE -> XOR-swizzled 2-term BF16 `sh_sg.s.hi/lo` (0 bank conflicts!)
    if (S_in != nullptr) {
        #pragma unroll
        for (int s_iter = 0; s_iter < 2; ++s_iter) {
            const int r = warp * 2 + s_iter;
            const size_t row_off = (static_cast<size_t>(h) * DV + (v_base + r)) * DK + lane * 4;
            const float4 sv = *reinterpret_cast<const float4*>(S_in + row_off);
            uint2 sh_h, sh_l;
            f32x2_to_bf16x2_hi_lo(sv.x, sv.y, sh_h.x, sh_l.x);
            f32x2_to_bf16x2_hi_lo(sv.z, sv.w, sh_h.y, sh_l.y);
            const int col_swz = (lane * 4) ^ ((r & 7) << 3);
            *reinterpret_cast<uint2*>(&sh_sg.s.hi[r][col_swz]) = sh_h;
            *reinterpret_cast<uint2*>(&sh_sg.s.lo[r][col_swz]) = sh_l;
        }
    }

    // 2) Cooperatively load & L2-normalize ALL `k[0..T_eff-1][0..2]` & `q[0..T_eff-1]` -> XOR-swizzled `sh_main.tc`!
    for (int m = warp; m < MAX_MTOT; m += 8) {
        const int col_swz = (lane * 4) ^ ((m & 7) << 3);
        if (m < M_TOT) {
            const bool is_q = (m >= M_K);
            const int node  = is_q ? (m - M_K) : (m / 3);
            const int p_idx = is_q ? 0 : (m - node * 3);
            const QkvT* src = is_q
                ? (q_tilde + (static_cast<size_t>(node) * H + h) * DK)
                : (k_tilde + ((static_cast<size_t>(node) * H + h) * P_HH + p_idx) * DK);
            float x0, x1, x2, x3;
            if constexpr (std::is_same_v<QkvT, float>) {
                const float4 xv = *reinterpret_cast<const float4*>(src + lane * 4);
                x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
            } else {
                x0 = to_f32(src[lane * 4 + 0]); x1 = to_f32(src[lane * 4 + 1]);
                x2 = to_f32(src[lane * 4 + 2]); x3 = to_f32(src[lane * 4 + 3]);
            }
            float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss + 1e-6f) * (is_q ? q_scale : 1.0f);
            const float4 nv = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);

            uint2 kh, kl;
            f32x2_to_bf16x2_hi_lo(nv.x, nv.y, kh.x, kl.x);
            f32x2_to_bf16x2_hi_lo(nv.z, nv.w, kh.y, kl.y);
            *reinterpret_cast<uint2*>(&sh_main.tc.hi[m][col_swz]) = kh;
            *reinterpret_cast<uint2*>(&sh_main.tc.lo[m][col_swz]) = kl;

            if (!is_q && v_slice == 0 && k_norm_cache != nullptr) {
                CommitKvT* kc = k_norm_cache + ((static_cast<size_t>(node) * H + h) * P_HH + p_idx) * DK + lane * 4;
                if constexpr (std::is_same_v<CommitKvT, float>) {
                    *reinterpret_cast<float4*>(kc) = nv;
                } else if constexpr (std::is_same_v<CommitKvT, __half>) {
                    uint2 raw;
                    auto* h2 = reinterpret_cast<__half2*>(&raw);
                    h2[0] = __floats2half2_rn(nv.x, nv.y);
                    h2[1] = __floats2half2_rn(nv.z, nv.w);
                    *reinterpret_cast<uint2*>(kc) = raw;
                } else {
                    wr_store4_bf16(reinterpret_cast<__nv_bfloat16*>(kc), nv.x, nv.y, nv.z, nv.w);
                }
            }
        } else {
            *reinterpret_cast<uint2*>(&sh_main.tc.hi[m][col_swz]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sh_main.tc.lo[m][col_swz]) = make_uint2(0u, 0u);
        }
    }

    // 3) Load beta, decay, parent_idx, ancestor_mask (+ populate `beta_decay_cache` on v_slice==0!)
    if (tid < T_eff * 4) {
        const int node = tid >> 2;
        const int c    = tid & 3;
        float val = 0.0f;
        if (c < P_HH) {
            val = sigmoid_f32(to_f32(b_raw[(static_cast<size_t>(node) * H + h) * P_HH + c]));
            sh_beta[node * 3 + c] = val;
        } else {
            float gv = neg_exp_a * softplus_f32(to_f32(a_raw[static_cast<size_t>(node) * H + h]) + dt_b);
            if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
            val = expf(gv);
            sh_decay[node]  = val;
            sh_parent[node] = __ldg(d_parent_idx + node);
            sh_anc[node]    = __ldg(d_ancestor_mask + node);
        }
        if (v_slice == 0 && beta_decay_cache != nullptr) {
            beta_decay_cache[(static_cast<size_t>(node) * H + h) * 4 + c] = val;
        }
    }
    __syncthreads();

    // 4) Exact multiplication-only cumulative tree decays `sh_G_root` & `sh_rel_G` (runs concurrently with Phase A!)
    if (tid == ((MAX_T == 8) ? 255 : 0)) {
        for (int u = 0; u < T_eff; ++u) {
            const int par = sh_parent[u];
            const float dc = sh_decay[u];
            sh_G_root[u] = (par >= 0) ? (sh_G_root[par] * dc) : dc;
            for (int a = 0; a < u; ++a) {
                sh_rel_G[u][a] = (par >= 0 && ((sh_anc[par] >> a) & 1u)) ? (dc * sh_rel_G[par][a]) : 0.0f;
            }
            sh_rel_G[u][u] = 1.0f;
            for (int a = u + 1; a < MAX_T; ++a) sh_rel_G[u][a] = 0.0f;
        }
    }

    // 5) Phase A: Base projection `P = S_0 @ QK^T` via 2-Term BF16 Tensor Cores (`24 MMAs/warp`!)
    //    Held in 4 FP32 registers (`p0..p3`) across Phase B -> ZERO extra SMEM!
    const int swz = g << 3;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    if (S_in != nullptr && ((MAX_T == 16) || (warp < 4))) {
        const int n0 = warp * 8;
        #pragma unroll
        for (int ks = 0; ks < DK; ks += 16) {
            const int c_lo = (ks + tr * 2) ^ swz;
            const int c_hi = (ks + 8 + tr * 2) ^ swz;
            const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_sg.s.hi[g][c_lo]);
            const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_sg.s.hi[g + 8][c_lo]);
            const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_sg.s.hi[g][c_hi]);
            const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_sg.s.hi[g + 8][c_hi]);
            const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_sg.s.lo[g][c_lo]);
            const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_sg.s.lo[g + 8][c_lo]);
            const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_sg.s.lo[g][c_hi]);
            const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_sg.s.lo[g + 8][c_hi]);
            const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.hi[n0 + g][c_lo]);
            const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.hi[n0 + g][c_hi]);
            const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.lo[n0 + g][c_lo]);
            const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.lo[n0 + g][c_hi]);
            mma_m16n8k16_bf16(p0, p1, p2, p3, ah0, ah1, ah2, ah3, bh0, bh1);
            mma_m16n8k16_bf16(p0, p1, p2, p3, ah0, ah1, ah2, ah3, bl0, bl1);
            mma_m16n8k16_bf16(p0, p1, p2, p3, al0, al1, al2, al3, bh0, bh1);
        }
    }
    __syncthreads(); // `sh_sg.s` is now DEAD (reused for `sh_sg.gram`) & `sh_rel_G` is visible!

    // 6) Phase B: Tree-masked Gram matrix `sh_sg.gram = rel_G * (QK @ K^T)` via 2-Term BF16 Tensor Cores!
    //    Strictly lower-triangular tiles ONLY (`5` active tiles @ B=8, `18` active tiles @ B=16)!
    {
        auto write_gram = [&](int r, int c, float dot) {
            float val = 0.0f;
            if (r < M_TOT && c < M_K) {
                const int u_j = c / 3;
                if (r < M_K) {
                    const int u_m = r / 3;
                    if (u_j == u_m) {
                        if (c < r) val = dot;
                    } else if (u_j < u_m && (((sh_anc[u_m] >> u_j) & 1u) != 0u)) {
                        val = dot * sh_rel_G[u_m][u_j];
                    }
                } else {
                    const int u_m = r - M_K;
                    if (((sh_anc[u_m] >> u_j) & 1u) != 0u) {
                        val = dot * sh_rel_G[u_m][u_j];
                    }
                }
            }
            sh_sg.gram[r][c] = val;
        };

        constexpr int kNTiles  = (MAX_T == 8) ? 6 : 24;
        constexpr int kNActive = (MAX_T == 8) ? 5 : 18;

        for (int t_idx = warp; t_idx < kNTiles; t_idx += 8) {
            int mt = 0, nt = 0;
            if constexpr (MAX_T == 8) {
                if (t_idx < 2)      { mt = 0; nt = t_idx; }
                else if (t_idx < 5) { mt = 1; nt = t_idx - 2; }
                else                { mt = 0; nt = 2; }
            } else {
                if (t_idx < 2)       { mt = 0; nt = t_idx; }
                else if (t_idx < 6)  { mt = 1; nt = t_idx - 2; }
                else if (t_idx < 12) { mt = 2; nt = t_idx - 6; }
                else if (t_idx < 18) { mt = 3; nt = t_idx - 12; }
                else if (t_idx < 22) { mt = 0; nt = t_idx - 16; }
                else                 { mt = 1; nt = t_idx - 18; }
            }
            const int m0 = mt * 16;
            const int n0 = nt * 8;
            const int r0 = m0 + g, r1 = r0 + 8;
            const int c0 = n0 + tr * 2, c1 = c0 + 1;
            if (t_idx >= kNActive) {
                sh_sg.gram[r0][c0] = 0.0f; sh_sg.gram[r0][c1] = 0.0f;
                sh_sg.gram[r1][c0] = 0.0f; sh_sg.gram[r1][c1] = 0.0f;
            } else {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < DK; ks += 16) {
                    const int c_lo = (ks + tr * 2) ^ swz;
                    const int c_hi = (ks + 8 + tr * 2) ^ swz;
                    const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.hi[m0 + g][c_lo]);
                    const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.hi[m0 + g + 8][c_lo]);
                    const uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.hi[m0 + g][c_hi]);
                    const uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.hi[m0 + g + 8][c_hi]);
                    const uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.lo[m0 + g][c_lo]);
                    const uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.lo[m0 + g + 8][c_lo]);
                    const uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.lo[m0 + g][c_hi]);
                    const uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.lo[m0 + g + 8][c_hi]);
                    const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.hi[n0 + g][c_lo]);
                    const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.hi[n0 + g][c_hi]);
                    const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.lo[n0 + g][c_lo]);
                    const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_main.tc.lo[n0 + g][c_hi]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
                }
                write_gram(r0, c0, d0); write_gram(r0, c1, d1);
                write_gram(r1, c0, d2); write_gram(r1, c1, d3);
            }
        }
    }
    __syncthreads(); // `sh_main.tc` is now DEAD -> safely repurpose union `sh_main.post`!

    // 7) Scatter register-held `P` + load `v_tilde` (+ `v_tilde_cache`) & `z_gate` into `sh_main.post`!
    if ((MAX_T == 16) || (warp < 4)) {
        const int m_p = warp * 8 + tr * 2;
        sh_main.post.P[m_p + 0][g]     = p0;
        sh_main.post.P[m_p + 1][g]     = p1;
        sh_main.post.P[m_p + 0][g + 8] = p2;
        sh_main.post.P[m_p + 1][g + 8] = p3;
    }

    for (int idx = tid; idx < T_eff * 64; idx += 256) {
        const int node = idx >> 6;
        const int r    = idx & 63;
        if (r < 48) {
            const int p  = r >> 4;
            const int vl = r & 15;
            const size_t v_off = ((static_cast<size_t>(node) * H + h) * P_HH + p) * DV + v_base + vl;
            const float vv = to_f32(v_tilde[v_off]);
            sh_main.post.v[node * 3 + p][vl] = vv;
            if (v_tilde_cache != nullptr) {
                v_tilde_cache[v_off] = from_f32<CommitKvT>(vv);
            }
        } else {
            const int vl = r - 48;
            sh_main.post.z[node][vl] = to_f32(z_gate[(static_cast<size_t>(node) * H + h) * DV + v_base + vl]);
        }
    }
    __syncthreads();

    // 8) Phase C: Register-resident `M_K`-step Tree-Triangular Solve across all 16 `v_local` rows (ZERO barriers!)
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    for (int m = 0; m < M_K; ++m) {
        float acc = (k_grp < M_K) ? (sh_sg.gram[m][k_grp] * d0) : 0.0f;
        if (k_grp + 16 < M_K) acc = fmaf(sh_sg.gram[m][k_grp + 16], d1, acc);
        if constexpr (MAX_T == 16) {
            if (k_grp + 32 < M_K) acc = fmaf(sh_sg.gram[m][k_grp + 32], d2, acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);

        const int u_m = m / 3;
        const float pred = fmaf(sh_G_root[u_m], sh_main.post.P[m][v_local], acc);
        const float dm   = (sh_main.post.v[m][v_local] - pred) * sh_beta[m];
        if (m < 16) {
            if (k_grp == m) d0 = dm;
        } else if (m < 32) {
            if (k_grp == (m - 16)) d1 = dm;
        } else if constexpr (MAX_T == 16) {
            if (k_grp == (m - 32)) d2 = dm;
        }
    }

    // 9) Compute gated output `u[node, v_local]` for all `T_eff` nodes (ZERO barriers!)
    for (int u = 0; u < T_eff; ++u) {
        const int row = M_K + u;
        float acc = (k_grp < M_K) ? (sh_sg.gram[row][k_grp] * d0) : 0.0f;
        if (k_grp + 16 < M_K) acc = fmaf(sh_sg.gram[row][k_grp + 16], d1, acc);
        if constexpr (MAX_T == 16) {
            if (k_grp + 32 < M_K) acc = fmaf(sh_sg.gram[row][k_grp + 32], d2, acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (k_grp == 0) {
            const float ov = fmaf(sh_G_root[u], sh_main.post.P[row][v_local], acc);
            sh_main.post.u[u][v_local] = ov * silu_f32(sh_main.post.z[u][v_local]);
        }
    }
    __syncthreads();

    // 10) Phase D: Fused Gate-First Per-Head RMSNorm across all 4 `v_slice`s (ZERO 2nd launch!)
    {
        const int u  = tid >> 4;
        const int vl = tid & 15;
        const float uv = (u < T_eff) ? sh_main.post.u[u][vl] : 0.0f;
        float ss = uv * uv;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (u < T_eff) {
            if constexpr (!USE_CLUSTER) {
                g_gdp_tree_u_ws[(static_cast<size_t>(u) * H + h) * DV + v_base + vl] = uv;
            }
            if (vl == 0) {
                sh_ssq[u] = ss;
                if constexpr (!USE_CLUSTER) {
                    g_gdp_tree_ssq_ws[h][v_slice][u] = ss;
                }
            }
        }
    }
    __syncthreads();

    if constexpr (USE_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
        auto arr_tok = cluster.barrier_arrive();
        cluster.barrier_wait(std::move(arr_tok));

        if (tid < T_eff * DV_SLICE) {
            const int u  = tid >> 4;
            const int vl = tid & 15;
            float tot_ssq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                tot_ssq += cluster.map_shared_rank(sh_ssq, r)[u];
            }
            const float inv_rms = rsqrtf(tot_ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
            out[(static_cast<size_t>(u) * H + h) * DV + v_base + vl] =
                from_f32<OutT>(sh_main.post.u[u][vl] * inv_rms * my_ow);
        }
        nemo_pdl_trigger();
        cluster.sync();
#endif
    } else {
        if (tid == 0) {
            __threadfence();
            const uint32_t prev = atomicAdd(&g_gdp_tree_done_ws[h], 1u);
            sh_is_last = (prev == 3u) ? 1 : 0;
        }
        __syncthreads();
        if (sh_is_last) {
            if (tid == 0) g_gdp_tree_done_ws[h] = 0u;
            // Fixed ascending r=0..3 slice order -> 100% deterministic `diff_bits=0`!
            for (int u = warp; u < T_eff; u += 8) {
                const float tot_ssq = __ldcg(&g_gdp_tree_ssq_ws[h][0][u])
                                    + __ldcg(&g_gdp_tree_ssq_ws[h][1][u])
                                    + __ldcg(&g_gdp_tree_ssq_ws[h][2][u])
                                    + __ldcg(&g_gdp_tree_ssq_ws[h][3][u]);
                const float inv_rms = rsqrtf(tot_ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
                const size_t base = (static_cast<size_t>(u) * H + h) * DV;
                const float u0 = __ldcg(&g_gdp_tree_u_ws[base + lane]);
                const float u1 = __ldcg(&g_gdp_tree_u_ws[base + lane + 32]);
                const float ow0 = __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane);
                const float ow1 = __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane + 32);
                out[base + lane]      = from_f32<OutT>(u0 * inv_rms * ow0);
                out[base + lane + 32] = from_f32<OutT>(u1 * inv_rms * ow1);
            }
        }
        nemo_pdl_trigger();
    }
}

template <typename QkvT, typename GateT, typename OutT, typename CommitKvT = float,
          int MAX_T = 8, int DK = 128, int DV = 64, int P_HH = 3>
static __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(256, 2)
void gdp_decode_fused_tree_wy_cluster_kernel(
    const QkvT* __restrict__ q_tilde,
    const QkvT* __restrict__ k_tilde,
    const QkvT* __restrict__ v_tilde,
    const GateT* __restrict__ z_gate,
    const GateT* __restrict__ b_raw,
    const GateT* __restrict__ a_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    const float* __restrict__ S_in,
    CommitKvT* __restrict__ k_norm_cache,
    CommitKvT* __restrict__ v_tilde_cache,
    float* __restrict__ beta_decay_cache,
    const int32_t* __restrict__ d_parent_idx,
    const uint32_t* __restrict__ d_ancestor_mask,
    const int32_t* __restrict__ d_tree_size,
    OutT* __restrict__ out,
    int T_cap, int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    gdp_decode_fused_tree_wy_body<QkvT, GateT, OutT, CommitKvT, MAX_T, true, DK, DV, P_HH>(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
        A_log, dt_bias, o_norm_w, S_in,
        k_norm_cache, v_tilde_cache, beta_decay_cache,
        d_parent_idx, d_ancestor_mask, d_tree_size,
        out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
#endif
}

template <typename QkvT, typename GateT, typename OutT, typename CommitKvT = float,
          int MAX_T = 8, int DK = 128, int DV = 64, int P_HH = 3>
static __global__ __launch_bounds__(256, 2)
void gdp_decode_fused_tree_wy_nocluster_kernel(
    const QkvT* __restrict__ q_tilde,
    const QkvT* __restrict__ k_tilde,
    const QkvT* __restrict__ v_tilde,
    const GateT* __restrict__ z_gate,
    const GateT* __restrict__ b_raw,
    const GateT* __restrict__ a_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    const float* __restrict__ S_in,
    CommitKvT* __restrict__ k_norm_cache,
    CommitKvT* __restrict__ v_tilde_cache,
    float* __restrict__ beta_decay_cache,
    const int32_t* __restrict__ d_parent_idx,
    const uint32_t* __restrict__ d_ancestor_mask,
    const int32_t* __restrict__ d_tree_size,
    OutT* __restrict__ out,
    int T_cap, int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    gdp_decode_fused_tree_wy_body<QkvT, GateT, OutT, CommitKvT, MAX_T, false, DK, DV, P_HH>(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
        A_log, dt_bias, o_norm_w, S_in,
        k_norm_cache, v_tilde_cache, beta_decay_cache,
        d_parent_idx, d_ancestor_mask, d_tree_size,
        out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
}

template <typename QkvT = float, typename GateT = __half, typename OutT = __half, typename CommitKvT = float>
inline void gdp_decode_fused_tree_wy(
    const QkvT* q_tilde, const QkvT* k_tilde, const QkvT* v_tilde,
    const GateT* z_gate, const GateT* b_raw, const GateT* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in,
    CommitKvT* k_norm_cache, CommitKvT* v_tilde_cache, float* beta_decay_cache,
    const int32_t* d_parent_idx, const uint32_t* d_ancestor_mask, const int32_t* d_tree_size,
    OutT* out,
    int T_cap, int H = 24,
    float rms_norm_eps = 1e-5f,
    bool has_decay_lower_bound = false,
    float decay_lower_bound = 0.0f,
    cudaStream_t stream = nullptr,
    bool use_cluster = false
) {
    if (T_cap <= 0 || H <= 0) return;
    dim3 grid(4, H);
    if (use_cluster && nemo_pdl_supported()) {
        if (T_cap <= 8) {
            nemo_launch_pdl(
                grid, dim3(256), 0, stream,
                gdp_decode_fused_tree_wy_cluster_kernel<QkvT, GateT, OutT, CommitKvT, 8, 128, 64, 3>,
                q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
                A_log, dt_bias, o_norm_w, S_in,
                k_norm_cache, v_tilde_cache, beta_decay_cache,
                d_parent_idx, d_ancestor_mask, d_tree_size,
                out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
        } else {
            nemo_launch_pdl(
                grid, dim3(256), 0, stream,
                gdp_decode_fused_tree_wy_cluster_kernel<QkvT, GateT, OutT, CommitKvT, 16, 128, 64, 3>,
                q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
                A_log, dt_bias, o_norm_w, S_in,
                k_norm_cache, v_tilde_cache, beta_decay_cache,
                d_parent_idx, d_ancestor_mask, d_tree_size,
                out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
        }
    } else {
        if (T_cap <= 8) {
            nemo_launch_pdl(
                grid, dim3(256), 0, stream,
                gdp_decode_fused_tree_wy_nocluster_kernel<QkvT, GateT, OutT, CommitKvT, 8, 128, 64, 3>,
                q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
                A_log, dt_bias, o_norm_w, S_in,
                k_norm_cache, v_tilde_cache, beta_decay_cache,
                d_parent_idx, d_ancestor_mask, d_tree_size,
                out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
        } else {
            nemo_launch_pdl(
                grid, dim3(256), 0, stream,
                gdp_decode_fused_tree_wy_nocluster_kernel<QkvT, GateT, OutT, CommitKvT, 16, 128, 64, 3>,
                q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
                A_log, dt_bias, o_norm_w, S_in,
                k_norm_cache, v_tilde_cache, beta_decay_cache,
                d_parent_idx, d_ancestor_mask, d_tree_size,
                out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
        }
    }
}

template <typename QkvT, typename GateT, typename OutT, typename CommitKvT = float,
          int MAX_T = 16, int TB_MAX = 8, int DK = 128, int DV = 64, int P_HH = 3>
static __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(256, 2)
void gdp_decode_fused_tree_dvsplit_cluster_kernel(
    const QkvT* __restrict__ q_tilde,            // [T_cap, H, DK]
    const QkvT* __restrict__ k_tilde,            // [T_cap, H, P_HH, DK]
    const QkvT* __restrict__ v_tilde,            // [T_cap, H, P_HH, DV]
    const GateT* __restrict__ z_gate,            // [T_cap, H, DV]
    const GateT* __restrict__ b_raw,             // [T_cap, H, P_HH]
    const GateT* __restrict__ a_raw,             // [T_cap, H]
    const float* __restrict__ A_log,             // [H] FP32
    const float* __restrict__ dt_bias,           // [H] FP32
    const float* __restrict__ o_norm_w,          // [H, DV] FP32
    const float* __restrict__ S_in,              // [H, DV, DK] FP32 READ-ONLY (nullptr -> zero init)
    float* __restrict__ S_fork_stack,            // [F_max, H, DV, DK] FP32 shared L2-hot DFS fork stack
    CommitKvT* __restrict__ k_norm_cache,        // optional [T_cap, H, P_HH, DK]
    CommitKvT* __restrict__ v_tilde_cache,       // optional [T_cap, H, P_HH, DV]
    float* __restrict__ beta_decay_cache,        // optional [T_cap, H, 4] ({b0, b1, b2, decay})
    const int32_t* __restrict__ d_dfs_order,     // [32] DFS preorder node indices
    const int8_t* __restrict__ d_dfs_load_slot,  // [32] -1 or fork slot to reload before step
    const int8_t* __restrict__ d_dfs_save_slot,  // [32] -1 or fork slot to save after step
    const int32_t* __restrict__ d_tree_size,     // optional [1] device tree size (nullptr -> T_cap)
    OutT* __restrict__ out,                      // [T_cap, H, DV]
    int T_cap, int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "gdp_decode_fused_tree_dvsplit_cluster_kernel requires Dk=128, Dv=64, P=3");
    static_assert(MAX_T == 16 || MAX_T == 32, "MAX_T must be 16 or 32");
    constexpr int DV_SLICE = 16;

    const int v_slice = static_cast<int>(blockIdx.x); // 0..3
    const int h       = static_cast<int>(blockIdx.y); // 0..H-1
    if (h >= H) {
        nemo_pdl_trigger();
        return;
    }
    const int v_base  = v_slice * DV_SLICE;

    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int warp    = tid >> 5;                      // 0..7
    const int lane    = tid & 31;                      // 0..31
    const int v_local = tid >> 4;                      // 0..15
    const int k_grp   = tid & 15;                      // 0..15 (16 threads/row x 8 cols/thread = 128)
    const int v_row   = v_base + v_local;

    nemo_pdl_wait();

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > MAX_T) T_eff = MAX_T;
    if (T_eff <= 0) {
        nemo_pdl_trigger();
        return;
    }

    __shared__ alignas(16) float   sh_q[TB_MAX][DK];             // 2,048 B (TB=4)
    __shared__ alignas(16) float   sh_k[TB_MAX][P_HH][DK];       // 6,144 B (TB=4)
    __shared__ alignas(16) float   sh_v[TB_MAX][P_HH][DV_SLICE]; //   768 B (TB=4)
    __shared__ alignas(16) float   sh_z[TB_MAX][DV_SLICE];       //   256 B (TB=4)
    __shared__ alignas(16) float   sh_beta[TB_MAX][P_HH];        //    48 B
    __shared__ alignas(16) float   sh_decay[TB_MAX];             //    16 B
    __shared__ alignas(16) float   sh_u[MAX_T][DV_SLICE];        // 1,024 B (MAX_T=16) / 2,048 B (32)
    __shared__ alignas(16) float   sh_ssq[MAX_T];                //    64 B / 128 B
    // Total static SMEM ~= 10.4 KiB (TB=4, MAX_T=16) / 11.5 KiB (32) << 48 KiB, <= 78 regs, 0B spills!
    // `d_dfs_order/load/save` (<= 192 B total) hit L1 uniform cache directly -> saves 1 full CTA barrier!

    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t head_s_stride = static_cast<size_t>(DV) * DK;
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;
    if (S_in != nullptr) {
        s0 = *reinterpret_cast<const float4*>(S_in + row_s_off + 0);
        s1 = *reinterpret_cast<const float4*>(S_in + row_s_off + 64);
    }

    const float neg_exp_a = -expf(__ldg(A_log + h));
    const float dt_b      = __ldg(dt_bias + h);
    constexpr float q_scale = 0.08838834764831845f; // 128^-0.5
    const float my_ow = __ldg(o_norm_w + static_cast<size_t>(h) * DV + v_base + (tid & 15));

    for (int step0 = 0; step0 < T_eff; step0 += TB_MAX) {
        const int tb_cur = min(TB_MAX, T_eff - step0);

        // 1) Cooperatively load & L2-normalize q & k[0..2] for tb_cur DFS nodes (+ vectorized k_norm cache!)
        for (int vec_id = warp; vec_id < tb_cur * 4; vec_id += 8) {
            const int tk   = vec_id >> 2;
            const int kind = vec_id & 3;
            const int node = __ldg(d_dfs_order + step0 + tk);
            const QkvT* src = (kind == 0)
                ? (q_tilde + (static_cast<size_t>(node) * H + h) * DK)
                : (k_tilde + ((static_cast<size_t>(node) * H + h) * P_HH + (kind - 1)) * DK);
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
            const float4 nv = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
            float* dst = (kind == 0) ? sh_q[tk] : sh_k[tk][kind - 1];
            *reinterpret_cast<float4*>(dst + lane * 4) = nv;

            if (kind != 0 && v_slice == 0 && k_norm_cache != nullptr) {
                CommitKvT* kc = k_norm_cache + ((static_cast<size_t>(node) * H + h) * P_HH + (kind - 1)) * DK + lane * 4;
                if constexpr (std::is_same_v<CommitKvT, float>) {
                    *reinterpret_cast<float4*>(kc) = nv;
                } else if constexpr (std::is_same_v<CommitKvT, __half>) {
                    uint2 raw;
                    auto* h2 = reinterpret_cast<__half2*>(&raw);
                    h2[0] = __floats2half2_rn(nv.x, nv.y);
                    h2[1] = __floats2half2_rn(nv.z, nv.w);
                    *reinterpret_cast<uint2*>(kc) = raw;
                } else {
                    uint2 raw;
                    auto* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
                    b2[0] = __floats2bfloat162_rn(nv.x, nv.y);
                    b2[1] = __floats2bfloat162_rn(nv.z, nv.w);
                    *reinterpret_cast<uint2*>(kc) = raw;
                }
            }
        }

        // 2) Cooperatively load v[0..2] & z_gate for this v_slice (+ cache v_tilde for this v_slice!)
        for (int idx = tid; idx < tb_cur * 64; idx += 256) {
            const int tk   = idx >> 6;
            const int r    = idx & 63;
            const int node = __ldg(d_dfs_order + step0 + tk);
            if (r < 48) {
                const int p  = r >> 4;
                const int vl = r & 15;
                const size_t v_off = ((static_cast<size_t>(node) * H + h) * P_HH + p) * DV + v_base + vl;
                const float vv = to_f32(v_tilde[v_off]);
                sh_v[tk][p][vl] = vv;
                if (v_tilde_cache != nullptr) {
                    v_tilde_cache[v_off] = from_f32<CommitKvT>(vv);
                }
            } else {
                const int vl = r - 48;
                sh_z[tk][vl] = to_f32(z_gate[(static_cast<size_t>(node) * H + h) * DV + v_base + vl]);
            }
        }

        // 3) Cooperatively compute beta[0..2] & decay (+ cache beta_decay on v_slice==0!)
        if (tid < tb_cur * 4) {
            const int tk   = tid >> 2;
            const int c    = tid & 3;
            const int node = __ldg(d_dfs_order + step0 + tk);
            float val = 0.0f;
            if (c < P_HH) {
                val = sigmoid_f32(to_f32(b_raw[(static_cast<size_t>(node) * H + h) * P_HH + c]));
                sh_beta[tk][c] = val;
            } else {
                float gv = neg_exp_a * softplus_f32(to_f32(a_raw[static_cast<size_t>(node) * H + h]) + dt_b);
                if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
                val = expf(gv);
                sh_decay[tk] = val;
            }
            if (v_slice == 0 && beta_decay_cache != nullptr) {
                beta_decay_cache[(static_cast<size_t>(node) * H + h) * 4 + c] = val;
            }
        }
        __syncthreads();

        // 4) DFS recurrence steps: uniform L1 load of dfs_order/load/save, <= 78 regs (3 CTAs/SM!)
        for (int tk = 0; tk < tb_cur; ++tk) {
            const int step      = step0 + tk;
            const int node      = __ldg(d_dfs_order + step);
            const int load_slot = static_cast<int>(__ldg(d_dfs_load_slot + step));
            if (load_slot >= 0) {
                const size_t fk_off = static_cast<size_t>(load_slot) * H * head_s_stride + row_s_off;
                s0 = *reinterpret_cast<const float4*>(S_fork_stack + fk_off + 0);
                s1 = *reinterpret_cast<const float4*>(S_fork_stack + fk_off + 64);
            }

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
                    sh_u[node][v_local] = ov * silu_f32(sh_z[tk][v_local]);
                }
            }

            const int save_slot = static_cast<int>(__ldg(d_dfs_save_slot + step));
            if (save_slot >= 0) {
                const size_t fk_off = static_cast<size_t>(save_slot) * H * head_s_stride + row_s_off;
                *reinterpret_cast<float4*>(S_fork_stack + fk_off + 0)  = s0;
                *reinterpret_cast<float4*>(S_fork_stack + fk_off + 64) = s1;
            }
        }
        if (step0 + TB_MAX < T_eff) __syncthreads();
    }

    __syncthreads();

    // 5) Compute per-node partial sum-of-squares for this v_slice
    if constexpr (MAX_T == 16) {
        const int u  = tid >> 4;
        const int vl = tid & 15;
        const float uv = (u < T_eff) ? sh_u[u][vl] : 0.0f;
        float ss = uv * uv;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (u < T_eff && vl == 0) sh_ssq[u] = ss;
    } else {
        for (int t_base = 0; t_base < T_eff; t_base += 16) {
            const int u  = t_base + (tid >> 4);
            const int vl = tid & 15;
            const float uv = (u < T_eff) ? sh_u[u][vl] : 0.0f;
            float ss = uv * uv;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (u < T_eff && vl == 0) sh_ssq[u] = ss;
        }
    }
    __syncthreads();

    // 6) ONE DSMEM cluster barrier to combine 4 v_slices' ssq & write final gate-first RMSNorm output!
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    auto arr_tok = cluster.barrier_arrive();
    cluster.barrier_wait(std::move(arr_tok));

    if constexpr (MAX_T == 16) {
        if (tid < T_eff * DV_SLICE) {
            const int u  = tid >> 4;
            const int vl = tid & 15;
            float tot_ssq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                tot_ssq += cluster.map_shared_rank(sh_ssq, r)[u];
            }
            const float inv_rms = rsqrtf(tot_ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
            out[(static_cast<size_t>(u) * H + h) * DV + v_base + vl] = from_f32<OutT>(sh_u[u][vl] * inv_rms * my_ow);
        }
    } else {
        for (int idx = tid; idx < T_eff * DV_SLICE; idx += 256) {
            const int u  = idx >> 4;
            const int vl = idx & 15;
            float tot_ssq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                tot_ssq += cluster.map_shared_rank(sh_ssq, r)[u];
            }
            const float inv_rms = rsqrtf(tot_ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
            out[(static_cast<size_t>(u) * H + h) * DV + v_base + vl] = from_f32<OutT>(sh_u[u][vl] * inv_rms * my_ow);
        }
    }
    nemo_pdl_trigger();
    cluster.sync();
#endif
}

// Non-cluster 96-CTA Dv-Split Tree GDP Forward + PDL epilogue RMSNorm (for paired cluster vs non-cluster benchmark!).
template <typename QkvT, typename GateT, typename CommitKvT = float,
          int TB_MAX = 4, int DK = 128, int DV = 64, int P_HH = 3>
static __global__ __launch_bounds__(256, 2)
void gdp_decode_fused_tree_dvsplit_nocluster_kernel(
    const QkvT* __restrict__ q_tilde,
    const QkvT* __restrict__ k_tilde,
    const QkvT* __restrict__ v_tilde,
    const GateT* __restrict__ z_gate,
    const GateT* __restrict__ b_raw,
    const GateT* __restrict__ a_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ S_in,
    float* __restrict__ S_fork_stack,
    CommitKvT* __restrict__ k_norm_cache,
    CommitKvT* __restrict__ v_tilde_cache,
    float* __restrict__ beta_decay_cache,
    const int32_t* __restrict__ d_dfs_order,
    const int8_t* __restrict__ d_dfs_load_slot,
    const int8_t* __restrict__ d_dfs_save_slot,
    const int32_t* __restrict__ d_tree_size,
    int T_cap, int H,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "gdp_decode_fused_tree_dvsplit_nocluster_kernel requires Dk=128, Dv=64, P=3");
    constexpr int DV_SLICE = 16;

    const int v_slice = static_cast<int>(blockIdx.x);
    const int h       = static_cast<int>(blockIdx.y);
    if (h >= H || h >= kGdpTreeWsMaxH) return;
    const int v_base  = v_slice * DV_SLICE;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int v_local = tid >> 4;
    const int k_grp   = tid & 15;
    const int v_row   = v_base + v_local;

    nemo_pdl_wait();

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;
    if (T_eff <= 0) {
        nemo_pdl_trigger();
        return;
    }

    __shared__ alignas(16) float   sh_q[TB_MAX][DK];
    __shared__ alignas(16) float   sh_k[TB_MAX][P_HH][DK];
    __shared__ alignas(16) float   sh_v[TB_MAX][P_HH][DV_SLICE];
    __shared__ alignas(16) float   sh_z[TB_MAX][DV_SLICE];
    __shared__ alignas(16) float   sh_beta[TB_MAX][P_HH];
    __shared__ alignas(16) float   sh_decay[TB_MAX];
    __shared__ alignas(16) int32_t sh_dfs_order[kTreeDFlashMaxNodes];
    __shared__ alignas(16) int8_t  sh_dfs_load[kTreeDFlashMaxNodes];
    __shared__ alignas(16) int8_t  sh_dfs_save[kTreeDFlashMaxNodes];

    if (tid < T_eff) {
        sh_dfs_order[tid] = __ldg(d_dfs_order + tid);
        sh_dfs_load[tid]  = __ldg(d_dfs_load_slot + tid);
        sh_dfs_save[tid]  = __ldg(d_dfs_save_slot + tid);
    }

    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t head_s_stride = static_cast<size_t>(DV) * DK;
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;
    if (S_in != nullptr) {
        s0 = *reinterpret_cast<const float4*>(S_in + row_s_off + 0);
        s1 = *reinterpret_cast<const float4*>(S_in + row_s_off + 64);
    }

    const float neg_exp_a = -expf(__ldg(A_log + h));
    const float dt_b      = __ldg(dt_bias + h);
    constexpr float q_scale = 0.08838834764831845f;
    __syncthreads();

    for (int step0 = 0; step0 < T_eff; step0 += TB_MAX) {
        const int tb_cur = min(TB_MAX, T_eff - step0);

        for (int vec_id = warp; vec_id < tb_cur * 4; vec_id += 8) {
            const int tk   = vec_id >> 2;
            const int kind = vec_id & 3;
            const int node = sh_dfs_order[step0 + tk];
            const QkvT* src = (kind == 0)
                ? (q_tilde + (static_cast<size_t>(node) * H + h) * DK)
                : (k_tilde + ((static_cast<size_t>(node) * H + h) * P_HH + (kind - 1)) * DK);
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
            const float4 nv = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
            float* dst = (kind == 0) ? sh_q[tk] : sh_k[tk][kind - 1];
            *reinterpret_cast<float4*>(dst + lane * 4) = nv;

            if (kind != 0 && v_slice == 0 && k_norm_cache != nullptr) {
                CommitKvT* kc = k_norm_cache + ((static_cast<size_t>(node) * H + h) * P_HH + (kind - 1)) * DK + lane * 4;
                if constexpr (std::is_same_v<CommitKvT, float>) {
                    *reinterpret_cast<float4*>(kc) = nv;
                } else {
                    kc[0] = from_f32<CommitKvT>(nv.x);
                    kc[1] = from_f32<CommitKvT>(nv.y);
                    kc[2] = from_f32<CommitKvT>(nv.z);
                    kc[3] = from_f32<CommitKvT>(nv.w);
                }
            }
        }

        if (tid < tb_cur * 64) {
            const int tk   = tid >> 6;
            const int r    = tid & 63;
            const int node = sh_dfs_order[step0 + tk];
            if (r < 48) {
                const int p  = r >> 4;
                const int vl = r & 15;
                const size_t v_off = ((static_cast<size_t>(node) * H + h) * P_HH + p) * DV + v_base + vl;
                const float vv = to_f32(v_tilde[v_off]);
                sh_v[tk][p][vl] = vv;
                if (v_tilde_cache != nullptr) {
                    v_tilde_cache[v_off] = from_f32<CommitKvT>(vv);
                }
            } else {
                const int vl = r - 48;
                sh_z[tk][vl] = to_f32(z_gate[(static_cast<size_t>(node) * H + h) * DV + v_base + vl]);
            }
        }

        if (tid < tb_cur * 4) {
            const int tk   = tid >> 2;
            const int c    = tid & 3;
            const int node = sh_dfs_order[step0 + tk];
            float val = 0.0f;
            if (c < P_HH) {
                val = sigmoid_f32(to_f32(b_raw[(static_cast<size_t>(node) * H + h) * P_HH + c]));
                sh_beta[tk][c] = val;
            } else {
                float gv = neg_exp_a * softplus_f32(to_f32(a_raw[static_cast<size_t>(node) * H + h]) + dt_b);
                if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
                val = expf(gv);
                sh_decay[tk] = val;
            }
            if (v_slice == 0 && beta_decay_cache != nullptr) {
                beta_decay_cache[(static_cast<size_t>(node) * H + h) * 4 + c] = val;
            }
        }
        __syncthreads();

        for (int tk = 0; tk < tb_cur; ++tk) {
            const int step      = step0 + tk;
            const int node      = sh_dfs_order[step];
            const int load_slot = static_cast<int>(sh_dfs_load[step]);
            if (load_slot >= 0) {
                const size_t fk_off = static_cast<size_t>(load_slot) * H * head_s_stride + row_s_off;
                s0 = *reinterpret_cast<const float4*>(S_fork_stack + fk_off + 0);
                s1 = *reinterpret_cast<const float4*>(S_fork_stack + fk_off + 64);
            }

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
                    g_gdp_tree_u_ws[(static_cast<size_t>(node) * H + h) * DV + v_row] =
                        ov * silu_f32(sh_z[tk][v_local]);
                }
            }

            const int save_slot = static_cast<int>(sh_dfs_save[step]);
            if (save_slot >= 0) {
                const size_t fk_off = static_cast<size_t>(save_slot) * H * head_s_stride + row_s_off;
                *reinterpret_cast<float4*>(S_fork_stack + fk_off + 0)  = s0;
                *reinterpret_cast<float4*>(S_fork_stack + fk_off + 64) = s1;
            }
        }
        if (step0 + TB_MAX < T_eff) __syncthreads();
    }

    nemo_pdl_trigger();
}

// Wave N5: Fused 1-Launch Non-Cluster Dv-Split Tree DFS (`N_SLICES = 4` -> 96 CTAs x 256 thr,
// `N_SLICES = 8` -> 192 CTAs x 128 thr filling ALL 170 SMs @ <=64 regs, ~9.8 KB SMEM, 0-ULP FP32!).
// Fuses gate-first per-head RMSNorm via deterministic last-slice atomic completion (eliminates 32x epilogue launches!).
template <typename QkvT, typename GateT, typename OutT, typename CommitKvT = float,
          int N_SLICES = 8, int TB_MAX = 4, int DK = 128, int DV = 64, int P_HH = 3>
static __global__ __launch_bounds__((N_SLICES == 8) ? 128 : 256, (N_SLICES == 8) ? 4 : 2)
void gdp_decode_fused_tree_dvsplit_nocluster_fused_kernel(
    const QkvT* __restrict__ q_tilde,
    const QkvT* __restrict__ k_tilde,
    const QkvT* __restrict__ v_tilde,
    const GateT* __restrict__ z_gate,
    const GateT* __restrict__ b_raw,
    const GateT* __restrict__ a_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    const float* __restrict__ S_in,
    float* __restrict__ S_fork_stack,
    CommitKvT* __restrict__ k_norm_cache,
    CommitKvT* __restrict__ v_tilde_cache,
    float* __restrict__ beta_decay_cache,
    const int32_t* __restrict__ d_dfs_order,
    const int8_t* __restrict__ d_dfs_load_slot,
    const int8_t* __restrict__ d_dfs_save_slot,
    const int32_t* __restrict__ d_tree_size,
    OutT* __restrict__ out,
    int T_cap, int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "Tree DFS fused requires Dk=128, Dv=64, P=3");
    static_assert(N_SLICES == 4 || N_SLICES == 8, "N_SLICES must be 4 or 8");
    constexpr int DV_SLICE = DV / N_SLICES; // 16 or 8
    constexpr int N_WARPS  = (N_SLICES == 8) ? 4 : 8;
    constexpr int BLOCK_T  = N_WARPS * 32;

    const int v_slice = static_cast<int>(blockIdx.x); // 0..N_SLICES-1
    const int h       = static_cast<int>(blockIdx.y); // 0..H-1
    if (h >= H || h >= kGdpTreeWsMaxH) {
        nemo_pdl_trigger();
        return;
    }
    const int v_base  = v_slice * DV_SLICE;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int v_local = tid >> 4;
    const int k_grp   = tid & 15;
    const int v_row   = v_base + v_local;

    const float neg_exp_a = -expf(__ldg(A_log + h));
    const float dt_b      = __ldg(dt_bias + h);
    constexpr float q_scale = 0.08838834764831845f;

    nemo_pdl_wait();

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;
    if (T_eff <= 0) {
        nemo_pdl_trigger();
        return;
    }

    __shared__ alignas(16) float   sh_q[TB_MAX][DK];
    __shared__ alignas(16) float   sh_k[TB_MAX][P_HH][DK];
    __shared__ alignas(16) float   sh_v[TB_MAX][P_HH][DV_SLICE];
    __shared__ alignas(16) float   sh_z[TB_MAX][DV_SLICE];
    __shared__ alignas(16) float   sh_beta[TB_MAX][P_HH];
    __shared__ alignas(16) float   sh_decay[TB_MAX];
    __shared__ alignas(16) float   sh_u[kTreeDFlashMaxNodes][DV_SLICE];
    __shared__ int                 sh_is_last;

    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const size_t head_s_stride = static_cast<size_t>(DV) * DK;
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;
    if (S_in != nullptr) {
        s0 = *reinterpret_cast<const float4*>(S_in + row_s_off + 0);
        s1 = *reinterpret_cast<const float4*>(S_in + row_s_off + 64);
    }

    for (int step0 = 0; step0 < T_eff; step0 += TB_MAX) {
        const int tb_cur = min(TB_MAX, T_eff - step0);

        for (int vec_id = warp; vec_id < tb_cur * 4; vec_id += N_WARPS) {
            const int tk   = vec_id >> 2;
            const int kind = vec_id & 3;
            const int node = __ldg(d_dfs_order + step0 + tk);
            const QkvT* src = (kind == 0)
                ? (q_tilde + (static_cast<size_t>(node) * H + h) * DK)
                : (k_tilde + ((static_cast<size_t>(node) * H + h) * P_HH + (kind - 1)) * DK);
            float x0, x1, x2, x3;
            if constexpr (std::is_same_v<QkvT, float>) {
                const float4 xv = *reinterpret_cast<const float4*>(src + lane * 4);
                x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
            } else {
                x0 = to_f32(src[lane * 4 + 0]); x1 = to_f32(src[lane * 4 + 1]);
                x2 = to_f32(src[lane * 4 + 2]); x3 = to_f32(src[lane * 4 + 3]);
            }
            float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss + 1e-6f) * ((kind == 0) ? q_scale : 1.0f);
            const float4 nv = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
            float* dst = (kind == 0) ? sh_q[tk] : sh_k[tk][kind - 1];
            *reinterpret_cast<float4*>(dst + lane * 4) = nv;

            if (kind != 0 && v_slice == 0 && k_norm_cache != nullptr) {
                CommitKvT* kc = k_norm_cache + ((static_cast<size_t>(node) * H + h) * P_HH + (kind - 1)) * DK + lane * 4;
                if constexpr (std::is_same_v<CommitKvT, float>) {
                    *reinterpret_cast<float4*>(kc) = nv;
                } else if constexpr (std::is_same_v<CommitKvT, __half>) {
                    uint2 raw;
                    auto* h2 = reinterpret_cast<__half2*>(&raw);
                    h2[0] = __floats2half2_rn(nv.x, nv.y);
                    h2[1] = __floats2half2_rn(nv.z, nv.w);
                    *reinterpret_cast<uint2*>(kc) = raw;
                } else {
                    wr_store4_bf16(reinterpret_cast<__nv_bfloat16*>(kc), nv.x, nv.y, nv.z, nv.w);
                }
            }
        }

        constexpr int VZ_STRIDE = 4 * DV_SLICE; // 32 or 64
        for (int idx = tid; idx < tb_cur * VZ_STRIDE; idx += BLOCK_T) {
            const int tk   = idx / VZ_STRIDE;
            const int r    = idx - tk * VZ_STRIDE;
            const int node = __ldg(d_dfs_order + step0 + tk);
            if (r < 3 * DV_SLICE) {
                const int p  = r / DV_SLICE;
                const int vl = r - p * DV_SLICE;
                const size_t v_off = ((static_cast<size_t>(node) * H + h) * P_HH + p) * DV + v_base + vl;
                const float vv = to_f32(v_tilde[v_off]);
                sh_v[tk][p][vl] = vv;
                if (v_tilde_cache != nullptr) v_tilde_cache[v_off] = from_f32<CommitKvT>(vv);
            } else {
                const int vl = r - 3 * DV_SLICE;
                sh_z[tk][vl] = to_f32(z_gate[(static_cast<size_t>(node) * H + h) * DV + v_base + vl]);
            }
        }

        if (tid < tb_cur * 4) {
            const int tk   = tid >> 2;
            const int c    = tid & 3;
            const int node = __ldg(d_dfs_order + step0 + tk);
            float val = 0.0f;
            if (c < P_HH) {
                val = sigmoid_f32(to_f32(b_raw[(static_cast<size_t>(node) * H + h) * P_HH + c]));
                sh_beta[tk][c] = val;
            } else {
                float gv = neg_exp_a * softplus_f32(to_f32(a_raw[static_cast<size_t>(node) * H + h]) + dt_b);
                if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
                val = expf(gv);
                sh_decay[tk] = val;
            }
            if (v_slice == 0 && beta_decay_cache != nullptr) {
                beta_decay_cache[(static_cast<size_t>(node) * H + h) * 4 + c] = val;
            }
        }
        __syncthreads();

        for (int tk = 0; tk < tb_cur; ++tk) {
            const int step      = step0 + tk;
            const int node      = __ldg(d_dfs_order + step);
            const int load_slot = static_cast<int>(__ldg(d_dfs_load_slot + step));
            if (load_slot >= 0) {
                const size_t fk_off = static_cast<size_t>(load_slot) * H * head_s_stride + row_s_off;
                s0 = *reinterpret_cast<const float4*>(S_fork_stack + fk_off + 0);
                s1 = *reinterpret_cast<const float4*>(S_fork_stack + fk_off + 64);
            }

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
                    sh_u[node][v_local] = ov * silu_f32(sh_z[tk][v_local]);
                }
            }

            const int save_slot = static_cast<int>(__ldg(d_dfs_save_slot + step));
            if (save_slot >= 0) {
                const size_t fk_off = static_cast<size_t>(save_slot) * H * head_s_stride + row_s_off;
                *reinterpret_cast<float4*>(S_fork_stack + fk_off + 0)  = s0;
                *reinterpret_cast<float4*>(S_fork_stack + fk_off + 64) = s1;
            }
        }
        if (step0 + TB_MAX < T_eff) __syncthreads();
    }
    __syncthreads();

    // Fused deterministic per-head RMSNorm across all `N_SLICES` slices (ZERO 2nd launch!)
    constexpr int NODES_PER_ITER = BLOCK_T / DV_SLICE; // 16
    for (int t_base = 0; t_base < T_eff; t_base += NODES_PER_ITER) {
        const int u  = t_base + ((N_SLICES == 8) ? (tid >> 3) : (tid >> 4));
        const int vl = tid & (DV_SLICE - 1);
        const float uv = (u < T_eff) ? sh_u[u][vl] : 0.0f;
        float ss = uv * uv;
        #pragma unroll
        for (int o = (DV_SLICE >> 1); o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (u < T_eff) {
            g_gdp_tree_u_ws[(static_cast<size_t>(u) * H + h) * DV + v_base + vl] = uv;
            if (vl == 0) g_gdp_tree_ssq_ws[h][v_slice][u] = ss;
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&g_gdp_tree_done_ws[h], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(N_SLICES - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (sh_is_last) {
        if (tid == 0) g_gdp_tree_done_ws[h] = 0u;
        for (int u = warp; u < T_eff; u += N_WARPS) {
            float tot_ssq = __ldcg(&g_gdp_tree_ssq_ws[h][0][u]) + __ldcg(&g_gdp_tree_ssq_ws[h][1][u])
                          + __ldcg(&g_gdp_tree_ssq_ws[h][2][u]) + __ldcg(&g_gdp_tree_ssq_ws[h][3][u]);
            if constexpr (N_SLICES == 8) {
                tot_ssq += __ldcg(&g_gdp_tree_ssq_ws[h][4][u]) + __ldcg(&g_gdp_tree_ssq_ws[h][5][u])
                         + __ldcg(&g_gdp_tree_ssq_ws[h][6][u]) + __ldcg(&g_gdp_tree_ssq_ws[h][7][u]);
            }
            const float inv_rms = rsqrtf(tot_ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
            const size_t base = (static_cast<size_t>(u) * H + h) * DV;
            const float u0 = __ldcg(&g_gdp_tree_u_ws[base + lane]);
            const float u1 = __ldcg(&g_gdp_tree_u_ws[base + lane + 32]);
            const float ow0 = __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane);
            const float ow1 = __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane + 32);
            out[base + lane]      = from_f32<OutT>(u0 * inv_rms * ow0);
            out[base + lane + 32] = from_f32<OutT>(u1 * inv_rms * ow1);
        }
    }
    nemo_pdl_trigger();
}

template <typename OutT, int DV = 64>
static __global__ __launch_bounds__(256)
void gdp_tree_rmsnorm_epilogue_kernel(
    const float* __restrict__ o_norm_w,      // [H, DV]
    const int32_t* __restrict__ d_tree_size, // optional [1]
    OutT* __restrict__ out,                  // [T_cap, H, DV]
    int T_cap, int H, float rms_norm_eps
) {
    // 1 warp per (node, head): 8 warps/CTA -> total (T_cap * H + 7) / 8 CTAs, 0B SMEM, PDL!
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pair = static_cast<int>(blockIdx.x) * 8 + warp;

    nemo_pdl_wait();

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;
    if (pair >= T_eff * H) {
        nemo_pdl_trigger();
        return;
    }

    const int u = pair / H;
    const int h = pair - u * H;
    const size_t base = (static_cast<size_t>(u) * H + h) * DV;
    const float u0 = g_gdp_tree_u_ws[base + lane];
    const float u1 = g_gdp_tree_u_ws[base + lane + 32];
    float ssq = fmaf(u0, u0, u1 * u1);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
    const float inv_rms = rsqrtf(ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
    const float ow0 = __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane);
    const float ow1 = __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane + 32);
    out[base + lane]      = from_f32<OutT>(u0 * inv_rms * ow0);
    out[base + lane + 32] = from_f32<OutT>(u1 * inv_rms * ow1);
    nemo_pdl_trigger();
}

template <typename QkvT = float, typename GateT = __half, typename OutT = __half, typename CommitKvT = float>
inline void gdp_decode_fused_tree(
    const QkvT* q_tilde, const QkvT* k_tilde, const QkvT* v_tilde,
    const GateT* z_gate, const GateT* b_raw, const GateT* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in, float* S_fork_stack,
    CommitKvT* k_norm_cache, CommitKvT* v_tilde_cache, float* beta_decay_cache,
    const int32_t* d_dfs_order, const int8_t* d_dfs_load_slot, const int8_t* d_dfs_save_slot,
    const int32_t* d_tree_size,
    OutT* out,
    int T_cap, int H = 24,
    float rms_norm_eps = 1e-5f,
    bool has_decay_lower_bound = false,
    float decay_lower_bound = 0.0f,
    cudaStream_t stream = nullptr,
    bool use_cluster = false // paired cold-L2 graph winner: 604.4 us vs 617.1 us cluster (-12.7 us, 1.11x vs linear)
) {
    if (T_cap <= 0 || H <= 0) return;
    if (use_cluster) {
        dim3 grid(4, H);
        if (T_cap <= 16) {
            nemo_launch_pdl(
                grid, dim3(256), 0, stream,
                gdp_decode_fused_tree_dvsplit_cluster_kernel<QkvT, GateT, OutT, CommitKvT, 16, 4, 128, 64, 3>,
                q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
                A_log, dt_bias, o_norm_w, S_in, S_fork_stack,
                k_norm_cache, v_tilde_cache, beta_decay_cache,
                d_dfs_order, d_dfs_load_slot, d_dfs_save_slot, d_tree_size,
                out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
        } else {
            nemo_launch_pdl(
                grid, dim3(256), 0, stream,
                gdp_decode_fused_tree_dvsplit_cluster_kernel<QkvT, GateT, OutT, CommitKvT, 32, 4, 128, 64, 3>,
                q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
                A_log, dt_bias, o_norm_w, S_in, S_fork_stack,
                k_norm_cache, v_tilde_cache, beta_decay_cache,
                d_dfs_order, d_dfs_load_slot, d_dfs_save_slot, d_tree_size,
                out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
        }
    } else if (H <= kGdpTreeWsMaxH) {
        // Wave N5 silicon winner: 1-launch fused 4-slice non-cluster DFS + PDL (eliminates 32x epilogue launches,
        // 0-ULP FP32, 0B spills, 280.7 us @ B=8 & 477.4 us @ B=16)!
        dim3 grid(4, H);
        nemo_launch_pdl(
            grid, dim3(256), 0, stream,
            gdp_decode_fused_tree_dvsplit_nocluster_fused_kernel<QkvT, GateT, OutT, CommitKvT, 4, 4, 128, 64, 3>,
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, S_in, S_fork_stack,
            k_norm_cache, v_tilde_cache, beta_decay_cache,
            d_dfs_order, d_dfs_load_slot, d_dfs_save_slot, d_tree_size,
            out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
    } else {
        dim3 grid(4, H);
        nemo_launch_pdl(
            grid, dim3(256), 0, stream,
            gdp_decode_fused_tree_dvsplit_nocluster_kernel<QkvT, GateT, CommitKvT, 4, 128, 64, 3>,
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, S_in, S_fork_stack,
            k_norm_cache, v_tilde_cache, beta_decay_cache,
            d_dfs_order, d_dfs_load_slot, d_dfs_save_slot, d_tree_size,
            T_cap, H, has_decay_lower_bound, decay_lower_bound);
        const int ep_blocks = (T_cap * H + 7) / 8;
        nemo_launch_pdl(
            dim3(ep_blocks), dim3(256), 0, stream,
            gdp_tree_rmsnorm_epilogue_kernel<OutT, 64>,
            o_norm_w, d_tree_size, out, T_cap, H, rms_norm_eps);
    }
}

template <typename TreePlanT, typename QkvT = float, typename GateT = __half, typename OutT = __half, typename CommitKvT = float>
inline void gdp_decode_fused_tree_plan(
    const QkvT* q_tilde, const QkvT* k_tilde, const QkvT* v_tilde,
    const GateT* z_gate, const GateT* b_raw, const GateT* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in, float* S_fork_stack,
    CommitKvT* k_norm_cache, CommitKvT* v_tilde_cache, float* beta_decay_cache,
    const TreePlanT* d_plan,
    OutT* out,
    int T_cap, int H = 24,
    float rms_norm_eps = 1e-5f,
    bool has_decay_lower_bound = false,
    float decay_lower_bound = 0.0f,
    cudaStream_t stream = nullptr,
    bool use_cluster = false
) {
    // Wave N5: When `S_fork_stack != nullptr`, dispatch 1-launch fused 4-slice non-cluster DFS (0-ULP FP32,
    // verified fastest winner on RTX 5090: 280.7 us B=8 / 477.4 us B=16!). When `S_fork_stack == nullptr`
    // and `T_cap <= 16`, automatically use 2-term BF16-TC Read-Only Tree-WY (ZERO S_fork_stack required!).
    if (S_fork_stack == nullptr && d_plan != nullptr && T_cap <= 16 && H <= kGdpTreeWsMaxH) {
        gdp_decode_fused_tree_wy<QkvT, GateT, OutT, CommitKvT>(
            q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
            A_log, dt_bias, o_norm_w, S_in,
            k_norm_cache, v_tilde_cache, beta_decay_cache,
            tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, parent_idx)),
            tree_plan_field_ptr<uint32_t>(d_plan, offsetof(TreePlanT, ancestor_mask)),
            tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
            out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound, stream, use_cluster);
        return;
    }
    gdp_decode_fused_tree<QkvT, GateT, OutT, CommitKvT>(
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
        A_log, dt_bias, o_norm_w, S_in, S_fork_stack,
        k_norm_cache, v_tilde_cache, beta_decay_cache,
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, dfs_order)),
        tree_plan_field_ptr<int8_t>(d_plan, offsetof(TreePlanT, dfs_load_slot)),
        tree_plan_field_ptr<int8_t>(d_plan, offsetof(TreePlanT, dfs_save_slot)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        out, T_cap, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound, stream, use_cluster);
}

// ----------------------------------------------------------------------------
// 6c) One-Shot Post-Verify All-Layers Winning-Path Commit (`gdp_commit_tree_path_all_layers`)
//     - Grid: `dim3(4, H, n_gdp_layers)` = `3,072` CTAs for `32L x 24H` -> 100% GPU occupancy in ~35-55 us!
//     - Replays ONLY `d_win_path[0..nc-1]` in exact FP32 (0-ULP match with `gdp_decode_fused_tree`!)
//       AND advances `conv_live_ptrs[g]` (`[3, d_tot]`) across all `d_tot` channels in the SAME launch!
//     - Static SMEM: 1.9 KiB (<< 48 KiB), 0B spills, 100% CUDA-Graph safe, PDL!
// ----------------------------------------------------------------------------
template <typename CommitKvT = float, typename StateT = __nv_bfloat16, int DK = 128, int DV = 64, int P_HH = 3>
static __global__ __launch_bounds__(256, 2)
void gdp_commit_tree_path_all_layers_kernel(
    float* const* __restrict__ S_live_ptrs,           // [n_gdp_layers] -> each [H, DV, DK] FP32
    StateT* const* __restrict__ conv_live_ptrs,       // optional [n_gdp_layers] -> each [3, d_tot]
    const CommitKvT* __restrict__ k_norm_all,         // [n_gdp_layers, T_cap, H, P_HH, DK]
    const CommitKvT* __restrict__ v_tilde_all,        // [n_gdp_layers, T_cap, H, P_HH, DV]
    const float* __restrict__ beta_decay_all,         // [n_gdp_layers, T_cap, H, 4]
    const StateT* __restrict__ conv_in_all,           // optional [n_gdp_layers, T_cap, d_tot]
    const int32_t* __restrict__ d_win_path,           // [nc] winning topological node indices
    const int32_t* __restrict__ d_n_commit,           // optional [1] device commit count (nullptr -> host_n_commit)
    int n_gdp_layers, int T_cap, int H, int d_tot, int host_n_commit
) {
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "gdp_commit_tree_path_all_layers_kernel requires Dk=128, Dv=64, P=3");
    constexpr int DV_SLICE = 16;

    const int v_slice = static_cast<int>(blockIdx.x); // 0..3
    const int h       = static_cast<int>(blockIdx.y); // 0..H-1
    const int g       = static_cast<int>(blockIdx.z); // 0..n_gdp_layers-1
    if (h >= H || g >= n_gdp_layers) return;

    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int v_local = tid >> 4;                      // 0..15
    const int k_grp   = tid & 15;                      // 0..15
    const int v_base  = v_slice * DV_SLICE;
    const int v_row   = v_base + v_local;

    nemo_pdl_wait();

    int nc = (d_n_commit != nullptr) ? __ldg(d_n_commit) : host_n_commit;
    if (nc > kTreeDFlashMaxNodes) nc = kTreeDFlashMaxNodes;
    if (nc <= 0) {
        nemo_pdl_trigger();
        return;
    }

    __shared__ alignas(16) float   sh_k[P_HH][DK];      // 1,536 B
    __shared__ alignas(16) float   sh_v[P_HH][DV_SLICE];//   192 B
    __shared__ alignas(16) float   sh_bd[4];            //    16 B
    __shared__ alignas(16) int32_t sh_win[kTreeDFlashMaxNodes]; // 128 B

    if (tid < nc) {
        sh_win[tid] = __ldg(d_win_path + tid);
    }

    float* S_live = S_live_ptrs[g];
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;
    float4 s0 = *reinterpret_cast<const float4*>(S_live + row_s_off + 0);
    float4 s1 = *reinterpret_cast<const float4*>(S_live + row_s_off + 64);

    const size_t k_layer_stride  = static_cast<size_t>(T_cap) * H * P_HH * DK;
    const size_t v_layer_stride  = static_cast<size_t>(T_cap) * H * P_HH * DV;
    const size_t bd_layer_stride = static_cast<size_t>(T_cap) * H * 4;

    const CommitKvT* k_g  = k_norm_all + static_cast<size_t>(g) * k_layer_stride;
    const CommitKvT* v_g  = v_tilde_all + static_cast<size_t>(g) * v_layer_stride;
    const float*     bd_g = beta_decay_all + static_cast<size_t>(g) * bd_layer_stride;
    __syncthreads();

    for (int step = 0; step < nc; ++step) {
        const int node = sh_win[step];

        // Vectorized load of k_norm[node, h, 0..2, 0..127] (96 x 4 = 384 elems in 1 wave!)
        const CommitKvT* kn_base = k_g + (static_cast<size_t>(node) * H + h) * P_HH * DK;
        if (tid < (P_HH * DK) / 4) {
            const int p   = tid >> 5;       // 0..2
            const int c0  = (tid & 31) * 4; // 0, 4, ..., 124
            if constexpr (std::is_same_v<CommitKvT, float>) {
                *reinterpret_cast<float4*>(&sh_k[p][c0]) = __ldg(reinterpret_cast<const float4*>(kn_base + tid * 4));
            } else if constexpr (std::is_same_v<CommitKvT, __half>) {
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kn_base + tid * 4));
                const auto* h2  = reinterpret_cast<const __half2*>(&raw);
                const float2 f0 = __half22float2(h2[0]);
                const float2 f1 = __half22float2(h2[1]);
                *reinterpret_cast<float4*>(&sh_k[p][c0]) = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kn_base + tid * 4));
                const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 f0 = __bfloat1622float2(b2[0]);
                const float2 f1 = __bfloat1622float2(b2[1]);
                *reinterpret_cast<float4*>(&sh_k[p][c0]) = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
        }
        // Load v_tilde[node, h, 0..2, v_base..v_base+15] (48 elems)
        if (tid < P_HH * DV_SLICE) {
            const int p  = tid >> 4;
            const int vl = tid & 15;
            sh_v[p][vl] = to_f32(__ldg(v_g + ((static_cast<size_t>(node) * H + h) * P_HH + p) * DV + v_base + vl));
        }
        if (tid < 4) {
            sh_bd[tid] = __ldg(bd_g + (static_cast<size_t>(node) * H + h) * 4 + tid);
        }
        __syncthreads();

        const float decay = sh_bd[3];
        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;

        #pragma unroll
        for (int p = 0; p < P_HH; ++p) {
            const float* kp = sh_k[p] + k_grp * 4;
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

            const float delta = (sh_v[p][v_local] - pred) * sh_bd[p];
            s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
            s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
            s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
            s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
        }
        if (step + 1 < nc) __syncthreads();
    }

    *reinterpret_cast<float4*>(S_live + row_s_off + 0)  = s0;
    *reinterpret_cast<float4*>(S_live + row_s_off + 64) = s1;

    // Fused O(1) `conv_live` update partitioned uniquely across all `4 * H * 256` threads of layer `g`!
    if (conv_live_ptrs != nullptr && conv_in_all != nullptr && d_tot > 0) {
        StateT* conv_live = conv_live_ptrs[g];
        if (conv_live != nullptr) {
            const StateT* conv_in_g = conv_in_all + static_cast<size_t>(g) * T_cap * d_tot;
            const int layer_tid    = (h * 4 + v_slice) * 256 + tid;
            const int layer_stride = H * 4 * 256;
            const int w_last1 = sh_win[nc - 1];
            const int w_last2 = (nc >= 2) ? sh_win[nc - 2] : 0;
            const int w_last3 = (nc >= 3) ? sh_win[nc - 3] : 0;
            for (int c = layer_tid; c < d_tot; c += layer_stride) {
                StateT ns0, ns1, ns2;
                if (nc >= 3) {
                    ns0 = __ldg(conv_in_g + static_cast<size_t>(w_last3) * d_tot + c);
                    ns1 = __ldg(conv_in_g + static_cast<size_t>(w_last2) * d_tot + c);
                    ns2 = __ldg(conv_in_g + static_cast<size_t>(w_last1) * d_tot + c);
                } else if (nc == 2) {
                    ns0 = conv_live[static_cast<size_t>(2) * d_tot + c];
                    ns1 = __ldg(conv_in_g + static_cast<size_t>(w_last2) * d_tot + c);
                    ns2 = __ldg(conv_in_g + static_cast<size_t>(w_last1) * d_tot + c);
                } else {
                    ns0 = conv_live[static_cast<size_t>(1) * d_tot + c];
                    ns1 = conv_live[static_cast<size_t>(2) * d_tot + c];
                    ns2 = __ldg(conv_in_g + static_cast<size_t>(w_last1) * d_tot + c);
                }
                conv_live[static_cast<size_t>(0) * d_tot + c] = ns0;
                conv_live[static_cast<size_t>(1) * d_tot + c] = ns1;
                conv_live[static_cast<size_t>(2) * d_tot + c] = ns2;
            }
        }
    }

    nemo_pdl_trigger();
}

template <typename CommitKvT = float, typename StateT = __nv_bfloat16>
inline void gdp_commit_tree_path_all_layers(
    float* const* S_live_ptrs,
    StateT* const* conv_live_ptrs,
    const CommitKvT* k_norm_all,
    const CommitKvT* v_tilde_all,
    const float* beta_decay_all,
    const StateT* conv_in_all,
    const int32_t* d_win_path,
    const int32_t* d_n_commit,
    int n_gdp_layers, int T_cap, int H = 24, int d_tot = 16896,
    int host_n_commit = 0,
    cudaStream_t stream = nullptr
) {
    if (n_gdp_layers <= 0 || H <= 0 || T_cap <= 0) return;
    dim3 grid(4, H, n_gdp_layers);
    nemo_launch_pdl(
        grid, dim3(256), 0, stream,
        gdp_commit_tree_path_all_layers_kernel<CommitKvT, StateT, 128, 64, 3>,
        S_live_ptrs, conv_live_ptrs,
        k_norm_all, v_tilde_all, beta_decay_all, conv_in_all,
        d_win_path, d_n_commit,
        n_gdp_layers, T_cap, H, d_tot, host_n_commit);
}

template <typename CommitKvT = float, typename StateT = __nv_bfloat16>
inline void gdp_commit_tree_path_all_layers(
    float* const* S_live_ptrs,
    StateT* const* conv_live_ptrs,
    const GdpTreeCommitCache<CommitKvT, StateT>& cache,
    const int32_t* d_win_path,
    const int32_t* d_n_commit,
    int host_n_commit = 0,
    cudaStream_t stream = nullptr
) {
    gdp_commit_tree_path_all_layers<CommitKvT, StateT>(
        S_live_ptrs, conv_live_ptrs,
        cache.k_norm_all, cache.v_tilde_all, cache.beta_decay_all, cache.conv_in_all,
        d_win_path, d_n_commit,
        cache.n_layers, cache.T_cap, cache.H, cache.d_tot, host_n_commit, stream);
}

// ----------------------------------------------------------------------------
// 6d) Tree-Causal FP8 Tensor-Core DSA Lightning Indexer Scorer (`dsa_indexer_score_fp8_tree`)
//     - Scores prefix slots `0..anchor_pos-1` normally and tree slots `anchor_pos + j` (`j in 0..T_eff-1`)
//       ONLY when `((ancestor_mask[t] >> j) & 1u) != 0u`, else writes `-INFINITY` (`0xFF800000u`)!
//     - Short-context tile bypass: exits immediately when `max_{t in tile}(anchor_pos + depth[t] + 1) <= topk_bypass`!
//     - Static SMEM: 28.7 KB (`BQ=32, BK=64`) / 21.4 KB (`BQ=4, BK=128`) <= 48 KB, 0B spills!
// ----------------------------------------------------------------------------
template <int BQ, int BK, typename QIdxT, typename WIdxT>
static __global__ __launch_bounds__(256)
void dsa_indexer_score_fp8_tc_tree_kernel(
    const QIdxT* __restrict__ q_idx,                // [T_cap, 4, 128]
    const WIdxT* __restrict__ w_idx,                // [T_cap, 4]
    const uint8_t* __restrict__ K_idx_pages_fp8,    // [num_pages, 512, 128] FP8 E4M3
    const uint8_t* __restrict__ K_idx_scales_ue8m0, // [num_pages, 512] UE8M0
    const int32_t* __restrict__ page_table,         // [max_pages]
    const int32_t* __restrict__ d_anchor_pos,       // [1] prefix boundary P
    const int32_t* __restrict__ d_tree_depth,       // [T_cap] depth[t]
    const uint32_t* __restrict__ d_ancestor_mask,   // [T_cap] ancestor_mask[t]
    const int32_t* __restrict__ d_tree_size,        // optional [1] device tree size
    float* __restrict__ scores,                     // [T_cap, score_stride] FP32
    int T_cap, int max_ctx, int score_stride, int topk_bypass,
    float weight_scale
) {
    static_assert((BQ == 32 && BK == 64) || (BQ == 4 && BK == 128), "Unsupported DSA FP8 TC tree tile config");
    constexpr int HI     = 4;
    constexpr int DI     = 128;
    constexpr int DI_PAD = 144;
    constexpr int Q_ROWS = BQ * HI;

    const int q_beg = static_cast<int>(blockIdx.y) * BQ;
    if (q_beg >= T_cap) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    const int g    = lane >> 2;                     // 0..7
    const int tr   = lane & 3;                      // 0..3

    // Wave N5: ZERO-BARRIER uniform early exit for short context (`P + T_eff <= topk_bypass` or `k_start >= k_limit`)!
    const int P_val = __ldg(d_anchor_pos);
    int T_eff_u = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff_u > T_cap) T_eff_u = T_cap;
    if (T_eff_u > kTreeDFlashMaxNodes) T_eff_u = kTreeDFlashMaxNodes;
    if (T_eff_u <= 0 || q_beg >= T_eff_u) {
        nemo_pdl_trigger();
        return;
    }
    if (topk_bypass > 0 && (P_val + T_eff_u) <= topk_bypass) {
        nemo_pdl_trigger();
        return;
    }
    int k_limit_u = P_val + T_eff_u;
    if (max_ctx > 0 && k_limit_u > max_ctx) k_limit_u = max_ctx;
    if (k_limit_u > score_stride) k_limit_u = score_stride;
    const int k_start = static_cast<int>(blockIdx.x) * BK;
    if (k_start >= k_limit_u) {
        nemo_pdl_trigger();
        return;
    }

    __shared__ alignas(16) uint8_t  sh_q_fp8[Q_ROWS][DI_PAD];
    __shared__ alignas(16) uint8_t  sh_k_fp8[BK][DI_PAD];
    __shared__ alignas(16) float    sh_eff_w[Q_ROWS];
    __shared__ alignas(16) float    sh_k_scale[BK];
    __shared__ alignas(16) uint32_t sh_anc_mask[BQ];
    __shared__ alignas(16) int32_t  sh_tile_max_valid;

    if (warp == 0) {
        int32_t vlen = 0;
        if (lane < BQ) {
            const int t = q_beg + lane;
            if (t < T_eff_u) {
                sh_anc_mask[lane] = __ldg(d_ancestor_mask + t);
                vlen = P_val + __ldg(d_tree_depth + t) + 1;
            } else {
                sh_anc_mask[lane] = 0u;
                vlen = 0;
            }
        }
        int32_t mx = vlen;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) {
            sh_tile_max_valid = mx;
        }
    }
    __syncthreads();

    const int P = P_val;
    const int T_eff = T_eff_u;
    const int tile_max_valid = sh_tile_max_valid;
    if (tile_max_valid <= 0 || (topk_bypass > 0 && tile_max_valid <= topk_bypass)) {
        nemo_pdl_trigger();
        return;
    }

    const int k_limit = k_limit_u;

    for (int row = warp; row < Q_ROWS; row += 8) {
        const int t_local = row >> 2;
        const int hi      = row & 3;
        const int t       = q_beg + t_local;
        if (t < T_eff) {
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

    const int warp_m       = (BQ == 4) ? 0 : warp;
    const int m0           = warp_m * 16;
    const float ew_lo      = sh_eff_w[m0 + g];
    const float ew_hi      = sh_eff_w[m0 + g + 8];
    const int ql_lo        = warp_m * 4 + (g >> 2);
    const int ql_hi        = warp_m * 4 + 2 + (g >> 2);
    const int t_lo         = q_beg + ql_lo;
    const int t_hi         = q_beg + ql_hi;
    const uint32_t mask_lo = sh_anc_mask[ql_lo];
    const uint32_t mask_hi = sh_anc_mask[ql_hi];
    const int step_k       = static_cast<int>(gridDim.x) * BK;

    for (int k_beg = k_start; k_beg < k_limit; k_beg += step_k) {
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
                // Pure-prefix fast path: all 32 keys in [k_beg + n_sub, k_beg + n_sub + 31] are < P!
                const bool pure_prefix    = (k_beg + n_sub + 32 <= P) && (k_beg + n_sub + 32 <= k_limit);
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
                        const int s1  = s0 + 1;
                        const float ks0 = sh_k_scale[kj0];
                        const float ks1 = sh_k_scale[kj0 + 1];
                        if (t_lo < T_eff) {
                            float* row_lo = scores + static_cast<size_t>(t_lo) * score_stride;
                            if (pure_prefix && aligned_stride) {
                                *reinterpret_cast<float2*>(row_lo + s0) = make_float2(v0 * ks0, v1 * ks1);
                            } else {
                                if (s0 < k_limit) {
                                    row_lo[s0] = dsa_tree_slot_visible(s0, P, mask_lo)
                                        ? (v0 * ks0) : __uint_as_float(0xFF800000u);
                                }
                                if (s1 < k_limit) {
                                    row_lo[s1] = dsa_tree_slot_visible(s1, P, mask_lo)
                                        ? (v1 * ks1) : __uint_as_float(0xFF800000u);
                                }
                            }
                        }
                        if (t_hi < T_eff) {
                            float* row_hi = scores + static_cast<size_t>(t_hi) * score_stride;
                            if (pure_prefix && aligned_stride) {
                                *reinterpret_cast<float2*>(row_hi + s0) = make_float2(v2 * ks0, v3 * ks1);
                            } else {
                                if (s0 < k_limit) {
                                    row_hi[s0] = dsa_tree_slot_visible(s0, P, mask_hi)
                                        ? (v2 * ks0) : __uint_as_float(0xFF800000u);
                                }
                                if (s1 < k_limit) {
                                    row_hi[s1] = dsa_tree_slot_visible(s1, P, mask_hi)
                                        ? (v3 * ks1) : __uint_as_float(0xFF800000u);
                                }
                            }
                        }
                    }
                }
            }
        } else {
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
                    if (t_lo < T_eff) {
                        float* row_lo = scores + static_cast<size_t>(t_lo) * score_stride;
                        if (s0 < k_limit) {
                            row_lo[s0] = dsa_tree_slot_visible(s0, P, mask_lo)
                                ? (v0 * ks0) : __uint_as_float(0xFF800000u);
                        }
                        if (s1 < k_limit) {
                            row_lo[s1] = dsa_tree_slot_visible(s1, P, mask_lo)
                                ? (v1 * ks1) : __uint_as_float(0xFF800000u);
                        }
                    }
                    if (t_hi < T_eff) {
                        float* row_hi = scores + static_cast<size_t>(t_hi) * score_stride;
                        if (s0 < k_limit) {
                            row_hi[s0] = dsa_tree_slot_visible(s0, P, mask_hi)
                                ? (v2 * ks0) : __uint_as_float(0xFF800000u);
                        }
                        if (s1 < k_limit) {
                            row_hi[s1] = dsa_tree_slot_visible(s1, P, mask_hi)
                                ? (v3 * ks1) : __uint_as_float(0xFF800000u);
                        }
                    }
                }
            }
        }
        if (k_beg + step_k < k_limit) __syncthreads();
    }
    nemo_pdl_trigger();
}

template <typename QIdxT = __half, typename WIdxT = __half>
inline void dsa_indexer_score_fp8_tree(
    const QIdxT* q_idx, const WIdxT* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table,
    const int32_t* d_anchor_pos, const int32_t* d_tree_depth, const uint32_t* d_ancestor_mask,
    const int32_t* d_tree_size,
    float* scores,
    int T_cap, int max_ctx, int score_stride, int topk_bypass = 2048,
    float weight_scale = 0.04419417382415922f,
    cudaStream_t stream = nullptr
) {
    if (T_cap <= 0 || max_ctx <= 0) return;
    if (T_cap <= 8) {
        const int q_blocks = (T_cap + 3) / 4;
        const int k_tiles  = (max_ctx + 127) / 128;
        const int k_blocks = (k_tiles < 170) ? ((k_tiles > 0) ? k_tiles : 1) : 170;
        nemo_launch_pdl(
            dim3(k_blocks, q_blocks), dim3(256), 0, stream,
            dsa_indexer_score_fp8_tc_tree_kernel<4, 128, QIdxT, WIdxT>,
            q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table,
            d_anchor_pos, d_tree_depth, d_ancestor_mask, d_tree_size,
            scores, T_cap, max_ctx, score_stride, topk_bypass, weight_scale);
    } else {
        const int q_blocks = (T_cap + 31) / 32;
        const int k_tiles  = (max_ctx + 63) / 64;
        int k_blocks = (680 + q_blocks - 1) / q_blocks;
        if (k_blocks < 8)   k_blocks = 8;
        if (k_blocks > 170) k_blocks = 170;
        if (k_blocks > k_tiles) k_blocks = k_tiles;
        if (k_blocks < 1) k_blocks = 1;
        nemo_launch_pdl(
            dim3(k_blocks, q_blocks), dim3(256), 0, stream,
            dsa_indexer_score_fp8_tc_tree_kernel<32, 64, QIdxT, WIdxT>,
            q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table,
            d_anchor_pos, d_tree_depth, d_ancestor_mask, d_tree_size,
            scores, T_cap, max_ctx, score_stride, topk_bypass, weight_scale);
    }
}

template <typename TreePlanT, typename QIdxT = __half, typename WIdxT = __half>
inline void dsa_indexer_score_fp8_tree_plan(
    const QIdxT* q_idx, const WIdxT* w_idx,
    const uint8_t* K_idx_pages_fp8, const uint8_t* K_idx_scales_ue8m0,
    const int32_t* page_table,
    const TreePlanT* d_plan,
    float* scores,
    int T_cap, int max_ctx, int score_stride, int topk_bypass = 2048,
    float weight_scale = 0.04419417382415922f,
    cudaStream_t stream = nullptr
) {
    dsa_indexer_score_fp8_tree<QIdxT, WIdxT>(
        q_idx, w_idx, K_idx_pages_fp8, K_idx_scales_ue8m0, page_table,
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, kv_slot)), // kv_slot[0] == anchor_pos
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, depth)),
        tree_plan_field_ptr<uint32_t>(d_plan, offsetof(TreePlanT, ancestor_mask)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        scores, T_cap, max_ctx, score_stride, topk_bypass, weight_scale, stream);
}

// ----------------------------------------------------------------------------
// 6e) Tree-Aware Multi-CTA Radix Top-K (`dsa_topk_select_tree`)
//     - Short-context bypass (`valid_len = anchor_pos + depth[t] + 1 <= topk`):
//       When `emit_short_identity == true`, emits exact `0..anchor_pos-1` + `anchor_pos + ancestors(t)` + `-1`
//       with ZERO non-ancestor leakage! When `false`, exits immediately (for `nope_mqa_decode_tree` dense path).
//     - Sparse mode (`valid_len > topk`): scans `0..anchor_pos + T_eff - 1` enforcing `-INFINITY` (`0x007FFFFFu`)
//       on non-ancestors `s >= anchor_pos`, selecting exact deterministic ascending-sorted Top-K indices!
//     - Reuses `g_dsa_topk_multi_ws` (zero extra VRAM, 16.5 KB / 20.6 KB static SMEM, 0B spills, PDL!).
// ----------------------------------------------------------------------------
static __global__ __launch_bounds__(256)
void dsa_topk_multi_pass1_tree_kernel(
    const float* __restrict__ scores,             // [T_cap, score_stride]
    const int32_t* __restrict__ d_anchor_pos,     // [1]
    const int32_t* __restrict__ d_tree_depth,     // [T_cap]
    const uint32_t* __restrict__ d_ancestor_mask, // [T_cap]
    const int32_t* __restrict__ d_tree_size,      // optional [1]
    int32_t* __restrict__ topk_indices,           // [T_cap, topk]
    int T_cap, int score_stride, int topk, int G, int emit_short_identity
) {
    const int b = static_cast<int>(blockIdx.x); // 0..G-1
    const int t = static_cast<int>(blockIdx.y); // 0..T_cap-1
    if (t >= T_cap || b >= G) {
        nemo_pdl_trigger();
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;
    if (t >= T_eff) {
        nemo_pdl_trigger();
        return;
    }

    const int P = __ldg(d_anchor_pos);
    const int dep = __ldg(d_tree_depth + t);
    const uint32_t anc_mask = __ldg(d_ancestor_mask + t);
    const int valid_len = P + dep + 1;
    const int scan_len  = min(score_stride, P + T_eff);

    if (valid_len <= topk) {
        if (emit_short_identity != 0 && b == 0) {
            int32_t* out_row = topk_indices + static_cast<size_t>(t) * topk;
            for (int i = tid; i < topk; i += 256) {
                int32_t val = -1;
                if (i < P) {
                    val = i;
                } else if (i < valid_len) {
                    const int j = nth_set_bit_u32(anc_mask, i - P);
                    val = (j >= 0 && (P + j) < scan_len) ? (P + j) : -1;
                }
                out_row[i] = val;
            }
        }
        nemo_pdl_trigger();
        return;
    }

    __shared__ uint32_t sh_hist[4096]; // 16,384 B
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
    nemo_pdl_wait();
    __syncthreads();

    const float* srow = scores + static_cast<size_t>(t) * score_stride;
    const int chunk   = (((scan_len + G - 1) / G) + 3) & ~3;
    const int s_beg   = b * chunk;
    const int s_end   = min(scan_len, s_beg + chunk);

    if (s_beg < s_end) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(srow + s_beg) & 15u) == 0u);
        const int prefix_end = min(s_end, P);
        const int pref_len   = max(0, prefix_end - s_beg);
        const int n4         = aligned16 ? (pref_len >> 2) : 0;
        if (n4 > 0) {
            for (int s4 = tid; s4 < n4; s4 += 256) {
                const float4 v = *reinterpret_cast<const float4*>(srow + s_beg + s4 * 4);
                atomicAdd(&sh_hist[float_to_sortable_u32(v.x) >> 20], 1u);
                atomicAdd(&sh_hist[float_to_sortable_u32(v.y) >> 20], 1u);
                atomicAdd(&sh_hist[float_to_sortable_u32(v.z) >> 20], 1u);
                atomicAdd(&sh_hist[float_to_sortable_u32(v.w) >> 20], 1u);
            }
        }
        const int tail_beg = s_beg + (n4 << 2);
        for (int s = tail_beg + tid; s < s_end; s += 256) {
            const uint32_t key = dsa_tree_slot_visible(s, P, anc_mask)
                ? float_to_sortable_u32(srow[s]) : 0x007FFFFFu;
            atomicAdd(&sh_hist[key >> 20], 1u);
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
    nemo_pdl_trigger();
}

static __global__ __launch_bounds__(256)
void dsa_topk_multi_pass2_tree_kernel(
    const float* __restrict__ scores,             // [T_cap, score_stride]
    const int32_t* __restrict__ d_anchor_pos,     // [1]
    const int32_t* __restrict__ d_tree_depth,     // [T_cap]
    const uint32_t* __restrict__ d_ancestor_mask, // [T_cap]
    const int32_t* __restrict__ d_tree_size,      // optional [1]
    int32_t* __restrict__ topk_indices,           // [T_cap, topk]
    int T_cap, int score_stride, int topk, int G
) {
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T_cap || b >= G) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    nemo_pdl_wait();

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;
    if (t >= T_eff) {
        nemo_pdl_trigger();
        return;
    }

    const int P = __ldg(d_anchor_pos);
    const int dep = __ldg(d_tree_depth + t);
    const uint32_t anc_mask = __ldg(d_ancestor_mask + t);
    const int valid_len = P + dep + 1;
    const int scan_len  = min(score_stride, P + T_eff);
    if (valid_len <= topk) {
        nemo_pdl_trigger();
        return;
    }

    DsaTopkMultiSlot& slot  = g_dsa_topk_multi_ws[t];
    const uint32_t bin0     = __ldcg(&slot.bin0);
    const int32_t  gt0      = __ldcg(&slot.gt0);
    const int32_t  c0       = __ldcg(&slot.c0);
    const int32_t  rem0     = __ldcg(&slot.rem0);
    const int32_t  fallback = __ldcg(&slot.fallback);

    const float* srow = scores + static_cast<size_t>(t) * score_stride;
    int32_t* out_row  = topk_indices + static_cast<size_t>(t) * topk;

    __shared__ uint32_t sh_hist[2048];      // 8,192 B
    __shared__ int32_t  sh_sort_b[2048];    // 8,192 B
    __shared__ uint16_t sh_w_cnt[8][256];   // 4,096 B
    __shared__ int32_t  sh_warp_gt[8];
    __shared__ int32_t  sh_warp_eq[8];
    __shared__ int32_t  sh_base_gt;
    __shared__ int32_t  sh_base_eq;
    __shared__ uint32_t sh_bin;
    __shared__ int32_t  sh_gt;
    __shared__ int32_t  sh_cnt;
    __shared__ int32_t  sh_rem;
    __shared__ int32_t  sh_is_last;

    if (fallback != 0) {
        if (b != 0) { nemo_pdl_trigger(); return; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int s = tid; s < scan_len; s += 256) {
            const uint32_t key = dsa_tree_slot_visible(s, P, anc_mask)
                ? float_to_sortable_u32(srow[s]) : 0x007FFFFFu;
            if ((key >> 20) == bin0) atomicAdd(&sh_hist[(key >> 10) & 0x3FFu], 1u);
        }
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem0, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t prefix22 = (bin0 << 10) | sh_bin;
        const int32_t  rem1     = sh_rem;

        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int s = tid; s < scan_len; s += 256) {
            const uint32_t key = dsa_tree_slot_visible(s, P, anc_mask)
                ? float_to_sortable_u32(srow[s]) : 0x007FFFFFu;
            if ((key >> 10) == prefix22) atomicAdd(&sh_hist[key & 0x3FFu], 1u);
        }
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem1, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t thresh = (prefix22 << 10) | sh_bin;
        const int32_t  rem_eq = sh_rem;
        const int32_t  gt_cnt = topk - rem_eq;

        if (tid == 0) { sh_base_gt = 0; sh_base_eq = 0; }
        __syncthreads();
        for (int s0 = 0; s0 < scan_len; s0 += 256) {
            const int s = s0 + tid;
            bool is_gt = false, is_eq = false;
            if (s < scan_len) {
                const uint32_t key = dsa_tree_slot_visible(s, P, anc_mask)
                    ? float_to_sortable_u32(srow[s]) : 0x007FFFFFu;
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
            int32_t* sh_sort_a = reinterpret_cast<int32_t*>(sh_hist);
            const int n_passes = (scan_len <= 65536 && topk == 2048) ? 2
                               : (scan_len <= 65535) ? 2
                               : (scan_len <= 16777215) ? 3 : 4;
            const int32_t sent = (n_passes == 2) ? 0x0000FFFF : ((n_passes == 3) ? 0x00FFFFFF : 0x7FFFFFFF);
            for (int i = tid; i < 2048; i += 256) sh_sort_a[i] = (i < topk) ? out_row[i] : sent;
            __syncthreads();
            int32_t* sorted = dsa_smem_radix_sort_asc_2048(sh_sort_a, sh_sort_b, sh_w_cnt, sh_warp_gt, n_passes, tid, warp, lane);
            for (int i = tid; i < topk; i += 256) out_row[i] = sorted[i];
        }
        nemo_pdl_trigger();
        return;
    }

    const int chunk = (((scan_len + G - 1) / G) + 3) & ~3;
    const int s_beg = b * chunk;
    const int s_end = min(scan_len, s_beg + chunk);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(srow + s_beg) & 15u) == 0u);

    for (int s0 = s_beg; s0 < s_end; s0 += 1024) {
        const int sb = s0 + tid * 4;
        uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
        uint32_t m_gt = 0u, m_eq = 0u;
        if (aligned16 && sb + 4 <= s_end && sb + 4 <= P) {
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
                const int s = sb + u;
                if (s < s_end) {
                    const uint32_t ku = dsa_tree_slot_visible(s, P, anc_mask)
                        ? float_to_sortable_u32(srow[s]) : 0x007FFFFFu;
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

    if (rem0 == c0) {
        for (int i = tid; i < c0; i += 256) out_row[gt0 + i] = __ldcg(&slot.cand_idx[i]);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int i = tid; i < c0; i += 256) atomicAdd(&sh_hist[(__ldcg(&slot.cand_key[i]) >> 10) & 0x3FFu], 1u);
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem0, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t prefix22 = (bin0 << 10) | sh_bin;
        const int32_t  rem1     = sh_rem;

        #pragma unroll
        for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int i = tid; i < c0; i += 256) {
            const uint32_t k = __ldcg(&slot.cand_key[i]);
            if ((k >> 10) == prefix22) atomicAdd(&sh_hist[k & 0x3FFu], 1u);
        }
        __syncthreads();
        dsa_radix_find_bin_desc<1024>(sh_hist, rem1, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
        const uint32_t thresh        = (prefix22 << 10) | sh_bin;
        const int32_t  eq_thresh_cnt = sh_cnt;
        const int32_t  rem_eq        = sh_rem;
        const int32_t  gt1           = rem0 - rem_eq;

        int32_t idx_thresh = 0x7fffffff;
        if (eq_thresh_cnt > rem_eq) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sh_hist[tid + i * 256] = 0u;
            __syncthreads();
            for (int i = tid; i < c0; i += 256) {
                if (__ldcg(&slot.cand_key[i]) == thresh) {
                    atomicAdd(&sh_hist[(static_cast<uint32_t>(__ldcg(&slot.cand_idx[i])) >> 20) & 0x7FFu], 1u);
                }
            }
            __syncthreads();
            dsa_radix_find_bin_asc<2048>(sh_hist, rem_eq, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
            const uint32_t ip11 = sh_bin;
            const int32_t  ir1  = sh_rem;

            #pragma unroll
            for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
            __syncthreads();
            for (int i = tid; i < c0; i += 256) {
                if (__ldcg(&slot.cand_key[i]) == thresh) {
                    const uint32_t u = static_cast<uint32_t>(__ldcg(&slot.cand_idx[i]));
                    if ((u >> 20) == ip11) atomicAdd(&sh_hist[(u >> 10) & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            dsa_radix_find_bin_asc<1024>(sh_hist, ir1, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
            const uint32_t ip21 = (ip11 << 10) | sh_bin;
            const int32_t  ir2  = sh_rem;

            #pragma unroll
            for (int i = 0; i < 4; ++i) sh_hist[tid + i * 256] = 0u;
            __syncthreads();
            for (int i = tid; i < c0; i += 256) {
                if (__ldcg(&slot.cand_key[i]) == thresh) {
                    const uint32_t u = static_cast<uint32_t>(__ldcg(&slot.cand_idx[i]));
                    if ((u >> 10) == ip21) atomicAdd(&sh_hist[u & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            dsa_radix_find_bin_asc<1024>(sh_hist, ir2, tid, warp, lane, sh_warp_gt, sh_bin, sh_gt, sh_cnt, sh_rem);
            idx_thresh = static_cast<int32_t>((ip21 << 10) | sh_bin);
        }

        if (tid == 0) { sh_base_gt = 0; sh_base_eq = 0; }
        __syncthreads();

        for (int i = tid; i < c0; i += 256) {
            const uint32_t k = __ldcg(&slot.cand_key[i]);
            const int32_t  orig_s = __ldcg(&slot.cand_idx[i]);
            const bool is_gt = (k > thresh);
            const bool is_eq = (k == thresh) && (orig_s <= idx_thresh);
            const uint32_t m_gt = __ballot_sync(__activemask(), is_gt);
            const uint32_t m_eq = __ballot_sync(__activemask(), is_eq);
            if (is_gt) {
                const int32_t cnt_w = __popc(m_gt);
                const int32_t l_gt  = __popc(m_gt & ((1u << lane) - 1u));
                const int32_t leader = __ffs(m_gt) - 1;
                int32_t base = 0;
                if (lane == leader) base = atomicAdd(&sh_base_gt, cnt_w);
                base = __shfl_sync(m_gt, base, leader);
                const int32_t dst = base + l_gt;
                if (dst < gt1) out_row[gt0 + dst] = orig_s;
            } else if (is_eq) {
                const int32_t cnt_w = __popc(m_eq);
                const int32_t l_eq  = __popc(m_eq & ((1u << lane) - 1u));
                const int32_t leader = __ffs(m_eq) - 1;
                int32_t base = 0;
                if (lane == leader) base = atomicAdd(&sh_base_eq, cnt_w);
                base = __shfl_sync(m_eq, base, leader);
                const int32_t ep = base + l_eq;
                if (ep < rem_eq) out_row[gt0 + gt1 + ep] = orig_s;
            }
        }
    }

    if (topk <= 2048) {
        __syncthreads();
        __threadfence();
        int32_t* sh_sort_a = reinterpret_cast<int32_t*>(sh_hist);
        const int n_passes = (scan_len <= 65536 && topk == 2048) ? 2
                           : (scan_len <= 65535) ? 2
                           : (scan_len <= 16777215) ? 3 : 4;
        const int32_t sent = (n_passes == 2) ? 0x0000FFFF : ((n_passes == 3) ? 0x00FFFFFF : 0x7FFFFFFF);
        for (int i = tid; i < 2048; i += 256) {
            sh_sort_a[i] = (i < topk) ? __ldcg(out_row + i) : sent;
        }
        __syncthreads();

        int32_t* sorted = dsa_smem_radix_sort_asc_2048(sh_sort_a, sh_sort_b, sh_w_cnt, sh_warp_gt, n_passes, tid, warp, lane);
        for (int i = tid; i < topk; i += 256) {
            out_row[i] = sorted[i];
        }
    }

    if (tid == 0) {
        slot.gt_cursor = 0;
        slot.eq_cursor = 0;
        slot.done_p2   = 0u;
    }
    nemo_pdl_trigger();
}

inline void dsa_topk_select_tree(
    const float* scores,
    const int32_t* d_anchor_pos, const int32_t* d_tree_depth, const uint32_t* d_ancestor_mask,
    const int32_t* d_tree_size,
    int32_t* topk_indices,
    int T_cap, int score_stride, int topk = 2048,
    bool emit_short_identity = true,
    cudaStream_t stream = nullptr
) {
    if (T_cap <= 0 || topk <= 0) return;
    const int G = (score_stride <= 4096) ? 4 : choose_dsa_topk_multi_ctas(T_cap, score_stride);
    dim3 grid(G, T_cap);
    nemo_launch_pdl(
        grid, dim3(256), 0, stream,
        dsa_topk_multi_pass1_tree_kernel,
        scores, d_anchor_pos, d_tree_depth, d_ancestor_mask, d_tree_size,
        topk_indices, T_cap, score_stride, topk, G, emit_short_identity ? 1 : 0);
    nemo_launch_pdl(
        grid, dim3(256), 0, stream,
        dsa_topk_multi_pass2_tree_kernel,
        scores, d_anchor_pos, d_tree_depth, d_ancestor_mask, d_tree_size,
        topk_indices, T_cap, score_stride, topk, G);
}

template <typename TreePlanT>
inline void dsa_topk_select_tree_plan(
    const float* scores,
    const TreePlanT* d_plan,
    int32_t* topk_indices,
    int T_cap, int score_stride, int topk = 2048,
    bool emit_short_identity = true,
    cudaStream_t stream = nullptr
) {
    dsa_topk_select_tree(
        scores,
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, kv_slot)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, depth)),
        tree_plan_field_ptr<uint32_t>(d_plan, offsetof(TreePlanT, ancestor_mask)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        topk_indices, T_cap, score_stride, topk, emit_short_identity, stream);
}

// ----------------------------------------------------------------------------
// 6f) Tree-Causal NoPE Sparse MQA Decode (`FP16`, `K8V8`, AND `K4V4`)
//     - Dense regime (`valid_len = anchor_pos + depth[t] + 1 <= topk`): attends `0..P-1` + `P + ancestors(t)`
//       in exact ascending order via `nth_set_bit_u32` (0-ULP parity with sequential `T=1` linear decode!).
//     - Sparse regime (`valid_len > topk`): attends `sparse_idx[t, 0..topk-1]` with `dsa_tree_slot_visible`
//       double-guard (0 non-ancestor leakage!).
//     - Reuses `nope_mqa_decode_combine_kernel` unchanged! Static SMEM = 32.8 KB <= 48 KB, 0B spills, PDL!
// ----------------------------------------------------------------------------
template <bool USE_K8V8, typename QInT>
static __global__ __launch_bounds__(512)
void nope_mqa_decode_tree_split_kernel(
    const QInT* __restrict__ Q,                  // [T_cap, 16, 256]
    const __half* __restrict__ K_pages_f16,      // [P, 512, 256] (when !USE_K8V8)
    const __half* __restrict__ V_pages_f16,      // [P, 512, 256]
    const int8_t* __restrict__ K_pages_i8,       // [P, 512, 256] (when USE_K8V8)
    const int8_t* __restrict__ V_pages_i8,       // [P, 512, 256]
    const float* __restrict__ K_scales,          // [P, 512]
    const float* __restrict__ V_scales,          // [P, 512]
    const int32_t* __restrict__ page_table,      // [max_pages]
    const int32_t* __restrict__ d_anchor_pos,    // [1]
    const int32_t* __restrict__ d_tree_depth,    // [T_cap]
    const uint32_t* __restrict__ d_ancestor_mask,// [T_cap]
    const int32_t* __restrict__ d_tree_size,     // optional [1]
    const int32_t* __restrict__ sparse_idx,      // optional [T_cap, topk]
    int topk, int n_splits,
    float* __restrict__ part_m,                  // [T_cap, 16, n_splits]
    float* __restrict__ part_l,                  // [T_cap, 16, n_splits]
    float* __restrict__ part_o,                  // [T_cap, 16, n_splits, 256]
    int T_cap, float scale
) {
    constexpr int HQ = 16;
    constexpr int D  = 256;
    constexpr int BK = 16;

    const int sp = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    if (t >= T_cap || sp >= n_splits) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int hq   = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    // Wave N5: Check `t >= T_eff` and `sp >= active_splits` BEFORE `nemo_pdl_wait()` since `d_plan`
    // is already materialized before QSA! Inactive split CTAs exit immediately on short context!
    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;

    const size_t sp_idx = (static_cast<size_t>(t) * HQ + hq) * n_splits + sp;
    if (t >= T_eff) {
        if (lane == 0) { part_m[sp_idx] = -1e30f; part_l[sp_idx] = 0.0f; }
        nemo_pdl_trigger();
        return;
    }

    constexpr int kSplitTile = 16;
    const int P             = __ldg(d_anchor_pos);
    const uint32_t anc_mask = __ldg(d_ancestor_mask + t);
    const int valid_len     = P + __ldg(d_tree_depth + t) + 1;
    const int slot_limit    = P + T_eff;
    const bool use_sparse   = (sparse_idx != nullptr) && (valid_len > topk);
    const int total_items   = use_sparse ? topk : valid_len;
    const int active_splits = min(n_splits, max(1, (total_items + kSplitTile - 1) / kSplitTile));

    if (sp >= active_splits) {
        nemo_pdl_trigger();
        return;
    }

    nemo_pdl_wait();

    const int chunk = (total_items + active_splits - 1) / active_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);

    if (beg >= end) {
        if (lane == 0) { part_m[sp_idx] = -1e30f; part_l[sp_idx] = 0.0f; }
        nemo_pdl_trigger();
        return;
    }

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

    __shared__ float   sh_K[BK][D];
    __shared__ float   sh_V[BK][D];
    __shared__ int32_t sh_valid[BK];

    const int32_t* srow = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;
    const uint64_t pol  = optc_l2_evict_first_policy();

    for (int base = beg; base < end; base += BK) {
        const int n_cur = min(BK, end - base);
        if (tid < BK) {
            int32_t pos = -1;
            if (tid < n_cur) {
                const int idx = base + tid;
                if (use_sparse) {
                    pos = srow[idx];
                    if (pos < 0 || pos >= slot_limit || !dsa_tree_slot_visible(pos, P, anc_mask)) pos = -1;
                } else {
                    if (idx < P) {
                        pos = idx;
                    } else {
                        const int j = nth_set_bit_u32(anc_mask, idx - P);
                        pos = (j >= 0 && (P + j) < slot_limit) ? (P + j) : -1;
                    }
                }
            }
            sh_valid[tid] = pos;
        }
        __syncthreads();

        const int k_j = hq;
        const int d0  = lane * 8;
        const int pos = sh_valid[k_j];
        if (pos >= 0) {
            const int page_id    = __ldg(page_table + (pos >> 9));
            const int slot       = pos & 511;
            const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
            const size_t off     = tok_idx * D + d0;
            if constexpr (!USE_K8V8) {
                const uint4 kr = ldg_stream_u4(reinterpret_cast<const uint4*>(K_pages_f16 + off), pol);
                const uint4 vr = ldg_stream_u4(reinterpret_cast<const uint4*>(V_pages_f16 + off), pol);
                const __half2* kh = reinterpret_cast<const __half2*>(&kr);
                const __half2* vh = reinterpret_cast<const __half2*>(&vr);
                const float2 k0 = __half22float2(kh[0]), k1 = __half22float2(kh[1]);
                const float2 k2 = __half22float2(kh[2]), k3 = __half22float2(kh[3]);
                const float2 v0 = __half22float2(vh[0]), v1 = __half22float2(vh[1]);
                const float2 v2 = __half22float2(vh[2]), v3 = __half22float2(vh[3]);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(k0.x, k0.y, k1.x, k1.y);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(k2.x, k2.y, k3.x, k3.y);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(v0.x, v0.y, v1.x, v1.y);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(v2.x, v2.y, v3.x, v3.y);
            } else {
                const float ksc = __ldg(K_scales + tok_idx);
                const float vsc = __ldg(V_scales + tok_idx);
                const uint2 kr = ldg_stream_u2(reinterpret_cast<const uint2*>(K_pages_i8 + off), pol);
                const uint2 vr = ldg_stream_u2(reinterpret_cast<const uint2*>(V_pages_i8 + off), pol);
                const char4 k0 = *reinterpret_cast<const char4*>(&kr.x);
                const char4 k1 = *reinterpret_cast<const char4*>(&kr.y);
                const char4 v0 = *reinterpret_cast<const char4*>(&vr.x);
                const char4 v1 = *reinterpret_cast<const char4*>(&vr.y);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) =
                    make_float4(k0.x * ksc, k0.y * ksc, k0.z * ksc, k0.w * ksc);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) =
                    make_float4(k1.x * ksc, k1.y * ksc, k1.z * ksc, k1.w * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) =
                    make_float4(v0.x * vsc, v0.y * vsc, v0.z * vsc, v0.w * vsc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) =
                    make_float4(v1.x * vsc, v1.y * vsc, v1.z * vsc, v1.w * vsc);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < BK; ++j) {
            if (j >= n_cur || sh_valid[j] < 0) continue;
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
        if (base + BK < end) __syncthreads();
    }

    if (lane == 0) {
        part_m[sp_idx] = m_i;
        part_l[sp_idx] = l_i;
    }
    float* op = part_o + sp_idx * D + lane * 8;
    *reinterpret_cast<float4*>(op + 0) = o_lo;
    *reinterpret_cast<float4*>(op + 4) = o_hi;
    nemo_pdl_trigger();
}

template <typename QInT = __half>
static __global__ __launch_bounds__(512)
void nope_mqa_decode_k4v4_tree_split_kernel(
    const QInT* __restrict__ Q,                  // [T_cap, Hq, 256]
    const uint8_t* __restrict__ K_pages_u4,      // [P, 512, 128]
    const uint8_t* __restrict__ V_pages_u4,      // [P, 512, 128]
    const float* __restrict__ K_scales,          // [P, 512]
    const float* __restrict__ V_scales,          // [P, 512]
    const int32_t* __restrict__ page_table,      // [max_pages]
    const int32_t* __restrict__ d_anchor_pos,    // [1]
    const int32_t* __restrict__ d_tree_depth,    // [T_cap]
    const uint32_t* __restrict__ d_ancestor_mask,// [T_cap]
    const int32_t* __restrict__ d_tree_size,     // optional [1]
    const int32_t* __restrict__ sparse_idx,      // optional [T_cap, topk]
    int topk, int n_splits,
    float* __restrict__ part_m,                  // [T_cap, Hq, n_splits]
    float* __restrict__ part_l,                  // [T_cap, Hq, n_splits]
    float* __restrict__ part_o,                  // [T_cap, Hq, n_splits, 256]
    int T_cap, int Hq, float scale
) {
    constexpr int D  = 256;
    constexpr int BK = 16;

    const int sp = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    if (t >= T_cap || sp >= n_splits) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int hq   = tid >> 5;
    const int lane = tid & 31;

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;

    if (t >= T_eff) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    constexpr int kSplitTile = 16;
    const int P             = __ldg(d_anchor_pos);
    const uint32_t anc_mask = __ldg(d_ancestor_mask + t);
    const int valid_len     = P + __ldg(d_tree_depth + t) + 1;
    const int slot_limit    = P + T_eff;
    const bool use_sparse   = (sparse_idx != nullptr) && (valid_len > topk);
    const int total_items   = use_sparse ? topk : valid_len;
    const int active_splits = min(n_splits, max(1, (total_items + kSplitTile - 1) / kSplitTile));

    if (sp >= active_splits) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    nemo_pdl_wait();

    const int chunk = (total_items + active_splits - 1) / active_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);

    if (beg >= end) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    float4 q_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    if (hq < Hq) {
        const QInT* qptr = Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
        q_lo = make_float4(to_f32(qptr[0]) * scale, to_f32(qptr[1]) * scale,
                           to_f32(qptr[2]) * scale, to_f32(qptr[3]) * scale);
        q_hi = make_float4(to_f32(qptr[4]) * scale, to_f32(qptr[5]) * scale,
                           to_f32(qptr[6]) * scale, to_f32(qptr[7]) * scale);
    }

    float4 o_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 o_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float   sh_K[BK][D];
    __shared__ float   sh_V[BK][D];
    __shared__ int32_t sh_valid[BK];

    const int32_t* srow = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;
    const uint64_t pol  = optc_l2_evict_first_policy();

    for (int base = beg; base < end; base += BK) {
        const int n_cur = min(BK, end - base);
        if (tid < BK) {
            int32_t pos = -1;
            if (tid < n_cur) {
                const int idx = base + tid;
                if (use_sparse) {
                    pos = srow[idx];
                    if (pos < 0 || pos >= slot_limit || !dsa_tree_slot_visible(pos, P, anc_mask)) pos = -1;
                } else {
                    if (idx < P) {
                        pos = idx;
                    } else {
                        const int j = nth_set_bit_u32(anc_mask, idx - P);
                        pos = (j >= 0 && (P + j) < slot_limit) ? (P + j) : -1;
                    }
                }
            }
            sh_valid[tid] = pos;
        }
        __syncthreads();

        const int k_j = hq;
        const int b0  = lane * 4;
        const int d0  = lane * 8;
        const int pos = sh_valid[k_j];
        if (pos >= 0) {
            const int page_id    = __ldg(page_table + (pos >> 9));
            const int slot       = pos & 511;
            const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
            const float ksc = __ldg(K_scales + tok_idx);
            const float vsc = __ldg(V_scales + tok_idx);
            const uint32_t kw = ldg_stream_u32(reinterpret_cast<const uint32_t*>(K_pages_u4 + tok_idx * 128 + b0), pol);
            const uint32_t vw = ldg_stream_u32(reinterpret_cast<const uint32_t*>(V_pages_u4 + tok_idx * 128 + b0), pol);
            *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(
                static_cast<float>(static_cast<int>((kw >> 0)  & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 4)  & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 8)  & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 12) & 0xFu) - 8) * ksc);
            *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(
                static_cast<float>(static_cast<int>((kw >> 16) & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 20) & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 24) & 0xFu) - 8) * ksc,
                static_cast<float>(static_cast<int>((kw >> 28) & 0xFu) - 8) * ksc);
            *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(
                static_cast<float>(static_cast<int>((vw >> 0)  & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 4)  & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 8)  & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 12) & 0xFu) - 8) * vsc);
            *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(
                static_cast<float>(static_cast<int>((vw >> 16) & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 20) & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 24) & 0xFu) - 8) * vsc,
                static_cast<float>(static_cast<int>((vw >> 28) & 0xFu) - 8) * vsc);
        }
        __syncthreads();

        if (hq < Hq) {
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (j >= n_cur || sh_valid[j] < 0) continue;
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
        }
        if (base + BK < end) __syncthreads();
    }

    if (hq < Hq) {
        const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
        if (lane == 0) { part_m[sp_idx] = m_i; part_l[sp_idx] = l_i; }
        float* op = part_o + sp_idx * D + lane * 8;
        *reinterpret_cast<float4*>(op + 0) = o_lo;
        *reinterpret_cast<float4*>(op + 4) = o_hi;
    }
    nemo_pdl_trigger();
}

template <bool USE_K8V8 = false, typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode_tree(
    const QInT* Q,
    const __half* K_pages_f16, const __half* V_pages_f16,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table,
    const int32_t* d_anchor_pos, const int32_t* d_tree_depth, const uint32_t* d_ancestor_mask,
    const int32_t* d_tree_size,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T_cap, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr
) {
    if (T_cap <= 0) return;
    const int eff_splits = (T_cap > 4 && n_splits > 64) ? 64 : n_splits;
    const NopeMqaDecodeScratch sc = nope_mqa_bind_decode_scratch(scratch, T_cap, 16, 256, eff_splits);
    dim3 g_sp(eff_splits, T_cap);
    nemo_launch_pdl(
        g_sp, dim3(512), 0, stream,
        nope_mqa_decode_tree_split_kernel<USE_K8V8, QInT>,
        Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8, K_scales, V_scales,
        page_table, d_anchor_pos, d_tree_depth, d_ancestor_mask, d_tree_size,
        sparse_idx, topk, eff_splits,
        sc.part_m, sc.part_l, sc.part_o, T_cap, scale);
    if (eff_splits <= 256) {
        dim3 g_cb(16 * 4, T_cap);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_adaptive_kernel<OutT, true>,
            sc.part_m, sc.part_l, sc.part_o,
            d_anchor_pos, d_tree_depth, d_tree_size,
            (sparse_idx != nullptr) ? 1 : 0, topk,
            out, T_cap, 16, eff_splits);
    } else {
        dim3 g_cb(16, T_cap);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_kernel<OutT>,
            sc.part_m, sc.part_l, sc.part_o, out, T_cap, 16, eff_splits);
    }
}

template <typename TreePlanT, bool USE_K8V8 = false, typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode_tree_plan(
    const QInT* Q,
    const __half* K_pages_f16, const __half* V_pages_f16,
    const int8_t* K_pages_i8, const int8_t* V_pages_i8,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table,
    const TreePlanT* d_plan,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T_cap, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr
) {
    nope_mqa_decode_tree<USE_K8V8, QInT, OutT>(
        Q, K_pages_f16, V_pages_f16, K_pages_i8, V_pages_i8, K_scales, V_scales,
        page_table,
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, kv_slot)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, depth)),
        tree_plan_field_ptr<uint32_t>(d_plan, offsetof(TreePlanT, ancestor_mask)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        sparse_idx, topk, scratch, out, T_cap, n_splits, scale, stream);
}

template <typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode_k4v4_tree(
    const QInT* Q,
    const uint8_t* K_pages_u4, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table,
    const int32_t* d_anchor_pos, const int32_t* d_tree_depth, const uint32_t* d_ancestor_mask,
    const int32_t* d_tree_size,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T_cap, int Hq = 16, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr
) {
    if (T_cap <= 0 || Hq <= 0) return;
    const int eff_splits = (T_cap > 4 && n_splits > 64) ? 64 : n_splits;
    const NopeMqaDecodeScratch sc = nope_mqa_bind_decode_scratch(scratch, T_cap, Hq, 256, eff_splits);
    dim3 g_sp(eff_splits, T_cap);
    nemo_launch_pdl(
        g_sp, dim3(512), 0, stream,
        nope_mqa_decode_k4v4_tree_split_kernel<QInT>,
        Q, K_pages_u4, V_pages_u4, K_scales, V_scales,
        page_table, d_anchor_pos, d_tree_depth, d_ancestor_mask, d_tree_size,
        sparse_idx, topk, eff_splits,
        sc.part_m, sc.part_l, sc.part_o, T_cap, Hq, scale);
    if (eff_splits <= 256) {
        dim3 g_cb(Hq * 4, T_cap);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_adaptive_kernel<OutT, true>,
            sc.part_m, sc.part_l, sc.part_o,
            d_anchor_pos, d_tree_depth, d_tree_size,
            (sparse_idx != nullptr) ? 1 : 0, topk,
            out, T_cap, Hq, eff_splits);
    } else {
        dim3 g_cb(Hq, T_cap);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_kernel<OutT>,
            sc.part_m, sc.part_l, sc.part_o, out, T_cap, Hq, eff_splits);
    }
}

template <typename TreePlanT, typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode_k4v4_tree_plan(
    const QInT* Q,
    const uint8_t* K_pages_u4, const uint8_t* V_pages_u4,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table,
    const TreePlanT* d_plan,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T_cap, int Hq = 16, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr
) {
    nope_mqa_decode_k4v4_tree<QInT, OutT>(
        Q, K_pages_u4, V_pages_u4, K_scales, V_scales,
        page_table,
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, kv_slot)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, depth)),
        tree_plan_field_ptr<uint32_t>(d_plan, offsetof(TreePlanT, ancestor_mask)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        sparse_idx, topk, scratch, out, T_cap, Hq, n_splits, scale, stream);
}

// Track A A3 + Track E E8-1: DEFECT-544 Tree-DFlash2 Split-KV Decode (Mode 0 Zero-Cal & Mode 1 NoPE DKM1)
// Reuses `nope_mqa_decode_combine_adaptive_kernel` unchanged!
template <typename QInT = __half, bool USE_CB = false>
static __global__ __launch_bounds__(512)
void nope_mqa_decode_defect_tree_split_kernel(
    const QInT* __restrict__ Q,                  // [T_cap, Hq, 256]
    const uint8_t* __restrict__ K_pages_u2,      // [P, 512, 64]
    const uint8_t* __restrict__ V_pages_u2,      // [P, 512, 64]
    const float* __restrict__ K_scales,          // [P, 512] (Mode 0: K half0/1; Mode 1: V qtr0/1)
    const float* __restrict__ V_scales,          // [P, 512] (Mode 0: V half0/1; Mode 1: V qtr2/3)
    const int32_t* __restrict__ page_table,      // [max_pages]
    const int32_t* __restrict__ d_anchor_pos,    // [1]
    const int32_t* __restrict__ d_tree_depth,    // [T_cap]
    const uint32_t* __restrict__ d_ancestor_mask,// [T_cap]
    const int32_t* __restrict__ d_tree_size,     // optional [1]
    const int32_t* __restrict__ sparse_idx,      // optional [T_cap, topk]
    int topk, int n_splits,
    float* __restrict__ part_m,                  // [T_cap, Hq, n_splits]
    float* __restrict__ part_l,                  // [T_cap, Hq, n_splits]
    float* __restrict__ part_o,                  // [T_cap, Hq, n_splits, 256]
    int T_cap, int Hq, float scale,
    const __half2* __restrict__ cb_k             // optional [128, 16] __half2 (DKM1 Mode 1)
) {
    constexpr int D  = 256;
    constexpr int BK = 16;

    const int sp = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    if (t >= T_cap || sp >= n_splits) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int hq   = tid >> 5;
    const int lane = tid & 31;

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;

    if (t >= T_eff) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    constexpr int kSplitTile = 16;
    const int P             = __ldg(d_anchor_pos);
    const uint32_t anc_mask = __ldg(d_ancestor_mask + t);
    const int valid_len     = P + __ldg(d_tree_depth + t) + 1;
    const int slot_limit    = P + T_eff;
    const bool use_sparse   = (sparse_idx != nullptr) && (valid_len > topk);
    const int total_items   = use_sparse ? topk : valid_len;
    const int active_splits = min(n_splits, max(1, (total_items + kSplitTile - 1) / kSplitTile));

    if (sp >= active_splits) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    nemo_pdl_wait();

    const int chunk = (total_items + active_splits - 1) / active_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);

    if (beg >= end) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    __shared__ __align__(16) __half2 sh_cb_k[USE_CB ? optc::kernels::qsa_defect::kCodebookElemsPerHkv : 1];
    if constexpr (USE_CB) {
        optc::kernels::qsa_defect::detail::load_cb_k_smem(sh_cb_k, cb_k, tid, 512);
    }

    float4 q_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    if (hq < Hq) {
        const QInT* qptr = Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
        float qf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = to_f32(qptr[i]) * scale;
        if constexpr (!USE_CB) {
            optc::kernels::qsa_defect::detail::apply_rademacher_8(qf, lane * 8);
            optc::kernels::qsa_defect::detail::wht128_half_warp_8(qf, lane);
        }
        q_lo = make_float4(qf[0], qf[1], qf[2], qf[3]);
        q_hi = make_float4(qf[4], qf[5], qf[6], qf[7]);
    }

    float4 o_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 o_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float   sh_K[BK][D];
    __shared__ float   sh_V[BK][D];
    __shared__ int32_t sh_valid[BK];

    const int32_t* srow = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;
    const bool is_hi    = (lane >= 16);
    const int  qtr_id   = lane >> 3; // 0..3

    for (int base = beg; base < end; base += BK) {
        const int n_cur = min(BK, end - base);
        if (tid < BK) {
            int32_t pos = -1;
            if (tid < n_cur) {
                const int idx = base + tid;
                if (use_sparse) {
                    pos = srow[idx];
                    if (pos < 0 || pos >= slot_limit || !dsa_tree_slot_visible(pos, P, anc_mask)) pos = -1;
                } else {
                    if (idx < P) {
                        pos = idx;
                    } else {
                        const int j = nth_set_bit_u32(anc_mask, idx - P);
                        pos = (j >= 0 && (P + j) < slot_limit) ? (P + j) : -1;
                    }
                }
            }
            sh_valid[tid] = pos;
        }
        __syncthreads();

        const int k_j = hq;
        const int d0  = lane * 8;
        const int pos = sh_valid[k_j];
        if (pos >= 0) {
            const int page_id    = __ldg(page_table + (pos >> 9));
            const int slot       = pos & 511;
            const size_t tok_idx = static_cast<size_t>(page_id) * 512 + slot;
            const uint32_t kw32  = __ldg(reinterpret_cast<const uint32_t*>(K_pages_u2 + tok_idx * 64) + (lane >> 1));
            const uint32_t vw32  = __ldg(reinterpret_cast<const uint32_t*>(V_pages_u2 + tok_idx * 64) + (lane >> 1));
            const uint32_t kw    = (lane & 1) ? (kw32 >> 16) : (kw32 & 0xFFFFu);
            const uint32_t vw    = (lane & 1) ? (vw32 >> 16) : (vw32 & 0xFFFFu);
            float kf[8], vf[8];
            if constexpr (!USE_CB) {
                const uint32_t ks_u32 = __ldg(reinterpret_cast<const uint32_t*>(K_scales + tok_idx));
                const uint32_t vs_u32 = __ldg(reinterpret_cast<const uint32_t*>(V_scales + tok_idx));
                const float2 ksc2     = __half22float2(*reinterpret_cast<const __half2*>(&ks_u32));
                const float2 vsc2     = __half22float2(*reinterpret_cast<const __half2*>(&vs_u32));
                const float ksc       = is_hi ? ksc2.y : ksc2.x;
                const float vsc       = is_hi ? vsc2.y : vsc2.x;
                optc::kernels::qsa_defect::detail::unpack8_lm2(kw, ksc, kf);
                optc::kernels::qsa_defect::detail::unpack8_lm2(vw, vsc, vf);
            } else {
                const int cb_base = lane * 64;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float2 cv = __half22float2(sh_cb_k[cb_base + s * 16 + ((kw >> (4 * s)) & 0xFu)]);
                    kf[2 * s + 0] = cv.x;
                    kf[2 * s + 1] = cv.y;
                }
                const uint32_t vs_u32 = __ldg(reinterpret_cast<const uint32_t*>(
                    ((qtr_id >= 2) ? V_scales : K_scales) + tok_idx));
                const float2 vsc2 = __half22float2(*reinterpret_cast<const __half2*>(&vs_u32));
                const float vsc   = (qtr_id & 1) ? vsc2.y : vsc2.x;
                optc::kernels::qsa_defect::detail::unpack8_lm2(vw, vsc, vf);
            }
            *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(kf[0], kf[1], kf[2], kf[3]);
            *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(kf[4], kf[5], kf[6], kf[7]);
            *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(vf[0], vf[1], vf[2], vf[3]);
            *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(vf[4], vf[5], vf[6], vf[7]);
        }
        __syncthreads();

        if (hq < Hq) {
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (j >= n_cur || sh_valid[j] < 0) continue;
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
        }
        if (base + BK < end) __syncthreads();
    }

    if (hq < Hq) {
        float of[8] = {o_lo.x, o_lo.y, o_lo.z, o_lo.w, o_hi.x, o_hi.y, o_hi.z, o_hi.w};
        if constexpr (!USE_CB) {
            optc::kernels::qsa_defect::detail::wht128_half_warp_8(of, lane);
        } else {
            optc::kernels::qsa_defect::detail::wht64_qtr_warp_8(of, lane);
        }
        optc::kernels::qsa_defect::detail::apply_rademacher_8(of, lane * 8);
        const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
        if (lane == 0) { part_m[sp_idx] = m_i; part_l[sp_idx] = l_i; }
        float* op = part_o + sp_idx * D + lane * 8;
        *reinterpret_cast<float4*>(op + 0) = make_float4(of[0], of[1], of[2], of[3]);
        *reinterpret_cast<float4*>(op + 4) = make_float4(of[4], of[5], of[6], of[7]);
    }
    nemo_pdl_trigger();
}

template <typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode_defect_tree(
    const QInT* Q,
    const uint8_t* K_pages_u2, const uint8_t* V_pages_u2,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table,
    const int32_t* d_anchor_pos, const int32_t* d_tree_depth, const uint32_t* d_ancestor_mask,
    const int32_t* d_tree_size,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T_cap, int Hq = 16, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr,
    const __half2* cb_k = nullptr
) {
    if (T_cap <= 0 || Hq <= 0 || Hq > 16) return;
    int eff_splits = (T_cap > 4 && n_splits > 64) ? 64 : n_splits;
    if (eff_splits > 256) eff_splits = 256;
    const NopeMqaDecodeScratch sc = nope_mqa_bind_decode_scratch(scratch, T_cap, Hq, 256, eff_splits);
    dim3 g_sp(eff_splits, T_cap);
    if (cb_k != nullptr) {
        nemo_launch_pdl(
            g_sp, dim3(512), 0, stream,
            nope_mqa_decode_defect_tree_split_kernel<QInT, true>,
            Q, K_pages_u2, V_pages_u2, K_scales, V_scales,
            page_table, d_anchor_pos, d_tree_depth, d_ancestor_mask, d_tree_size,
            sparse_idx, topk, eff_splits,
            sc.part_m, sc.part_l, sc.part_o, T_cap, Hq, scale, cb_k);
    } else {
        nemo_launch_pdl(
            g_sp, dim3(512), 0, stream,
            nope_mqa_decode_defect_tree_split_kernel<QInT, false>,
            Q, K_pages_u2, V_pages_u2, K_scales, V_scales,
            page_table, d_anchor_pos, d_tree_depth, d_ancestor_mask, d_tree_size,
            sparse_idx, topk, eff_splits,
            sc.part_m, sc.part_l, sc.part_o, T_cap, Hq, scale, static_cast<const __half2*>(nullptr));
    }
    if (eff_splits <= 256) {
        dim3 g_cb(Hq * 4, T_cap);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_adaptive_kernel<OutT, true>,
            sc.part_m, sc.part_l, sc.part_o,
            d_anchor_pos, d_tree_depth, d_tree_size,
            (sparse_idx != nullptr) ? 1 : 0, topk,
            out, T_cap, Hq, eff_splits);
    } else {
        dim3 g_cb(Hq, T_cap);
        nemo_launch_pdl(
            g_cb, dim3(256), 0, stream,
            nope_mqa_decode_combine_kernel<OutT>,
            sc.part_m, sc.part_l, sc.part_o, out, T_cap, Hq, eff_splits);
    }
}

template <typename TreePlanT, typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode_defect_tree_plan(
    const QInT* Q,
    const uint8_t* K_pages_u2, const uint8_t* V_pages_u2,
    const float* K_scales, const float* V_scales,
    const int32_t* page_table,
    const TreePlanT* d_plan,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T_cap, int Hq = 16, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr,
    const __half2* cb_k = nullptr
) {
    nope_mqa_decode_defect_tree<QInT, OutT>(
        Q, K_pages_u2, V_pages_u2, K_scales, V_scales,
        page_table,
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, kv_slot)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, depth)),
        tree_plan_field_ptr<uint32_t>(d_plan, offsetof(TreePlanT, ancestor_mask)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        sparse_idx, topk, scratch, out, T_cap, Hq, n_splits, scale, stream, cb_k);
}

// ----------------------------------------------------------------------------
// 6g) One-Shot Ascending In-Place Winning-Path KV & DSA Indexer Compaction
//     (`nope_mqa_compact_tree_kv_all_layers`, <3 us across all 8 QSA layers!)
//     - Copies `slot(P + win_path[k]) -> slot(P + k)` for `k = 0..nc-1` across all active KV/DSA tables
//       (FP16, K8V8, K4V4 KV pages + scales, AND FP8/FP16 DSA `K_idx` + UE8M0 scales!).
//     - NOTE: Pass the **pre-commit** `anchor_pos` (`&d_plan->kv_slot[0]` or `d_pre_anchor_pos`!), NOT post-increment `*d_pos`!
//     - Strictly increasing `win_path` (`win_path[0] == 0`, `win_path[k] >= k`) makes ascending in-place copy 100% race-free!
// ----------------------------------------------------------------------------
static __global__ __launch_bounds__(256, 2)
void nope_mqa_compact_tree_kv_all_layers_kernel(
    __half* const* __restrict__ K_pages_f16_ptrs,        // optional [n_qsa_layers]
    __half* const* __restrict__ V_pages_f16_ptrs,        // optional [n_qsa_layers]
    int8_t* const* __restrict__ K_pages_i8_ptrs,         // optional [n_qsa_layers]
    int8_t* const* __restrict__ V_pages_i8_ptrs,         // optional [n_qsa_layers]
    uint8_t* const* __restrict__ K_pages_u4_ptrs,        // optional [n_qsa_layers]
    uint8_t* const* __restrict__ V_pages_u4_ptrs,        // optional [n_qsa_layers]
    float* const* __restrict__ K_scales_ptrs,            // optional [n_qsa_layers]
    float* const* __restrict__ V_scales_ptrs,            // optional [n_qsa_layers]
    uint8_t* const* __restrict__ K_idx_pages_fp8_ptrs,   // optional [n_qsa_layers]
    uint8_t* const* __restrict__ K_idx_scales_ue8_ptrs,  // optional [n_qsa_layers]
    __half* const* __restrict__ K_idx_pages_f16_ptrs,    // optional [n_qsa_layers]
    const int32_t* __restrict__ page_table,              // [max_pages]
    const int32_t* __restrict__ d_win_path,              // [nc] strictly increasing topological node indices
    const int32_t* __restrict__ d_n_commit,              // optional [1]
    const int32_t* __restrict__ d_anchor_pos,            // optional [1] pre-commit anchor_pos P
    int n_qsa_layers, int host_n_commit, int host_anchor_pos, int kv_u4_bytes
) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= n_qsa_layers) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255

    nemo_pdl_wait();

    int nc = (d_n_commit != nullptr) ? __ldg(d_n_commit) : host_n_commit;
    if (nc > kTreeDFlashMaxNodes) nc = kTreeDFlashMaxNodes;
    if (nc <= 0) {
        nemo_pdl_trigger();
        return;
    }
    const int P = (d_anchor_pos != nullptr) ? __ldg(d_anchor_pos) : host_anchor_pos;

    __shared__ alignas(16) int32_t sh_win[kTreeDFlashMaxNodes];
    if (tid < nc) sh_win[tid] = __ldg(d_win_path + tid);
    __syncthreads();

    __half*  Kf16   = (K_pages_f16_ptrs != nullptr)      ? K_pages_f16_ptrs[q]      : nullptr;
    __half*  Vf16   = (V_pages_f16_ptrs != nullptr)      ? V_pages_f16_ptrs[q]      : nullptr;
    int8_t*  Ki8    = (K_pages_i8_ptrs != nullptr)       ? K_pages_i8_ptrs[q]       : nullptr;
    int8_t*  Vi8    = (V_pages_i8_ptrs != nullptr)       ? V_pages_i8_ptrs[q]       : nullptr;
    uint8_t* Ku4    = (K_pages_u4_ptrs != nullptr)       ? K_pages_u4_ptrs[q]       : nullptr;
    uint8_t* Vu4    = (V_pages_u4_ptrs != nullptr)       ? V_pages_u4_ptrs[q]       : nullptr;
    float*   Ks     = (K_scales_ptrs != nullptr)         ? K_scales_ptrs[q]         : nullptr;
    float*   Vs     = (V_scales_ptrs != nullptr)         ? V_scales_ptrs[q]         : nullptr;
    uint8_t* Kifp8  = (K_idx_pages_fp8_ptrs != nullptr)  ? K_idx_pages_fp8_ptrs[q]  : nullptr;
    uint8_t* Kis8   = (K_idx_scales_ue8_ptrs != nullptr) ? K_idx_scales_ue8_ptrs[q] : nullptr;
    __half*  Kif16  = (K_idx_pages_f16_ptrs != nullptr)  ? K_idx_pages_f16_ptrs[q]  : nullptr;

    for (int k = 0; k < nc; ++k) {
        const int src_pos = P + sh_win[k];
        const int dst_pos = P + k;
        if (src_pos == dst_pos) continue;

        const size_t src_tok = static_cast<size_t>(__ldg(page_table + (src_pos >> 9))) * 512 + (src_pos & 511);
        const size_t dst_tok = static_cast<size_t>(__ldg(page_table + (dst_pos >> 9))) * 512 + (dst_pos & 511);

        // FP16 KV (512 B = 32 uint4)
        if (Kf16 != nullptr && tid < 32) {
            reinterpret_cast<uint4*>(Kf16 + dst_tok * 256)[tid] =
                reinterpret_cast<const uint4*>(Kf16 + src_tok * 256)[tid];
        }
        if (Vf16 != nullptr && tid < 32) {
            reinterpret_cast<uint4*>(Vf16 + dst_tok * 256)[tid] =
                reinterpret_cast<const uint4*>(Vf16 + src_tok * 256)[tid];
        }
        // K8V8 KV (256 B = 16 uint4)
        if (Ki8 != nullptr && tid < 16) {
            reinterpret_cast<uint4*>(Ki8 + dst_tok * 256)[tid] =
                reinterpret_cast<const uint4*>(Ki8 + src_tok * 256)[tid];
        }
        if (Vi8 != nullptr && tid < 16) {
            reinterpret_cast<uint4*>(Vi8 + dst_tok * 256)[tid] =
                reinterpret_cast<const uint4*>(Vi8 + src_tok * 256)[tid];
        }
        // K4V4 (128 B = 8 uint4) or DEFECT-544 (64 B = 4 uint4) KV
        const int u4_vecs = kv_u4_bytes >> 4;
        if (Ku4 != nullptr && tid < u4_vecs) {
            reinterpret_cast<uint4*>(Ku4 + dst_tok * static_cast<size_t>(kv_u4_bytes))[tid] =
                reinterpret_cast<const uint4*>(Ku4 + src_tok * static_cast<size_t>(kv_u4_bytes))[tid];
        }
        if (Vu4 != nullptr && tid < u4_vecs) {
            reinterpret_cast<uint4*>(Vu4 + dst_tok * static_cast<size_t>(kv_u4_bytes))[tid] =
                reinterpret_cast<const uint4*>(Vu4 + src_tok * static_cast<size_t>(kv_u4_bytes))[tid];
        }
        // KV scales
        if (tid == 0) {
            if (Ks != nullptr) Ks[dst_tok] = Ks[src_tok];
            if (Vs != nullptr) Vs[dst_tok] = Vs[src_tok];
        }
        // DSA FP8 K_idx (128 B = 8 uint4) + UE8M0 scale
        if (Kifp8 != nullptr && tid < 8) {
            reinterpret_cast<uint4*>(Kifp8 + dst_tok * 128)[tid] =
                reinterpret_cast<const uint4*>(Kifp8 + src_tok * 128)[tid];
        }
        if (Kis8 != nullptr && tid == 0) {
            Kis8[dst_tok] = Kis8[src_tok];
        }
        // DSA FP16 fallback K_idx (256 B = 16 uint4)
        if (Kif16 != nullptr && tid < 16) {
            reinterpret_cast<uint4*>(Kif16 + dst_tok * 128)[tid] =
                reinterpret_cast<const uint4*>(Kif16 + src_tok * 128)[tid];
        }
        __syncthreads();
    }

    nemo_pdl_trigger();
}

inline void nope_mqa_compact_tree_kv_all_layers(
    __half* const* K_pages_f16_ptrs, __half* const* V_pages_f16_ptrs,
    int8_t* const* K_pages_i8_ptrs, int8_t* const* V_pages_i8_ptrs,
    uint8_t* const* K_pages_u4_ptrs, uint8_t* const* V_pages_u4_ptrs,
    float* const* K_scales_ptrs, float* const* V_scales_ptrs,
    uint8_t* const* K_idx_pages_fp8_ptrs, uint8_t* const* K_idx_scales_ue8_ptrs,
    __half* const* K_idx_pages_f16_ptrs,
    const int32_t* page_table,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_anchor_pos,
    int n_qsa_layers, int host_n_commit = 0, int host_anchor_pos = 0,
    cudaStream_t stream = nullptr, int kv_u4_bytes = 128
) {
    if (n_qsa_layers <= 0) return;
    nemo_launch_pdl(
        dim3(n_qsa_layers), dim3(256), 0, stream,
        nope_mqa_compact_tree_kv_all_layers_kernel,
        K_pages_f16_ptrs, V_pages_f16_ptrs,
        K_pages_i8_ptrs, V_pages_i8_ptrs,
        K_pages_u4_ptrs, V_pages_u4_ptrs,
        K_scales_ptrs, V_scales_ptrs,
        K_idx_pages_fp8_ptrs, K_idx_scales_ue8_ptrs, K_idx_pages_f16_ptrs,
        page_table, d_win_path, d_n_commit, d_anchor_pos,
        n_qsa_layers, host_n_commit, host_anchor_pos, kv_u4_bytes);
}

// ----------------------------------------------------------------------------
// 6h) Tree Epilogue / Lossless Verify Helper (`nemochonk_tree_verify_commit_kernel`)
//     - Walks from root `u = 0` matching target-sampled `d_out_tok[u]` against CSR children
//       `children[child_offsets[u]..child_offsets[u+1]-1]` + `token_ids[]`!
//     - Outputs strictly-increasing `d_win_path[0..n_commit-1]`, `d_emit_tokens[0..n_commit-1]`,
//       `*d_n_commit`, `*d_next_anchor_tok`, optional `*d_pre_anchor_pos`, and increments `*d_pos += n_commit`!
//     - 1 CTA (`32` threads), 0B SMEM, 0B spills, <2 us, 100% CUDA-Graph safe, PDL!
// ----------------------------------------------------------------------------
static __global__ __launch_bounds__(32)
void nemochonk_tree_verify_commit_kernel(
    const int32_t* __restrict__ d_out_tok,      // [B] sampled target token after each node u
    const int32_t* __restrict__ d_token_ids,    // [32] tree node tokens (`token_ids[0] == anchor_tok`)
    const int32_t* __restrict__ d_child_offsets,// [33] CSR child offsets
    const int32_t* __restrict__ d_children,     // [32] CSR child node indices
    const int32_t* __restrict__ d_tree_size,    // optional [1] device tree size (nullptr -> host_tree_size)
    int32_t* __restrict__ d_win_path,           // [32] output winning node path (win_path[0] == 0)
    int32_t* __restrict__ d_emit_tokens,        // optional [32] output emitted tokens
    int32_t* __restrict__ d_n_commit,           // [1] output number of committed/emitted tokens (>= 1)
    int32_t* __restrict__ d_next_anchor_tok,    // optional [1] output next round's root token
    int32_t* __restrict__ d_pos,                // optional [1] in-out position (incremented by n_commit)
    int32_t* __restrict__ d_pre_anchor_pos,     // optional [1] receives pre-increment *d_pos (for KV compact)
    int host_tree_size
) {
    nemo_pdl_wait();
    if (threadIdx.x == 0) {
        int sz = (d_tree_size != nullptr) ? __ldg(d_tree_size) : host_tree_size;
        if (sz < 1) sz = 1;
        if (sz > kTreeDFlashMaxNodes) sz = kTreeDFlashMaxNodes;

        int u = 0;
        int n_commit = 0;
        int32_t last_sampled = 0;

        for (int step = 0; step < kTreeDFlashMaxNodes; ++step) {
            d_win_path[n_commit] = u;
            const int32_t sampled = d_out_tok[u];
            if (d_emit_tokens != nullptr) d_emit_tokens[n_commit] = sampled;
            last_sampled = sampled;
            ++n_commit;

            const int cbeg = __ldg(d_child_offsets + u);
            const int cend = __ldg(d_child_offsets + u + 1);
            int next_u = -1;
            for (int ci = cbeg; ci < cend; ++ci) {
                const int c = __ldg(d_children + ci);
                if (c > u && c < sz && __ldg(d_token_ids + c) == sampled) {
                    next_u = c;
                    break;
                }
            }
            if (next_u < 0) break;
            u = next_u;
        }

        if (d_n_commit != nullptr) *d_n_commit = n_commit;
        if (d_next_anchor_tok != nullptr) *d_next_anchor_tok = last_sampled;
        if (d_pos != nullptr) {
            const int32_t old_pos = *d_pos;
            if (d_pre_anchor_pos != nullptr) *d_pre_anchor_pos = old_pos;
            *d_pos = old_pos + n_commit;
        }
    }
    nemo_pdl_trigger();
}

inline void nemochonk_tree_verify_commit(
    const int32_t* d_out_tok,
    const int32_t* d_token_ids,
    const int32_t* d_child_offsets,
    const int32_t* d_children,
    const int32_t* d_tree_size,
    int32_t* d_win_path,
    int32_t* d_emit_tokens,
    int32_t* d_n_commit,
    int32_t* d_next_anchor_tok,
    int32_t* d_pos,
    int32_t* d_pre_anchor_pos = nullptr,
    int host_tree_size = kTreeDFlashMaxNodes,
    cudaStream_t stream = nullptr
) {
    nemo_launch_pdl(
        dim3(1), dim3(32), 0, stream,
        nemochonk_tree_verify_commit_kernel,
        d_out_tok, d_token_ids, d_child_offsets, d_children, d_tree_size,
        d_win_path, d_emit_tokens, d_n_commit, d_next_anchor_tok,
        d_pos, d_pre_anchor_pos, host_tree_size);
}

template <typename TreePlanT>
inline void nemochonk_tree_verify_commit_plan(
    const int32_t* d_out_tok,
    const TreePlanT* d_plan,
    int32_t* d_win_path,
    int32_t* d_emit_tokens,
    int32_t* d_n_commit,
    int32_t* d_next_anchor_tok,
    int32_t* d_pos,
    int32_t* d_pre_anchor_pos = nullptr,
    cudaStream_t stream = nullptr
) {
    nemochonk_tree_verify_commit(
        d_out_tok,
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, token_ids)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, child_offsets)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, children)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        d_win_path, d_emit_tokens, d_n_commit, d_next_anchor_tok,
        d_pos, d_pre_anchor_pos, kTreeDFlashMaxNodes, stream);
}

// Wave N5 Optional Fused Epilogue: Tree Verify + Commit + EOS/Budget/Ctx Clamp in 1 Launch (PDL, 0B SMEM, 0B spills!)
static __global__ __launch_bounds__(32)
void nemochonk_tree_verify_commit_and_clamp_kernel(
    const int32_t* __restrict__ d_out_tok,        // [B] sampled target token after each node u
    const int32_t* __restrict__ d_token_ids,      // [32] tree node tokens
    const int32_t* __restrict__ d_child_offsets,  // [33] CSR child offsets
    const int32_t* __restrict__ d_children,       // [32] CSR children
    const int32_t* __restrict__ d_tree_size,      // optional [1]
    int32_t* __restrict__ d_win_path,             // [32] winning node path
    int32_t* __restrict__ d_emit_tokens,          // optional [32] emitted tokens
    int32_t* __restrict__ d_n_commit,             // [1] clamped commit count (>= 1)
    int32_t* __restrict__ d_next_anchor_tok,      // optional [1] clamped bonus token
    int32_t* __restrict__ d_pos,                  // optional [1] in-out position (incremented by clamped n_commit)
    int32_t* __restrict__ d_pre_anchor_pos,       // optional [1] pre-increment *d_pos
    int32_t* __restrict__ d_hit_eos,              // optional [1] set to 1 if EOS/OOB hit, else 0
    const int32_t* __restrict__ d_emitted_so_far, // optional [1] current emitted count (nullptr -> 0)
    const int32_t* __restrict__ d_eos_ids,        // optional [num_eos]
    int num_eos,
    int max_emit_tokens,                          // <= 0 disables emit budget clamp
    int max_ctx,                                  // <= 0 disables ctx clamp
    int vocab_size,                               // <= 0 disables OOB check
    int host_tree_size
) {
    __shared__ int32_t sh_emit[kTreeDFlashMaxNodes];
    nemo_pdl_wait();
    if (threadIdx.x == 0) {
        int sz = (d_tree_size != nullptr) ? __ldg(d_tree_size) : host_tree_size;
        if (sz < 1) sz = 1;
        if (sz > kTreeDFlashMaxNodes) sz = kTreeDFlashMaxNodes;

        int u = 0;
        int raw_nc = 0;

        for (int step = 0; step < kTreeDFlashMaxNodes; ++step) {
            d_win_path[raw_nc] = u;
            const int32_t sampled = d_out_tok[u];
            sh_emit[raw_nc] = sampled;
            if (d_emit_tokens != nullptr) d_emit_tokens[raw_nc] = sampled;
            ++raw_nc;

            const int cbeg = __ldg(d_child_offsets + u);
            const int cend = __ldg(d_child_offsets + u + 1);
            int next_u = -1;
            for (int ci = cbeg; ci < cend; ++ci) {
                const int c = __ldg(d_children + ci);
                if (c > u && c < sz && __ldg(d_token_ids + c) == sampled) {
                    next_u = c;
                    break;
                }
            }
            if (next_u < 0) break;
            u = next_u;
        }

        const int32_t old_pos = (d_pos != nullptr) ? *d_pos : 0;
        int32_t max_take = raw_nc;
        if (max_emit_tokens > 0) {
            const int32_t emitted = (d_emitted_so_far != nullptr) ? *d_emitted_so_far : 0;
            const int32_t rem_emit = max_emit_tokens - emitted;
            if (rem_emit < max_take) max_take = rem_emit;
        }
        if (max_ctx > 0 && d_pos != nullptr) {
            const int32_t rem_ctx = max_ctx - old_pos - 2;
            if (rem_ctx < max_take) max_take = rem_ctx;
        }
        if (max_take < 1) max_take = 1;

        int32_t n_commit = max_take;
        int32_t hit_eos  = 0;
        for (int k = 0; k < max_take; ++k) {
            const int32_t pt = sh_emit[k];
            bool is_eos = (vocab_size > 0) && (pt < 0 || pt >= vocab_size);
            for (int e = 0; e < num_eos; ++e) {
                if (d_eos_ids[e] == pt) is_eos = true;
            }
            if (is_eos) {
                n_commit = k + 1;
                hit_eos  = 1;
                break;
            }
        }

        if (d_n_commit != nullptr) *d_n_commit = n_commit;
        if (d_next_anchor_tok != nullptr) *d_next_anchor_tok = sh_emit[n_commit - 1];
        if (d_hit_eos != nullptr) *d_hit_eos = hit_eos;
        if (d_pos != nullptr) {
            if (d_pre_anchor_pos != nullptr) *d_pre_anchor_pos = old_pos;
            *d_pos = old_pos + n_commit;
        }
    }
    nemo_pdl_trigger();
}

inline void nemochonk_tree_verify_commit_and_clamp(
    const int32_t* d_out_tok,
    const int32_t* d_token_ids,
    const int32_t* d_child_offsets,
    const int32_t* d_children,
    const int32_t* d_tree_size,
    int32_t* d_win_path,
    int32_t* d_emit_tokens,
    int32_t* d_n_commit,
    int32_t* d_next_anchor_tok,
    int32_t* d_pos,
    int32_t* d_pre_anchor_pos = nullptr,
    int32_t* d_hit_eos = nullptr,
    const int32_t* d_emitted_so_far = nullptr,
    const int32_t* d_eos_ids = nullptr,
    int num_eos = 0,
    int max_emit_tokens = 0,
    int max_ctx = 0,
    int vocab_size = 0,
    int host_tree_size = kTreeDFlashMaxNodes,
    cudaStream_t stream = nullptr
) {
    nemo_launch_pdl(
        dim3(1), dim3(32), 0, stream,
        nemochonk_tree_verify_commit_and_clamp_kernel,
        d_out_tok, d_token_ids, d_child_offsets, d_children, d_tree_size,
        d_win_path, d_emit_tokens, d_n_commit, d_next_anchor_tok,
        d_pos, d_pre_anchor_pos, d_hit_eos, d_emitted_so_far,
        d_eos_ids, num_eos, max_emit_tokens, max_ctx, vocab_size, host_tree_size);
}

template <typename TreePlanT>
inline void nemochonk_tree_verify_commit_and_clamp_plan(
    const int32_t* d_out_tok,
    const TreePlanT* d_plan,
    int32_t* d_win_path,
    int32_t* d_emit_tokens,
    int32_t* d_n_commit,
    int32_t* d_next_anchor_tok,
    int32_t* d_pos,
    int32_t* d_pre_anchor_pos = nullptr,
    int32_t* d_hit_eos = nullptr,
    const int32_t* d_emitted_so_far = nullptr,
    const int32_t* d_eos_ids = nullptr,
    int num_eos = 0,
    int max_emit_tokens = 0,
    int max_ctx = 0,
    int vocab_size = 0,
    cudaStream_t stream = nullptr
) {
    nemochonk_tree_verify_commit_and_clamp(
        d_out_tok,
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, token_ids)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, child_offsets)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, children)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        d_win_path, d_emit_tokens, d_n_commit, d_next_anchor_tok,
        d_pos, d_pre_anchor_pos, d_hit_eos, d_emitted_so_far,
        d_eos_ids, num_eos, max_emit_tokens, max_ctx, vocab_size,
        kTreeDFlashMaxNodes, stream);
}

// ============================================================================
// 7. Phase D SAM K=63 (`T <= 64`) Read-Only Linear GDP Verify & 1-Launch Commit
//    - 7a) `gdp_causal_conv1d_silu_sam_ro`    (100% read-only `conv_live`, writes `conv_in_cache[0..T-1]`)
//    - 7b) `gdp_decode_fused_sam_ro`          (100% read-only `S_live`, 0-ULP FP32, writes commit cache, 13.4 KB SMEM)
//    - 7c) `gdp_commit_linear_all_layers`     (single-launch `dim3(4, H, 32)` commit `0..nc-1` for `1 <= nc <= 64`)
// ============================================================================
static constexpr int kSamGdpMaxT = 64;

static __device__ alignas(16) float    g_gdp_sam_u_ws[kSamGdpMaxT * kGdpTreeWsMaxH * 64]; // 512 KiB L2-hot BSS
static __device__ alignas(16) float    g_gdp_sam_ssq_ws[kGdpTreeWsMaxH][4][kSamGdpMaxT];  //  32 KiB L2-hot BSS
static __device__ alignas(16) uint32_t g_gdp_sam_done_ws[kGdpTreeWsMaxH];                 // 128 B zero-init BSS

template <typename InT, typename ConvWT, typename StateT, typename OutT>
static __global__ __launch_bounds__(128, 4)
void gdp_causal_conv1d_silu_sam_ro_k4_kernel(
    const InT* __restrict__ q_raw,            // [T, d_q] (or packed [T, d_tot] if k_raw == nullptr)
    const InT* __restrict__ k_raw,            // [T, d_k] or nullptr
    const InT* __restrict__ v_raw,            // [T, d_v] or nullptr
    const ConvWT* __restrict__ conv_w,        // [d_tot, 4]
    const float* __restrict__ conv_bias,      // optional [d_tot] FP32
    const StateT* __restrict__ conv_state_in, // [3, d_tot] READ-ONLY (nullptr -> zeros)
    StateT* __restrict__ conv_in_cache,       // optional [T, d_tot] raw StateT inputs for post-verify commit
    OutT* __restrict__ q_out,                 // [T, d_q] (or packed [T, d_tot] if k_out == nullptr)
    OutT* __restrict__ k_out,                 // [T, d_k] or nullptr
    OutT* __restrict__ v_out,                 // [T, d_v] or nullptr
    int T, int d_q, int d_k, int d_v
) {
    const int d_tot = d_q + d_k + d_v;
    const int c     = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);

    nemo_pdl_wait();

    if (c >= d_tot || T <= 0) {
        nemo_pdl_trigger();
        return;
    }

    const float w0 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 0));
    const float w1 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 1));
    const float w2 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 2));
    const float w3 = to_f32(__ldg(conv_w + static_cast<size_t>(c) * 4 + 3));
    const float b  = (conv_bias != nullptr) ? __ldg(conv_bias + c) : 0.0f;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (conv_state_in != nullptr) {
        s0 = to_f32(__ldg(conv_state_in + static_cast<size_t>(0) * d_tot + c));
        s1 = to_f32(__ldg(conv_state_in + static_cast<size_t>(1) * d_tot + c));
        s2 = to_f32(__ldg(conv_state_in + static_cast<size_t>(2) * d_tot + c));
    }

    const InT* in_base = q_raw;
    int in_stride      = d_tot;
    int in_col         = c;
    if (k_raw != nullptr) {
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
    int out_col    = c;
    if (k_out != nullptr) {
        if (c < d_q) {
            out_base = q_out; out_stride = d_q; out_col = c;
        } else if (c < d_q + d_k) {
            out_base = k_out; out_stride = d_k; out_col = c - d_q;
        } else {
            out_base = v_out; out_stride = d_v; out_col = c - d_q - d_k;
        }
    }

    int t = 0;
    for (; t + 4 <= T; t += 4) {
        const float u0 = to_f32(__ldg(in_base + static_cast<size_t>(t + 0) * in_stride + in_col));
        const float u1 = to_f32(__ldg(in_base + static_cast<size_t>(t + 1) * in_stride + in_col));
        const float u2 = to_f32(__ldg(in_base + static_cast<size_t>(t + 2) * in_stride + in_col));
        const float u3 = to_f32(__ldg(in_base + static_cast<size_t>(t + 3) * in_stride + in_col));

        const StateT st0 = from_f32<StateT>(u0);
        const StateT st1 = from_f32<StateT>(u1);
        const StateT st2 = from_f32<StateT>(u2);
        const StateT st3 = from_f32<StateT>(u3);

        if (conv_in_cache != nullptr) {
            conv_in_cache[static_cast<size_t>(t + 0) * d_tot + c] = st0;
            conv_in_cache[static_cast<size_t>(t + 1) * d_tot + c] = st1;
            conv_in_cache[static_cast<size_t>(t + 2) * d_tot + c] = st2;
            conv_in_cache[static_cast<size_t>(t + 3) * d_tot + c] = st3;
        }

        const float q0 = to_f32(st0);
        const float q1 = to_f32(st1);
        const float q2 = to_f32(st2);
        const float q3 = to_f32(st3);

        const float a0 = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, u0, b))));
        const float a1 = fmaf(w0, s1, fmaf(w1, s2, fmaf(w2, q0, fmaf(w3, u1, b))));
        const float a2 = fmaf(w0, s2, fmaf(w1, q0, fmaf(w2, q1, fmaf(w3, u2, b))));
        const float a3 = fmaf(w0, q0, fmaf(w1, q1, fmaf(w2, q2, fmaf(w3, u3, b))));

        out_base[static_cast<size_t>(t + 0) * out_stride + out_col] = from_f32<OutT>(silu_f32(a0));
        out_base[static_cast<size_t>(t + 1) * out_stride + out_col] = from_f32<OutT>(silu_f32(a1));
        out_base[static_cast<size_t>(t + 2) * out_stride + out_col] = from_f32<OutT>(silu_f32(a2));
        out_base[static_cast<size_t>(t + 3) * out_stride + out_col] = from_f32<OutT>(silu_f32(a3));

        s0 = q1;
        s1 = q2;
        s2 = q3;
    }
    for (; t < T; ++t) {
        const float uf   = to_f32(__ldg(in_base + static_cast<size_t>(t) * in_stride + in_col));
        const StateT ust = from_f32<StateT>(uf);
        if (conv_in_cache != nullptr) {
            conv_in_cache[static_cast<size_t>(t) * d_tot + c] = ust;
        }
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, uf, b))));
        out_base[static_cast<size_t>(t) * out_stride + out_col] = from_f32<OutT>(silu_f32(acc));
        s0 = s1;
        s1 = s2;
        s2 = to_f32(ust);
    }

    nemo_pdl_trigger();
}

template <typename InT = __half, typename ConvWT = __nv_bfloat16, typename StateT = __nv_bfloat16, typename OutT = float>
inline void gdp_causal_conv1d_silu_sam_ro(
    const InT* q_raw, const InT* k_raw, const InT* v_raw,
    const ConvWT* conv_w, const float* conv_bias,
    const StateT* conv_state_in, StateT* conv_in_cache,
    OutT* q_out, OutT* k_out, OutT* v_out,
    int T, int d_q, int d_k, int d_v,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    const int d_tot = d_q + d_k + d_v;
    const int grid  = (d_tot + 127) / 128;
    nemo_launch_pdl(
        dim3(grid), dim3(128), 0, stream,
        gdp_causal_conv1d_silu_sam_ro_k4_kernel<InT, ConvWT, StateT, OutT>,
        q_raw, k_raw, v_raw, conv_w, conv_bias,
        conv_state_in, conv_in_cache,
        q_out, k_out, v_out, T, d_q, d_k, d_v);
}

// 1-Launch Non-Cluster 4-Slice Dv-Split Linear Read-Only GDP Forward for SAM (`T <= 64`):
// 100% Read-Only `S_in`, exact 0-ULP FP32 Householder P=3 recurrence matching `T=1`,
// populates `k_norm_cache`, `v_tilde_cache`, `beta_decay_cache`, and fuses per-head RMSNorm!
// Static SMEM = 13.4 KiB (<< 48 KiB), 96 CTAs x 256 thr, 0B spills, 0 [R+UR] SASS!
template <typename QkvT, typename GateT, typename OutT, typename CommitKvT = float,
          int TB_MAX = 4, int DK = 128, int DV = 64, int P_HH = 3>
static __global__ __launch_bounds__(256, 2)
void gdp_decode_fused_sam_ro_dvsplit_kernel(
    const QkvT* __restrict__ q_tilde,      // [T, H, DK]
    const QkvT* __restrict__ k_tilde,      // [T, H, P_HH, DK]
    const QkvT* __restrict__ v_tilde,      // [T, H, P_HH, DV]
    const GateT* __restrict__ z_gate,      // [T, H, DV]
    const GateT* __restrict__ b_raw,       // [T, H, P_HH]
    const GateT* __restrict__ a_raw,       // [T, H]
    const float* __restrict__ A_log,       // [H] FP32
    const float* __restrict__ dt_bias,     // [H] FP32
    const float* __restrict__ o_norm_w,    // [H, DV] FP32
    const float* __restrict__ S_in,        // [H, DV, DK] FP32 READ-ONLY
    CommitKvT* __restrict__ k_norm_cache,  // optional [T, H, P_HH, DK]
    CommitKvT* __restrict__ v_tilde_cache, // optional [T, H, P_HH, DV]
    float* __restrict__ beta_decay_cache,  // optional [T, H, 4]
    OutT* __restrict__ out,                // [T, H, DV]
    int T, int H,
    float rms_norm_eps,
    bool has_decay_lower_bound,
    float decay_lower_bound
) {
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "gdp_decode_fused_sam_ro requires Dk=128, Dv=64, P=3");
    constexpr int N_SLICES = 4;
    constexpr int DV_SLICE = DV / N_SLICES; // 16

    const int v_slice = static_cast<int>(blockIdx.x); // 0..3
    const int h       = static_cast<int>(blockIdx.y); // 0..H-1
    if (h >= H || h >= kGdpTreeWsMaxH || T <= 0) {
        nemo_pdl_trigger();
        return;
    }
    const int T_eff   = (T > kSamGdpMaxT) ? kSamGdpMaxT : T;
    const int v_base  = v_slice * DV_SLICE;

    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int warp    = tid >> 5;                      // 0..7
    const int lane    = tid & 31;                      // 0..31
    const int v_local = tid >> 4;                      // 0..15
    const int k_grp   = tid & 15;                      // 0..15
    const int v_row   = v_base + v_local;

    const float neg_exp_a = -expf(__ldg(A_log + h));
    const float dt_b      = __ldg(dt_bias + h);
    constexpr float q_scale = 0.08838834764831845f; // 128^-0.5

    nemo_pdl_wait();

    __shared__ alignas(16) float sh_q[TB_MAX][DK];             // 2,048 B
    __shared__ alignas(16) float sh_k[TB_MAX][P_HH][DK];       // 6,144 B
    __shared__ alignas(16) float sh_v[TB_MAX][P_HH][DV_SLICE]; //   768 B
    __shared__ alignas(16) float sh_z[TB_MAX][DV_SLICE];       //   256 B
    __shared__ alignas(16) float sh_beta[TB_MAX][P_HH];        //    48 B
    __shared__ alignas(16) float sh_decay[TB_MAX];             //    16 B
    __shared__ alignas(16) float sh_u[kSamGdpMaxT][DV_SLICE];  // 4,096 B
    __shared__ int               sh_is_last;                   // total ~13.4 KiB!

    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;
    if (S_in != nullptr) {
        s0 = *reinterpret_cast<const float4*>(S_in + row_s_off + 0);
        s1 = *reinterpret_cast<const float4*>(S_in + row_s_off + 64);
    }

    for (int t0 = 0; t0 < T_eff; t0 += TB_MAX) {
        const int tb_cur = min(TB_MAX, T_eff - t0);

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
                x0 = to_f32(src[lane * 4 + 0]); x1 = to_f32(src[lane * 4 + 1]);
                x2 = to_f32(src[lane * 4 + 2]); x3 = to_f32(src[lane * 4 + 3]);
            }
            float ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss + 1e-6f) * ((kind == 0) ? q_scale : 1.0f);
            const float4 nv = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
            float* dst = (kind == 0) ? sh_q[tk] : sh_k[tk][kind - 1];
            *reinterpret_cast<float4*>(dst + lane * 4) = nv;

            if (kind != 0 && v_slice == 0 && k_norm_cache != nullptr) {
                CommitKvT* kc = k_norm_cache + ((static_cast<size_t>(t) * H + h) * P_HH + (kind - 1)) * DK + lane * 4;
                if constexpr (std::is_same_v<CommitKvT, float>) {
                    *reinterpret_cast<float4*>(kc) = nv;
                } else if constexpr (std::is_same_v<CommitKvT, __half>) {
                    uint2 raw;
                    auto* h2 = reinterpret_cast<__half2*>(&raw);
                    h2[0] = __floats2half2_rn(nv.x, nv.y);
                    h2[1] = __floats2half2_rn(nv.z, nv.w);
                    *reinterpret_cast<uint2*>(kc) = raw;
                } else {
                    wr_store4_bf16(reinterpret_cast<__nv_bfloat16*>(kc), nv.x, nv.y, nv.z, nv.w);
                }
            }
        }

        for (int idx = tid; idx < tb_cur * 64; idx += 256) {
            const int tk = idx >> 6;
            const int r  = idx & 63;
            const int t  = t0 + tk;
            if (r < 48) {
                const int p  = r >> 4;
                const int vl = r & 15;
                const size_t v_off = ((static_cast<size_t>(t) * H + h) * P_HH + p) * DV + v_base + vl;
                const float vv = to_f32(v_tilde[v_off]);
                sh_v[tk][p][vl] = vv;
                if (v_tilde_cache != nullptr) v_tilde_cache[v_off] = from_f32<CommitKvT>(vv);
            } else {
                const int vl = r - 48;
                sh_z[tk][vl] = to_f32(z_gate[(static_cast<size_t>(t) * H + h) * DV + v_base + vl]);
            }
        }

        if (tid < tb_cur * 4) {
            const int tk = tid >> 2;
            const int c  = tid & 3;
            const int t  = t0 + tk;
            float val = 0.0f;
            if (c < P_HH) {
                val = sigmoid_f32(to_f32(b_raw[(static_cast<size_t>(t) * H + h) * P_HH + c]));
                sh_beta[tk][c] = val;
            } else {
                float gv = neg_exp_a * softplus_f32(to_f32(a_raw[static_cast<size_t>(t) * H + h]) + dt_b);
                if (has_decay_lower_bound) gv = fmaxf(gv, decay_lower_bound);
                val = expf(gv);
                sh_decay[tk] = val;
            }
            if (v_slice == 0 && beta_decay_cache != nullptr) {
                beta_decay_cache[(static_cast<size_t>(t) * H + h) * 4 + c] = val;
            }
        }
        __syncthreads();

        for (int tk = 0; tk < tb_cur; ++tk) {
            const int t       = t0 + tk;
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
        }
        if (t0 + TB_MAX < T_eff) __syncthreads();
    }
    __syncthreads();

    // Fused deterministic per-head RMSNorm across all 4 Dv slices
    for (int t_base = 0; t_base < T_eff; t_base += 16) {
        const int u  = t_base + (tid >> 4);
        const int vl = tid & 15;
        const float uv = (u < T_eff) ? sh_u[u][vl] : 0.0f;
        float ss = uv * uv;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (u < T_eff) {
            g_gdp_sam_u_ws[(static_cast<size_t>(u) * H + h) * DV + v_base + vl] = uv;
            if (vl == 0) g_gdp_sam_ssq_ws[h][v_slice][u] = ss;
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&g_gdp_sam_done_ws[h], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(N_SLICES - 1)) ? 1 : 0;
    }
    __syncthreads();

    if (sh_is_last) {
        if (tid == 0) g_gdp_sam_done_ws[h] = 0u;
        for (int u = warp; u < T_eff; u += 8) {
            const float tot_ssq = __ldcg(&g_gdp_sam_ssq_ws[h][0][u])
                                + __ldcg(&g_gdp_sam_ssq_ws[h][1][u])
                                + __ldcg(&g_gdp_sam_ssq_ws[h][2][u])
                                + __ldcg(&g_gdp_sam_ssq_ws[h][3][u]);
            const float inv_rms = rsqrtf(tot_ssq * (1.0f / static_cast<float>(DV)) + rms_norm_eps);
            const size_t base = (static_cast<size_t>(u) * H + h) * DV;
            const float u0 = __ldcg(&g_gdp_sam_u_ws[base + lane]);
            const float u1 = __ldcg(&g_gdp_sam_u_ws[base + lane + 32]);
            const float ow0 = __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane);
            const float ow1 = __ldg(o_norm_w + static_cast<size_t>(h) * DV + lane + 32);
            out[base + lane]      = from_f32<OutT>(u0 * inv_rms * ow0);
            out[base + lane + 32] = from_f32<OutT>(u1 * inv_rms * ow1);
        }
    }
    nemo_pdl_trigger();
}

template <typename QkvT = float, typename GateT = __half, typename OutT = __half, typename CommitKvT = float>
inline void gdp_decode_fused_sam_ro(
    const QkvT* q_tilde, const QkvT* k_tilde, const QkvT* v_tilde,
    const GateT* z_gate, const GateT* b_raw, const GateT* a_raw,
    const float* A_log, const float* dt_bias, const float* o_norm_w,
    const float* S_in,
    CommitKvT* k_norm_cache, CommitKvT* v_tilde_cache, float* beta_decay_cache,
    OutT* out,
    int T, int H = 24,
    float rms_norm_eps = 1e-5f,
    bool has_decay_lower_bound = false,
    float decay_lower_bound = 0.0f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || H <= 0) return;
    nemo_launch_pdl(
        dim3(4, H), dim3(256), 0, stream,
        gdp_decode_fused_sam_ro_dvsplit_kernel<QkvT, GateT, OutT, CommitKvT, 4, 128, 64, 3>,
        q_tilde, k_tilde, v_tilde, z_gate, b_raw, a_raw,
        A_log, dt_bias, o_norm_w, S_in,
        k_norm_cache, v_tilde_cache, beta_decay_cache,
        out, T, H, rms_norm_eps, has_decay_lower_bound, decay_lower_bound);
}

// Single-Launch All-Layers Linear Commit (`1 <= nc <= 64`) for SAM K=63 (`0-ULP` FP32 match!)
template <typename CommitKvT = float, typename StateT = __nv_bfloat16, int DK = 128, int DV = 64, int P_HH = 3>
static __global__ __launch_bounds__(256, 2)
void gdp_commit_linear_all_layers_kernel(
    float* const* __restrict__ S_live_ptrs,      // [n_gdp_layers] -> each [H, DV, DK] FP32
    StateT* const* __restrict__ conv_live_ptrs,  // optional [n_gdp_layers] -> each [3, d_tot]
    const CommitKvT* __restrict__ k_norm_all,    // [n_gdp_layers, T_cap, H, P_HH, DK]
    const CommitKvT* __restrict__ v_tilde_all,   // [n_gdp_layers, T_cap, H, P_HH, DV]
    const float* __restrict__ beta_decay_all,    // [n_gdp_layers, T_cap, H, 4]
    const StateT* __restrict__ conv_in_all,      // optional [n_gdp_layers, T_cap, d_tot]
    const int32_t* __restrict__ d_n_commit,      // optional [1] (nullptr -> host_n_commit)
    int n_gdp_layers, int T_cap, int H, int d_tot, int host_n_commit
) {
    static_assert(DK == 128 && DV == 64 && P_HH == 3, "gdp_commit_linear_all_layers requires Dk=128, Dv=64, P=3");
    constexpr int DV_SLICE = 16;

    const int v_slice = static_cast<int>(blockIdx.x); // 0..3
    const int h       = static_cast<int>(blockIdx.y); // 0..H-1
    const int g       = static_cast<int>(blockIdx.z); // 0..n_gdp_layers-1
    if (h >= H || g >= n_gdp_layers) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int v_local = tid >> 4;
    const int k_grp   = tid & 15;
    const int v_base  = v_slice * DV_SLICE;
    const int v_row   = v_base + v_local;

    nemo_pdl_wait();

    int nc = (d_n_commit != nullptr) ? __ldg(d_n_commit) : host_n_commit;
    if (nc > T_cap) nc = T_cap;
    if (nc > kSamGdpMaxT) nc = kSamGdpMaxT;
    if (nc <= 0) {
        nemo_pdl_trigger();
        return;
    }

    __shared__ alignas(16) float sh_k[P_HH][DK];       // 1,536 B
    __shared__ alignas(16) float sh_v[P_HH][DV_SLICE]; //   192 B
    __shared__ alignas(16) float sh_bd[4];             //    16 B

    float* S_live = S_live_ptrs[g];
    const size_t row_s_off = (static_cast<size_t>(h) * DV + v_row) * DK + k_grp * 4;
    float4 s0 = *reinterpret_cast<const float4*>(S_live + row_s_off + 0);
    float4 s1 = *reinterpret_cast<const float4*>(S_live + row_s_off + 64);

    const size_t k_layer_stride  = static_cast<size_t>(T_cap) * H * P_HH * DK;
    const size_t v_layer_stride  = static_cast<size_t>(T_cap) * H * P_HH * DV;
    const size_t bd_layer_stride = static_cast<size_t>(T_cap) * H * 4;

    const CommitKvT* k_g  = k_norm_all + static_cast<size_t>(g) * k_layer_stride;
    const CommitKvT* v_g  = v_tilde_all + static_cast<size_t>(g) * v_layer_stride;
    const float*     bd_g = beta_decay_all + static_cast<size_t>(g) * bd_layer_stride;

    for (int step = 0; step < nc; ++step) {
        const CommitKvT* kn_base = k_g + (static_cast<size_t>(step) * H + h) * P_HH * DK;
        if (tid < (P_HH * DK) / 4) {
            const int p  = tid >> 5;
            const int c0 = (tid & 31) * 4;
            if constexpr (std::is_same_v<CommitKvT, float>) {
                *reinterpret_cast<float4*>(&sh_k[p][c0]) = __ldg(reinterpret_cast<const float4*>(kn_base + tid * 4));
            } else if constexpr (std::is_same_v<CommitKvT, __half>) {
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kn_base + tid * 4));
                const auto* h2  = reinterpret_cast<const __half2*>(&raw);
                const float2 f0 = __half22float2(h2[0]);
                const float2 f1 = __half22float2(h2[1]);
                *reinterpret_cast<float4*>(&sh_k[p][c0]) = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kn_base + tid * 4));
                const auto* b2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 f0 = __bfloat1622float2(b2[0]);
                const float2 f1 = __bfloat1622float2(b2[1]);
                *reinterpret_cast<float4*>(&sh_k[p][c0]) = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
        }
        if (tid < P_HH * DV_SLICE) {
            const int p  = tid >> 4;
            const int vl = tid & 15;
            sh_v[p][vl] = to_f32(__ldg(v_g + ((static_cast<size_t>(step) * H + h) * P_HH + p) * DV + v_base + vl));
        }
        if (tid < 4) {
            sh_bd[tid] = __ldg(bd_g + (static_cast<size_t>(step) * H + h) * 4 + tid);
        }
        __syncthreads();

        const float decay = sh_bd[3];
        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;

        #pragma unroll
        for (int p = 0; p < P_HH; ++p) {
            const float* kp = sh_k[p] + k_grp * 4;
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

            const float delta = (sh_v[p][v_local] - pred) * sh_bd[p];
            s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
            s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
            s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
            s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
        }
        if (step + 1 < nc) __syncthreads();
    }

    *reinterpret_cast<float4*>(S_live + row_s_off + 0)  = s0;
    *reinterpret_cast<float4*>(S_live + row_s_off + 64) = s1;

    if (conv_live_ptrs != nullptr && conv_in_all != nullptr && d_tot > 0) {
        StateT* conv_live = conv_live_ptrs[g];
        if (conv_live != nullptr) {
            const StateT* conv_in_g = conv_in_all + static_cast<size_t>(g) * T_cap * d_tot;
            const int layer_tid     = (h * 4 + v_slice) * 256 + tid;
            const int layer_stride  = H * 4 * 256;
            for (int c = layer_tid; c < d_tot; c += layer_stride) {
                StateT ns0, ns1, ns2;
                if (nc >= 3) {
                    ns0 = __ldg(conv_in_g + static_cast<size_t>(nc - 3) * d_tot + c);
                    ns1 = __ldg(conv_in_g + static_cast<size_t>(nc - 2) * d_tot + c);
                    ns2 = __ldg(conv_in_g + static_cast<size_t>(nc - 1) * d_tot + c);
                } else if (nc == 2) {
                    ns0 = conv_live[static_cast<size_t>(2) * d_tot + c];
                    ns1 = __ldg(conv_in_g + static_cast<size_t>(0) * d_tot + c);
                    ns2 = __ldg(conv_in_g + static_cast<size_t>(1) * d_tot + c);
                } else {
                    ns0 = conv_live[static_cast<size_t>(1) * d_tot + c];
                    ns1 = conv_live[static_cast<size_t>(2) * d_tot + c];
                    ns2 = __ldg(conv_in_g + static_cast<size_t>(0) * d_tot + c);
                }
                conv_live[static_cast<size_t>(0) * d_tot + c] = ns0;
                conv_live[static_cast<size_t>(1) * d_tot + c] = ns1;
                conv_live[static_cast<size_t>(2) * d_tot + c] = ns2;
            }
        }
    }

    nemo_pdl_trigger();
}

template <typename CommitKvT = float, typename StateT = __nv_bfloat16>
inline void gdp_commit_linear_all_layers(
    float* const* S_live_ptrs,
    StateT* const* conv_live_ptrs,
    const GdpTreeCommitCache<CommitKvT, StateT>& cache,
    const int32_t* d_n_commit,
    int host_n_commit,
    cudaStream_t stream = nullptr
) {
    if (cache.n_layers <= 0 || cache.H <= 0 || cache.T_cap <= 0) return;
    nemo_launch_pdl(
        dim3(4, cache.H, cache.n_layers), dim3(256), 0, stream,
        gdp_commit_linear_all_layers_kernel<CommitKvT, StateT, 128, 64, 3>,
        S_live_ptrs, conv_live_ptrs,
        cache.k_norm_all, cache.v_tilde_all, cache.beta_decay_all, cache.conv_in_all,
        d_n_commit, cache.n_layers, cache.T_cap, cache.H, cache.d_tot, host_n_commit);
}

// ============================================================================
// 7) Track D3b (`A7-v2`): DeepSelect v2 8-Token Micro-Page Cold-KV + StrideKV
//    - 8-token micro-page Hot-LRU layout (`Hkv=1`, `blk_shift=3`, `tok_shift=3`):
//        K8V8 (`4096 B/slot`, `16 f32/slot`):
//          K: `d_hot_kv + slot*4096 + sub*256`, V: `d_hot_kv + slot*4096 + 2048 + sub*256`
//          K_sc: `d_hot_sc[slot*16 + sub]`,     V_sc: `d_hot_sc[slot*16 + 8 + sub]`
//        K4V4 (`2048 B/slot`, `16 f32/slot`):
//          K: `d_hot_kv + slot*2048 + sub*128`, V: `d_hot_kv + slot*2048 + 1024 + sub*128`
//          K_sc: `d_hot_sc[slot*16 + sub]`,     V_sc: `d_hot_sc[slot*16 + 8 + sub]`
//    - 0 B spills / stack / lmem, <= 33 KiB static SMEM, 100% CUDA-Graph safe!
// ============================================================================

template <bool IS_K4V4, typename InT>
static __global__ __launch_bounds__(256, 2)
void nope_mqa_kv_scatter_cold8_kernel(
    const InT*     __restrict__ K_in,               // [T, 256]
    const InT*     __restrict__ V_in,               // [T, 256]
    uint8_t*       __restrict__ d_hot_kv,           // [hot_cap, 4096 or 2048]
    float*         __restrict__ d_hot_sc,           // [hot_cap, 16]
    const int32_t* __restrict__ d_scatter_phys_blk, // [T] physical Hot-LRU micro-page slot
    const int32_t* __restrict__ pos_ids,            // [T] logical token position
    int T
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255 (K8V8) or 0..127 active (K4V4)
    if (t >= T) return;

    const int pos       = __ldg(pos_ids + t);
    if (pos < 0) return;
    const int phys_slot = (d_scatter_phys_blk != nullptr) ? __ldg(d_scatter_phys_blk + t) : (pos >> 3);
    if (phys_slot < 0) return;

    const int sub = pos & 7;
    const size_t sc_base = static_cast<size_t>(phys_slot) * 16ULL;

    if constexpr (!IS_K4V4) {
        const float kf = to_f32(K_in[static_cast<size_t>(t) * 256ULL + tid]);
        const float vf = to_f32(V_in[static_cast<size_t>(t) * 256ULL + tid]);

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
                d_hot_sc[sc_base + sub]     = ksc;
                d_hot_sc[sc_base + 8 + sub] = vsc;
                sh_km[0] = 1.0f / ksc;
                sh_vm[0] = 1.0f / vsc;
            }
        }
        __syncthreads();
        const int kq = max(-127, min(127, __float2int_rn(kf * sh_km[0])));
        const int vq = max(-127, min(127, __float2int_rn(vf * sh_vm[0])));
        int8_t* k_dst = reinterpret_cast<int8_t*>(d_hot_kv + static_cast<size_t>(phys_slot) * 4096ULL)
                      + static_cast<size_t>(sub) * 256ULL;
        int8_t* v_dst = reinterpret_cast<int8_t*>(d_hot_kv + static_cast<size_t>(phys_slot) * 4096ULL + 2048ULL)
                      + static_cast<size_t>(sub) * 256ULL;
        k_dst[tid] = static_cast<int8_t>(kq);
        v_dst[tid] = static_cast<int8_t>(vq);
    } else {
        if (tid >= 128) return;
        const size_t src_off = static_cast<size_t>(t) * 256ULL + static_cast<size_t>(tid) * 2ULL;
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
                d_hot_sc[sc_base + sub]     = ksc;
                d_hot_sc[sc_base + 8 + sub] = vsc;
                sh_km[0] = 1.0f / ksc;
                sh_vm[0] = 1.0f / vsc;
            }
        }
        __syncthreads();
        const int qk0 = max(-7, min(7, __float2int_rn(k0 * sh_km[0]))) + 8;
        const int qk1 = max(-7, min(7, __float2int_rn(k1 * sh_km[0]))) + 8;
        const int qv0 = max(-7, min(7, __float2int_rn(v0 * sh_vm[0]))) + 8;
        const int qv1 = max(-7, min(7, __float2int_rn(v1 * sh_vm[0]))) + 8;
        uint8_t* k_dst = d_hot_kv + static_cast<size_t>(phys_slot) * 2048ULL + static_cast<size_t>(sub) * 128ULL;
        uint8_t* v_dst = d_hot_kv + static_cast<size_t>(phys_slot) * 2048ULL + 1024ULL + static_cast<size_t>(sub) * 128ULL;
        k_dst[tid] = static_cast<uint8_t>((qk0 & 0xF) | ((qk1 & 0xF) << 4));
        v_dst[tid] = static_cast<uint8_t>((qv0 & 0xF) | ((qv1 & 0xF) << 4));
    }
}

template <bool IS_K4V4, typename InT = __half>
inline void nope_mqa_kv_scatter_cold8(
    const InT* K_in, const InT* V_in,
    uint8_t* d_hot_kv, float* d_hot_sc,
    const int32_t* d_scatter_phys_blk, const int32_t* pos_ids,
    int T, cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    const int threads = IS_K4V4 ? 128 : 256;
    nope_mqa_kv_scatter_cold8_kernel<IS_K4V4, InT><<<T, threads, 0, stream>>>(
        K_in, V_in, d_hot_kv, d_hot_sc, d_scatter_phys_blk, pos_ids, T);
}

// 8-token micro-page Split-KV FlashDecode (`IS_K4V4=false`: K8V8, `IS_K4V4=true`: K4V4; supports Hq <= 16)
template <bool IS_K4V4, typename QInT>
static __global__ __launch_bounds__(512)
void nope_mqa_decode_cold8_split_kernel(
    const QInT*    __restrict__ Q,             // [T, Hq, 256]
    const uint8_t* __restrict__ d_hot_kv,      // [hot_cap, 4096 or 2048]
    const float*   __restrict__ d_hot_sc,      // [hot_cap, 16]
    const int32_t* __restrict__ d_blk_to_slot, // [max_blocks]
    int max_blocks,
    const int32_t* __restrict__ pos_ids,       // [T]
    const int32_t* __restrict__ sparse_idx,    // optional [T, topk]
    int topk, int n_splits,
    float*         __restrict__ part_m,        // [T, Hq, n_splits]
    float*         __restrict__ part_l,        // [T, Hq, n_splits]
    float*         __restrict__ part_o,        // [T, Hq, n_splits, 256]
    int T, int Hq, float scale
) {
    constexpr int D  = 256;
    constexpr int BK = 16;

    const int sp = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    if (t >= T || sp >= n_splits) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int hq   = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    constexpr int kSplitTile = 16;
    const int causal_len    = __ldg(pos_ids + t) + 1;
    const bool use_sparse   = (sparse_idx != nullptr) && (causal_len > topk);
    const int total_items   = use_sparse ? topk : causal_len;
    const int active_splits = min(n_splits, max(1, (total_items + kSplitTile - 1) / kSplitTile));

    if (sp >= active_splits) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    nemo_pdl_wait();

    const int chunk = (total_items + active_splits - 1) / active_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);

    if (beg >= end) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    float4 q_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    if (hq < Hq) {
        const QInT* qptr = Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
        q_lo = make_float4(to_f32(qptr[0]) * scale, to_f32(qptr[1]) * scale,
                           to_f32(qptr[2]) * scale, to_f32(qptr[3]) * scale);
        q_hi = make_float4(to_f32(qptr[4]) * scale, to_f32(qptr[5]) * scale,
                           to_f32(qptr[6]) * scale, to_f32(qptr[7]) * scale);
    }

    float4 o_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 o_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float   sh_K[BK][D];
    __shared__ float   sh_V[BK][D];
    __shared__ int32_t sh_slot[BK];
    __shared__ int32_t sh_sub[BK];

    const int32_t* srow = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;
    const uint64_t pol  = optc_l2_evict_first_policy();

    for (int base = beg; base < end; base += BK) {
        const int n_cur = min(BK, end - base);
        if (tid < BK) {
            int32_t slot = -1;
            int32_t sub  = -1;
            if (tid < n_cur) {
                const int32_t pos = use_sparse ? __ldg(srow + base + tid) : (base + tid);
                if (pos >= 0 && pos < causal_len) {
                    const int32_t blk = pos >> 3;
                    if (blk < max_blocks) {
                        slot = __ldg(d_blk_to_slot + blk);
                        if (slot >= 0) sub = pos & 7;
                    }
                }
            }
            sh_slot[tid] = slot;
            sh_sub[tid]  = sub;
        }
        __syncthreads();

        const int k_j = hq;
        const int sub = sh_sub[k_j];
        if (sub >= 0) {
            const int32_t phys_slot = sh_slot[k_j];
            const size_t sc_base = static_cast<size_t>(phys_slot) * 16ULL;
            const float ksc = __ldg(d_hot_sc + sc_base + sub);
            const float vsc = __ldg(d_hot_sc + sc_base + 8 + sub);
            const int d0 = lane * 8;
            if constexpr (!IS_K4V4) {
                const uint8_t* blk_p = d_hot_kv + static_cast<size_t>(phys_slot) * 4096ULL;
                const uint8_t* kp = blk_p + static_cast<size_t>(sub) * 256ULL + d0;
                const uint8_t* vp = blk_p + 2048ULL + static_cast<size_t>(sub) * 256ULL + d0;
                const uint2 kr = ldg_stream_u2(reinterpret_cast<const uint2*>(kp), pol);
                const uint2 vr = ldg_stream_u2(reinterpret_cast<const uint2*>(vp), pol);
                const char4 k0 = *reinterpret_cast<const char4*>(&kr.x);
                const char4 k1 = *reinterpret_cast<const char4*>(&kr.y);
                const char4 v0 = *reinterpret_cast<const char4*>(&vr.x);
                const char4 v1 = *reinterpret_cast<const char4*>(&vr.y);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) =
                    make_float4(k0.x * ksc, k0.y * ksc, k0.z * ksc, k0.w * ksc);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) =
                    make_float4(k1.x * ksc, k1.y * ksc, k1.z * ksc, k1.w * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) =
                    make_float4(v0.x * vsc, v0.y * vsc, v0.z * vsc, v0.w * vsc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) =
                    make_float4(v1.x * vsc, v1.y * vsc, v1.z * vsc, v1.w * vsc);
            } else {
                const int b0 = lane * 4;
                const uint8_t* blk_p = d_hot_kv + static_cast<size_t>(phys_slot) * 2048ULL;
                const uint32_t kw = ldg_stream_u32(reinterpret_cast<const uint32_t*>(blk_p + static_cast<size_t>(sub) * 128ULL + b0), pol);
                const uint32_t vw = ldg_stream_u32(reinterpret_cast<const uint32_t*>(blk_p + 1024ULL + static_cast<size_t>(sub) * 128ULL + b0), pol);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(
                    static_cast<float>(static_cast<int>((kw >> 0)  & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 4)  & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 8)  & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 12) & 0xFu) - 8) * ksc);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(
                    static_cast<float>(static_cast<int>((kw >> 16) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 20) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 24) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 28) & 0xFu) - 8) * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(
                    static_cast<float>(static_cast<int>((vw >> 0)  & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 4)  & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 8)  & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 12) & 0xFu) - 8) * vsc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(
                    static_cast<float>(static_cast<int>((vw >> 16) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 20) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 24) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 28) & 0xFu) - 8) * vsc);
            }
        }
        __syncthreads();

        if (hq < Hq) {
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (j >= n_cur || sh_sub[j] < 0) continue;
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
        }
        if (base + BK < end) __syncthreads();
    }

    if (hq < Hq) {
        const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
        if (lane == 0) { part_m[sp_idx] = m_i; part_l[sp_idx] = l_i; }
        float* op = part_o + sp_idx * D + lane * 8;
        *reinterpret_cast<float4*>(op + 0) = o_lo;
        *reinterpret_cast<float4*>(op + 4) = o_hi;
    }
    nemo_pdl_trigger();
}

template <bool IS_K4V4, typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode_cold8(
    const QInT* Q,
    const uint8_t* d_hot_kv, const float* d_hot_sc,
    const int32_t* d_blk_to_slot, int max_blocks,
    const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T, int Hq = 16, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hq > 16) return;
    int eff_splits = (T > 4 && n_splits > 64) ? 64 : n_splits;
    if (eff_splits > 256) eff_splits = 256;
    const NopeMqaDecodeScratch sc = nope_mqa_bind_decode_scratch(scratch, T, Hq, 256, eff_splits);
    dim3 g_sp(eff_splits, T);
    nemo_launch_pdl(
        g_sp, dim3(512), 0, stream,
        nope_mqa_decode_cold8_split_kernel<IS_K4V4, QInT>,
        Q, d_hot_kv, d_hot_sc, d_blk_to_slot, max_blocks,
        pos_ids, sparse_idx, topk, eff_splits,
        sc.part_m, sc.part_l, sc.part_o, T, Hq, scale);
    dim3 g_cb(Hq * 4, T);
    nemo_launch_pdl(
        g_cb, dim3(256), 0, stream,
        nope_mqa_decode_combine_adaptive_kernel<OutT, false>,
        sc.part_m, sc.part_l, sc.part_o,
        pos_ids, nullptr, nullptr,
        (sparse_idx != nullptr) ? 1 : 0, topk,
        out, T, Hq, eff_splits);
}

// 8-token micro-page Tree-DFlash2 Split-KV FlashDecode
template <bool IS_K4V4, typename QInT>
static __global__ __launch_bounds__(512)
void nope_mqa_decode_cold8_tree_split_kernel(
    const QInT*     __restrict__ Q,               // [T_cap, Hq, 256]
    const uint8_t*  __restrict__ d_hot_kv,        // [hot_cap, 4096 or 2048]
    const float*    __restrict__ d_hot_sc,        // [hot_cap, 16]
    const int32_t*  __restrict__ d_blk_to_slot,   // [max_blocks]
    int max_blocks,
    const int32_t*  __restrict__ d_anchor_pos,    // [1]
    const int32_t*  __restrict__ d_tree_depth,    // [T_cap]
    const uint32_t* __restrict__ d_ancestor_mask, // [T_cap]
    const int32_t*  __restrict__ d_tree_size,     // optional [1]
    const int32_t*  __restrict__ sparse_idx,      // optional [T_cap, topk]
    int topk, int n_splits,
    float*          __restrict__ part_m,          // [T_cap, Hq, n_splits]
    float*          __restrict__ part_l,          // [T_cap, Hq, n_splits]
    float*          __restrict__ part_o,          // [T_cap, Hq, n_splits, 256]
    int T_cap, int Hq, float scale
) {
    constexpr int D  = 256;
    constexpr int BK = 16;

    const int sp = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    if (t >= T_cap || sp >= n_splits) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int hq   = tid >> 5;
    const int lane = tid & 31;

    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;

    if (t >= T_eff) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    constexpr int kSplitTile = 16;
    const int P             = __ldg(d_anchor_pos);
    const uint32_t anc_mask = __ldg(d_ancestor_mask + t);
    const int valid_len     = P + __ldg(d_tree_depth + t) + 1;
    const int slot_limit    = P + T_eff;
    const bool use_sparse   = (sparse_idx != nullptr) && (valid_len > topk);
    const int total_items   = use_sparse ? topk : valid_len;
    const int active_splits = min(n_splits, max(1, (total_items + kSplitTile - 1) / kSplitTile));

    if (sp >= active_splits) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    nemo_pdl_wait();

    const int chunk = (total_items + active_splits - 1) / active_splits;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, total_items);

    if (beg >= end) {
        if (hq < Hq && lane == 0) {
            const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
            part_m[sp_idx] = -1e30f;
            part_l[sp_idx] = 0.0f;
        }
        nemo_pdl_trigger();
        return;
    }

    float4 q_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    if (hq < Hq) {
        const QInT* qptr = Q + (static_cast<size_t>(t) * Hq + hq) * D + lane * 8;
        q_lo = make_float4(to_f32(qptr[0]) * scale, to_f32(qptr[1]) * scale,
                           to_f32(qptr[2]) * scale, to_f32(qptr[3]) * scale);
        q_hi = make_float4(to_f32(qptr[4]) * scale, to_f32(qptr[5]) * scale,
                           to_f32(qptr[6]) * scale, to_f32(qptr[7]) * scale);
    }

    float4 o_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 o_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float   sh_K[BK][D];
    __shared__ float   sh_V[BK][D];
    __shared__ int32_t sh_slot[BK];
    __shared__ int32_t sh_sub[BK];

    const int32_t* srow = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;
    const uint64_t pol  = optc_l2_evict_first_policy();

    for (int base = beg; base < end; base += BK) {
        const int n_cur = min(BK, end - base);
        if (tid < BK) {
            int32_t slot = -1;
            int32_t sub  = -1;
            if (tid < n_cur) {
                const int idx = base + tid;
                int32_t pos = -1;
                if (use_sparse) {
                    pos = __ldg(srow + idx);
                    if (pos < 0 || pos >= slot_limit || !dsa_tree_slot_visible(pos, P, anc_mask)) pos = -1;
                } else {
                    if (idx < P) {
                        pos = idx;
                    } else {
                        const int j = nth_set_bit_u32(anc_mask, idx - P);
                        pos = (j >= 0 && (P + j) < slot_limit) ? (P + j) : -1;
                    }
                }
                if (pos >= 0) {
                    const int32_t blk = pos >> 3;
                    if (blk < max_blocks) {
                        slot = __ldg(d_blk_to_slot + blk);
                        if (slot >= 0) sub = pos & 7;
                    }
                }
            }
            sh_slot[tid] = slot;
            sh_sub[tid]  = sub;
        }
        __syncthreads();

        const int k_j = hq;
        const int sub = sh_sub[k_j];
        if (sub >= 0) {
            const int32_t phys_slot = sh_slot[k_j];
            const size_t sc_base = static_cast<size_t>(phys_slot) * 16ULL;
            const float ksc = __ldg(d_hot_sc + sc_base + sub);
            const float vsc = __ldg(d_hot_sc + sc_base + 8 + sub);
            const int d0 = lane * 8;
            if constexpr (!IS_K4V4) {
                const uint8_t* blk_p = d_hot_kv + static_cast<size_t>(phys_slot) * 4096ULL;
                const uint2 kr = ldg_stream_u2(reinterpret_cast<const uint2*>(blk_p + static_cast<size_t>(sub) * 256ULL + d0), pol);
                const uint2 vr = ldg_stream_u2(reinterpret_cast<const uint2*>(blk_p + 2048ULL + static_cast<size_t>(sub) * 256ULL + d0), pol);
                const char4 k0 = *reinterpret_cast<const char4*>(&kr.x);
                const char4 k1 = *reinterpret_cast<const char4*>(&kr.y);
                const char4 v0 = *reinterpret_cast<const char4*>(&vr.x);
                const char4 v1 = *reinterpret_cast<const char4*>(&vr.y);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) =
                    make_float4(k0.x * ksc, k0.y * ksc, k0.z * ksc, k0.w * ksc);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) =
                    make_float4(k1.x * ksc, k1.y * ksc, k1.z * ksc, k1.w * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) =
                    make_float4(v0.x * vsc, v0.y * vsc, v0.z * vsc, v0.w * vsc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) =
                    make_float4(v1.x * vsc, v1.y * vsc, v1.z * vsc, v1.w * vsc);
            } else {
                const int b0 = lane * 4;
                const uint8_t* blk_p = d_hot_kv + static_cast<size_t>(phys_slot) * 2048ULL;
                const uint32_t kw = ldg_stream_u32(reinterpret_cast<const uint32_t*>(blk_p + static_cast<size_t>(sub) * 128ULL + b0), pol);
                const uint32_t vw = ldg_stream_u32(reinterpret_cast<const uint32_t*>(blk_p + 1024ULL + static_cast<size_t>(sub) * 128ULL + b0), pol);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 0]) = make_float4(
                    static_cast<float>(static_cast<int>((kw >> 0)  & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 4)  & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 8)  & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 12) & 0xFu) - 8) * ksc);
                *reinterpret_cast<float4*>(&sh_K[k_j][d0 + 4]) = make_float4(
                    static_cast<float>(static_cast<int>((kw >> 16) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 20) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 24) & 0xFu) - 8) * ksc,
                    static_cast<float>(static_cast<int>((kw >> 28) & 0xFu) - 8) * ksc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 0]) = make_float4(
                    static_cast<float>(static_cast<int>((vw >> 0)  & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 4)  & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 8)  & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 12) & 0xFu) - 8) * vsc);
                *reinterpret_cast<float4*>(&sh_V[k_j][d0 + 4]) = make_float4(
                    static_cast<float>(static_cast<int>((vw >> 16) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 20) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 24) & 0xFu) - 8) * vsc,
                    static_cast<float>(static_cast<int>((vw >> 28) & 0xFu) - 8) * vsc);
            }
        }
        __syncthreads();

        if (hq < Hq) {
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (j >= n_cur || sh_sub[j] < 0) continue;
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
        }
        if (base + BK < end) __syncthreads();
    }

    if (hq < Hq) {
        const size_t sp_idx = (static_cast<size_t>(t) * Hq + hq) * n_splits + sp;
        if (lane == 0) { part_m[sp_idx] = m_i; part_l[sp_idx] = l_i; }
        float* op = part_o + sp_idx * D + lane * 8;
        *reinterpret_cast<float4*>(op + 0) = o_lo;
        *reinterpret_cast<float4*>(op + 4) = o_hi;
    }
    nemo_pdl_trigger();
}

template <typename TreePlanT, bool IS_K4V4, typename QInT = __half, typename OutT = __half>
inline void nope_mqa_decode_cold8_tree_plan(
    const QInT* Q,
    const uint8_t* d_hot_kv, const float* d_hot_sc,
    const int32_t* d_blk_to_slot, int max_blocks,
    const TreePlanT* d_plan,
    const int32_t* sparse_idx, int topk,
    void* scratch, OutT* out,
    int T_cap, int Hq = 16, int n_splits = kNopeMqaDecodeSplits,
    float scale = 0.0625f,
    cudaStream_t stream = nullptr
) {
    if (T_cap <= 0 || Hq <= 0 || Hq > 16) return;
    int eff_splits = (T_cap > 4 && n_splits > 64) ? 64 : n_splits;
    if (eff_splits > 256) eff_splits = 256;
    const int32_t*  d_anchor_pos    = tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, kv_slot));
    const int32_t*  d_tree_depth    = tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, depth));
    const uint32_t* d_ancestor_mask = tree_plan_field_ptr<uint32_t>(d_plan, offsetof(TreePlanT, ancestor_mask));
    const int32_t*  d_tree_size     = tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size));
    const NopeMqaDecodeScratch sc   = nope_mqa_bind_decode_scratch(scratch, T_cap, Hq, 256, eff_splits);
    dim3 g_sp(eff_splits, T_cap);
    nemo_launch_pdl(
        g_sp, dim3(512), 0, stream,
        nope_mqa_decode_cold8_tree_split_kernel<IS_K4V4, QInT>,
        Q, d_hot_kv, d_hot_sc, d_blk_to_slot, max_blocks,
        d_anchor_pos, d_tree_depth, d_ancestor_mask, d_tree_size,
        sparse_idx, topk, eff_splits,
        sc.part_m, sc.part_l, sc.part_o, T_cap, Hq, scale);
    dim3 g_cb(Hq * 4, T_cap);
    nemo_launch_pdl(
        g_cb, dim3(256), 0, stream,
        nope_mqa_decode_combine_adaptive_kernel<OutT, true>,
        sc.part_m, sc.part_l, sc.part_o,
        d_anchor_pos, d_tree_depth, d_tree_size,
        (sparse_idx != nullptr) ? 1 : 0, topk,
        out, T_cap, Hq, eff_splits);
}

// 8-token micro-page Tensor-Core Prefill (`m16n8k16`, K8V8 & K4V4, <= 28.4 KiB SMEM, 0 B spills!)
template <bool IS_K4V4, typename QInT, typename OutT>
static __global__ __launch_bounds__(128)
void nope_mqa_prefill_cold8_tc_kernel(
    const QInT*    __restrict__ Q,             // [T, Hq, 256]
    const uint8_t* __restrict__ d_hot_kv,      // [hot_cap, 4096 or 2048]
    const float*   __restrict__ d_hot_sc,      // [hot_cap, 16]
    const int32_t* __restrict__ d_blk_to_slot, // [max_blocks]
    int max_blocks,
    const int32_t* __restrict__ pos_ids,       // [T]
    const int32_t* __restrict__ sparse_idx,    // optional [T, topk]
    int topk,
    OutT*          __restrict__ out,           // [T, Hq, 256]
    int T, int Hq, float scale,
    const uint8_t* __restrict__ d_host_kv_uva = nullptr, // optional [max_blocks, 4096 or 2048] fallback on Hot-LRU miss
    const float*   __restrict__ d_host_sc_uva = nullptr  // optional [max_blocks, 16] fallback on Hot-LRU miss
) {
    constexpr int HQ_MAX = 16;
    constexpr int D      = 256;
    constexpr int BK     = 16;
    constexpr int D_PAD  = 264;

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tr   = lane & 3;

    const int causal_len  = __ldg(pos_ids + t) + 1;
    const bool use_sparse = (sparse_idx != nullptr) && (causal_len > topk);
    const int total_items = use_sparse ? topk : causal_len;
    const int32_t* srow   = use_sparse ? (sparse_idx + static_cast<size_t>(t) * topk) : nullptr;

    __shared__ __half  sh_Q[HQ_MAX][D_PAD];
    __shared__ __half  sh_K[BK][D_PAD];
    __shared__ __half  sh_V[BK][D_PAD];
    __shared__ float   sh_S[2][HQ_MAX][BK];
    __shared__ __half  sh_P[HQ_MAX][BK];
    __shared__ float   sh_m[HQ_MAX];
    __shared__ float   sh_l[HQ_MAX];
    __shared__ float   sh_alpha[HQ_MAX];
    __shared__ int32_t sh_slot[BK];
    __shared__ int32_t sh_sub[BK];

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

    auto unpack8_u4 = [](uint32_t packed, float sc) -> uint4 {
        uint4 out_u4;
        auto* h2 = reinterpret_cast<__half2*>(&out_u4);
        h2[0] = __floats2half2_rn(static_cast<float>(static_cast<int>((packed >>  0) & 0xFu) - 8) * sc,
                                  static_cast<float>(static_cast<int>((packed >>  4) & 0xFu) - 8) * sc);
        h2[1] = __floats2half2_rn(static_cast<float>(static_cast<int>((packed >>  8) & 0xFu) - 8) * sc,
                                  static_cast<float>(static_cast<int>((packed >> 12) & 0xFu) - 8) * sc);
        h2[2] = __floats2half2_rn(static_cast<float>(static_cast<int>((packed >> 16) & 0xFu) - 8) * sc,
                                  static_cast<float>(static_cast<int>((packed >> 20) & 0xFu) - 8) * sc);
        h2[3] = __floats2half2_rn(static_cast<float>(static_cast<int>((packed >> 24) & 0xFu) - 8) * sc,
                                  static_cast<float>(static_cast<int>((packed >> 28) & 0xFu) - 8) * sc);
        return out_u4;
    };

    auto unpack8_i8 = [](uint2 packed, float sc) -> uint4 {
        const char4 c0 = *reinterpret_cast<const char4*>(&packed.x);
        const char4 c1 = *reinterpret_cast<const char4*>(&packed.y);
        uint4 out_u4;
        auto* h2 = reinterpret_cast<__half2*>(&out_u4);
        h2[0] = __floats2half2_rn(c0.x * sc, c0.y * sc);
        h2[1] = __floats2half2_rn(c0.z * sc, c0.w * sc);
        h2[2] = __floats2half2_rn(c1.x * sc, c1.y * sc);
        h2[3] = __floats2half2_rn(c1.z * sc, c1.w * sc);
        return out_u4;
    };

    for (int base = 0; base < total_items; base += BK) {
        const int n_cur = min(BK, total_items - base);
        if (tid < BK) {
            int32_t slot = -1;
            int32_t sub  = -1;
            if (tid < n_cur) {
                const int32_t pos = use_sparse ? __ldg(srow + base + tid) : (base + tid);
                if (pos >= 0 && pos < causal_len) {
                    const int32_t blk = pos >> 3;
                    if (blk < max_blocks) {
                        if (d_blk_to_slot != nullptr) {
                            slot = __ldg(d_blk_to_slot + blk);
                            if (slot >= 0) {
                                sub = pos & 7;
                            } else if (d_host_kv_uva != nullptr) {
                                // Encode direct Host-RAM UVA fallback as `-(blk + 2)` (< -1) -> zero CLOCK thrash!
                                slot = -(blk + 2);
                                sub  = pos & 7;
                            }
                        } else if (d_host_kv_uva == nullptr) {
                            // Row-Major `layer_prefill` direct linear GPU pool (`slot == blk`, 0 UVA readbacks!)
                            slot = blk;
                            sub  = pos & 7;
                        }
                    }
                }
            }
            sh_slot[tid] = slot;
            sh_sub[tid]  = sub;
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx8  = tid + p * 128;
            const int j     = idx8 >> 5;
            const int w_idx = idx8 & 31;
            const int d0    = w_idx << 3;
            const int sub   = sh_sub[j];
            if (sub >= 0) {
                const int32_t raw_slot = sh_slot[j];
                const bool use_uva     = (raw_slot < 0);
                const int32_t phys_idx = use_uva ? (-raw_slot - 2) : raw_slot;
                const uint8_t* kv_base = use_uva ? d_host_kv_uva : d_hot_kv;
                const float*   sc_ptr  = use_uva ? d_host_sc_uva : d_hot_sc;
                const size_t sc_base   = static_cast<size_t>(phys_idx) * 16ULL;
                const float ksc = __ldg(sc_ptr + sc_base + sub);
                const float vsc = __ldg(sc_ptr + sc_base + 8 + sub);
                if constexpr (!IS_K4V4) {
                    const uint8_t* blk_p = kv_base + static_cast<size_t>(phys_idx) * 4096ULL;
                    const uint2 kw = *reinterpret_cast<const uint2*>(blk_p + static_cast<size_t>(sub) * 256ULL + d0);
                    const uint2 vw = *reinterpret_cast<const uint2*>(blk_p + 2048ULL + static_cast<size_t>(sub) * 256ULL + d0);
                    *reinterpret_cast<uint4*>(&sh_K[j][d0]) = unpack8_i8(kw, ksc);
                    *reinterpret_cast<uint4*>(&sh_V[j][d0]) = unpack8_i8(vw, vsc);
                } else {
                    const uint8_t* blk_p = kv_base + static_cast<size_t>(phys_idx) * 2048ULL;
                    const uint32_t kw = *reinterpret_cast<const uint32_t*>(blk_p + static_cast<size_t>(sub) * 128ULL + w_idx * 4);
                    const uint32_t vw = *reinterpret_cast<const uint32_t*>(blk_p + 1024ULL + static_cast<size_t>(sub) * 128ULL + w_idx * 4);
                    *reinterpret_cast<uint4*>(&sh_K[j][d0]) = unpack8_u4(kw, ksc);
                    *reinterpret_cast<uint4*>(&sh_V[j][d0]) = unpack8_u4(vw, vsc);
                }
            } else {
                *reinterpret_cast<uint4*>(&sh_K[j][d0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_V[j][d0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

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

        if (tid < HQ_MAX) {
            const int row = tid;
            float m_old = sh_m[row];
            float m_new = m_old;
            #pragma unroll
            for (int j = 0; j < BK; ++j) {
                if (sh_sub[j] >= 0) {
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
                if (sh_sub[j] >= 0) {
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

template <bool IS_K4V4, typename QInT = __half, typename OutT = __half>
inline void nope_mqa_prefill_cold8(
    const QInT* Q,
    const uint8_t* d_hot_kv, const float* d_hot_sc,
    const int32_t* d_blk_to_slot, int max_blocks,
    const int32_t* pos_ids,
    const int32_t* sparse_idx, int topk,
    OutT* out,
    int T, int Hq = 16, float scale = 0.0625f,
    cudaStream_t stream = nullptr,
    const uint8_t* d_host_kv_uva = nullptr,
    const float* d_host_sc_uva = nullptr
) {
    if (T <= 0 || Hq <= 0 || Hq > 16) return;
    nope_mqa_prefill_cold8_tc_kernel<IS_K4V4, QInT, OutT><<<T, 128, 0, stream>>>(
        Q, d_hot_kv, d_hot_sc, d_blk_to_slot, max_blocks,
        pos_ids, sparse_idx, topk, out, T, Hq, scale, d_host_kv_uva, d_host_sc_uva);
}

// Row-Major `layer_prefill`: 32-CTA coalesced linear GPU pool -> Host-RAM UVA async flush
// (`Hkv=1`, 8-tok micro-pages: K8V8 4096 B = 256 uint4s, K4V4 2048 B = 128 uint4s, 16 f32 scales; 0 B spills!)
static __global__ __launch_bounds__(128, 4)
void nemo_flush_linear_kv_to_uva_kernel(
    const uint8_t* __restrict__ d_linear_kv,   // [group_blks, kv_blk_bytes]
    const float*   __restrict__ d_linear_sc,   // [group_blks, sc_floats]
    uint8_t*       __restrict__ d_host_kv_uva, // [max_blocks, kv_blk_bytes]
    float*         __restrict__ d_host_sc_uva, // [max_blocks, sc_floats]
    int blk_beg, int blk_end, int kv_blk_bytes, int sc_floats
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int n_u4 = kv_blk_bytes >> 4;
    for (int blk = blk_beg + static_cast<int>(blockIdx.x); blk < blk_end; blk += static_cast<int>(gridDim.x)) {
        const size_t kv_off = static_cast<size_t>(blk) * static_cast<size_t>(kv_blk_bytes);
        const uint4* src4   = reinterpret_cast<const uint4*>(d_linear_kv + kv_off);
        uint4*       dst4   = reinterpret_cast<uint4*>(d_host_kv_uva + kv_off);
        for (int u = tid; u < n_u4; u += 128) {
            dst4[u] = src4[u];
        }
        if (sc_floats > 0 && tid < sc_floats && d_linear_sc != nullptr && d_host_sc_uva != nullptr) {
            const size_t sc_off = static_cast<size_t>(blk) * static_cast<size_t>(sc_floats);
            d_host_sc_uva[sc_off + tid] = d_linear_sc[sc_off + tid];
        }
    }
}

// 8-token micro-page Tree-DFlash2 Winning-Path Compaction across all QSA layers!
// Active tail micro-pages [P>>3 .. (P+31)>>3] are pinned in Hot-LRU during tree verify+commit,
// so src_slot & dst_slot are 100% VRAM-local; marks dst_slot dirty for future UVA eviction.
template <bool IS_K4V4>
static __global__ __launch_bounds__(256, 2)
void nope_mqa_compact_tree_kv_cold8_all_layers_kernel(
    uint8_t* const*       __restrict__ d_hot_kv_ptrs,        // [n_qsa_layers]
    float* const*         __restrict__ d_hot_sc_ptrs,        // [n_qsa_layers]
    const int32_t* const* __restrict__ d_blk_to_slot_ptrs,   // [n_qsa_layers]
    uint8_t* const*       __restrict__ d_slot_dirty_ptrs,    // optional [n_qsa_layers]
    uint8_t* const*       __restrict__ K_idx_pages_fp8_ptrs, // optional [n_qsa_layers]
    uint8_t* const*       __restrict__ K_idx_scales_ue8_ptrs,// optional [n_qsa_layers]
    __half* const*        __restrict__ K_idx_pages_f16_ptrs, // optional [n_qsa_layers]
    const int32_t*        __restrict__ page_table,           // [max_pages] for K_idx
    const int32_t*        __restrict__ d_win_path,           // [nc]
    const int32_t*        __restrict__ d_n_commit,           // optional [1]
    const int32_t*        __restrict__ d_anchor_pos,         // optional [1] pre-commit P
    int n_qsa_layers, int max_blocks, int host_n_commit, int host_anchor_pos
) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= n_qsa_layers) return;
    const int tid = static_cast<int>(threadIdx.x);

    nemo_pdl_wait();

    int nc = (d_n_commit != nullptr) ? __ldg(d_n_commit) : host_n_commit;
    if (nc > kTreeDFlashMaxNodes) nc = kTreeDFlashMaxNodes;
    if (nc <= 0) {
        nemo_pdl_trigger();
        return;
    }
    const int P = (d_anchor_pos != nullptr) ? __ldg(d_anchor_pos) : host_anchor_pos;

    __shared__ alignas(16) int32_t sh_win[kTreeDFlashMaxNodes];
    if (tid < nc) sh_win[tid] = __ldg(d_win_path + tid);
    __syncthreads();

    uint8_t*       hot_kv   = (d_hot_kv_ptrs != nullptr)         ? d_hot_kv_ptrs[q]         : nullptr;
    float*         hot_sc   = (d_hot_sc_ptrs != nullptr)         ? d_hot_sc_ptrs[q]         : nullptr;
    const int32_t* b2s      = (d_blk_to_slot_ptrs != nullptr)    ? d_blk_to_slot_ptrs[q]    : nullptr;
    uint8_t*       dirty    = (d_slot_dirty_ptrs != nullptr)     ? d_slot_dirty_ptrs[q]     : nullptr;
    uint8_t*       Kifp8    = (K_idx_pages_fp8_ptrs != nullptr)  ? K_idx_pages_fp8_ptrs[q]  : nullptr;
    uint8_t*       Kis8     = (K_idx_scales_ue8_ptrs != nullptr) ? K_idx_scales_ue8_ptrs[q] : nullptr;
    __half*        Kif16    = (K_idx_pages_f16_ptrs != nullptr)  ? K_idx_pages_f16_ptrs[q]  : nullptr;

    for (int k = 0; k < nc; ++k) {
        const int src_pos = P + sh_win[k];
        const int dst_pos = P + k;
        if (src_pos == dst_pos) continue;

        if (hot_kv != nullptr && hot_sc != nullptr && b2s != nullptr) {
            const int src_blk = src_pos >> 3;
            const int dst_blk = dst_pos >> 3;
            if (src_blk >= 0 && src_blk < max_blocks && dst_blk >= 0 && dst_blk < max_blocks) {
                const int src_slot = __ldg(b2s + src_blk);
                const int dst_slot = __ldg(b2s + dst_blk);
                if (src_slot >= 0 && dst_slot >= 0) {
                    const int src_sub = src_pos & 7;
                    const int dst_sub = dst_pos & 7;
                    if constexpr (!IS_K4V4) {
                        if (tid < 16) {
                            const uint8_t* sp = hot_kv + static_cast<size_t>(src_slot) * 4096ULL;
                            uint8_t*       dp = hot_kv + static_cast<size_t>(dst_slot) * 4096ULL;
                            reinterpret_cast<uint4*>(dp + static_cast<size_t>(dst_sub) * 256ULL)[tid] =
                                reinterpret_cast<const uint4*>(sp + static_cast<size_t>(src_sub) * 256ULL)[tid];
                            reinterpret_cast<uint4*>(dp + 2048ULL + static_cast<size_t>(dst_sub) * 256ULL)[tid] =
                                reinterpret_cast<const uint4*>(sp + 2048ULL + static_cast<size_t>(src_sub) * 256ULL)[tid];
                        }
                    } else {
                        if (tid < 8) {
                            const uint8_t* sp = hot_kv + static_cast<size_t>(src_slot) * 2048ULL;
                            uint8_t*       dp = hot_kv + static_cast<size_t>(dst_slot) * 2048ULL;
                            reinterpret_cast<uint4*>(dp + static_cast<size_t>(dst_sub) * 128ULL)[tid] =
                                reinterpret_cast<const uint4*>(sp + static_cast<size_t>(src_sub) * 128ULL)[tid];
                            reinterpret_cast<uint4*>(dp + 1024ULL + static_cast<size_t>(dst_sub) * 128ULL)[tid] =
                                reinterpret_cast<const uint4*>(sp + 1024ULL + static_cast<size_t>(src_sub) * 128ULL)[tid];
                        }
                    }
                    if (tid == 0) {
                        const size_t s_sc = static_cast<size_t>(src_slot) * 16ULL;
                        const size_t d_sc = static_cast<size_t>(dst_slot) * 16ULL;
                        hot_sc[d_sc + dst_sub]     = hot_sc[s_sc + src_sub];
                        hot_sc[d_sc + 8 + dst_sub] = hot_sc[s_sc + 8 + src_sub];
                        if (dirty != nullptr) dirty[dst_slot] = 1;
                    }
                }
            }
        }

        if (page_table != nullptr) {
            const size_t src_tok = static_cast<size_t>(__ldg(page_table + (src_pos >> 9))) * 512ULL + (src_pos & 511);
            const size_t dst_tok = static_cast<size_t>(__ldg(page_table + (dst_pos >> 9))) * 512ULL + (dst_pos & 511);
            if (Kifp8 != nullptr && tid < 8) {
                reinterpret_cast<uint4*>(Kifp8 + dst_tok * 128ULL)[tid] =
                    reinterpret_cast<const uint4*>(Kifp8 + src_tok * 128ULL)[tid];
            }
            if (Kis8 != nullptr && tid == 0) {
                Kis8[dst_tok] = Kis8[src_tok];
            }
            if (Kif16 != nullptr && tid < 16) {
                reinterpret_cast<uint4*>(Kif16 + dst_tok * 128ULL)[tid] =
                    reinterpret_cast<const uint4*>(Kif16 + src_tok * 128ULL)[tid];
            }
        }
        __syncthreads();
    }

    nemo_pdl_trigger();
}

template <bool IS_K4V4>
inline void nope_mqa_compact_tree_kv_cold8_all_layers(
    uint8_t* const* d_hot_kv_ptrs, float* const* d_hot_sc_ptrs,
    const int32_t* const* d_blk_to_slot_ptrs, uint8_t* const* d_slot_dirty_ptrs,
    uint8_t* const* K_idx_pages_fp8_ptrs, uint8_t* const* K_idx_scales_ue8_ptrs,
    __half* const* K_idx_pages_f16_ptrs,
    const int32_t* page_table,
    const int32_t* d_win_path, const int32_t* d_n_commit, const int32_t* d_anchor_pos,
    int n_qsa_layers, int max_blocks, int host_n_commit = 0, int host_anchor_pos = 0,
    cudaStream_t stream = nullptr
) {
    if (n_qsa_layers <= 0) return;
    nemo_launch_pdl(
        dim3(n_qsa_layers), dim3(256), 0, stream,
        nope_mqa_compact_tree_kv_cold8_all_layers_kernel<IS_K4V4>,
        d_hot_kv_ptrs, d_hot_sc_ptrs, d_blk_to_slot_ptrs, d_slot_dirty_ptrs,
        K_idx_pages_fp8_ptrs, K_idx_scales_ue8_ptrs, K_idx_pages_f16_ptrs,
        page_table, d_win_path, d_n_commit, d_anchor_pos,
        n_qsa_layers, max_blocks, host_n_commit, host_anchor_pos);
}

// Quantize Nano FP16 Q_idx [bs, 4, 128] + W_idx [bs, 4] -> FP8 E4M3 [bs, 4, 128] + q_w_eff [bs, 4] FP32
// (0-bit exact match with `dsa_indexer_score_fp8_t1_kernel` for `deepselect_v2_score_resident_fp8`!)
// Also computes optional `d_row_lens[b] = pos_ids[b] + 1` (or `P + T_eff` when `d_tree_size != nullptr`).
static __global__ __launch_bounds__(128, 4)
void nemo_quant_q_idx_fp8_kernel(
    const __half*  __restrict__ q_idx,       // [bs, 4, 128]
    const __half*  __restrict__ w_idx,       // [bs, 4]
    uint8_t*       __restrict__ q_fp8_out,   // [bs, 4, 128]
    float*         __restrict__ q_weff_out,  // [bs, 4]
    const int32_t* __restrict__ d_pos_ids,   // optional [bs] (or &d_plan->kv_slot[0] when tree)
    const int32_t* __restrict__ d_tree_size, // optional [1]
    int32_t*       __restrict__ d_row_lens,  // optional [bs]
    int bs, float weight_scale
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= bs) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..127 (4 warps x 32 lanes = 4 heads x 128 dims!)
    const int h    = tid >> 5;
    const int lane = tid & 31;

    const __half* qptr = q_idx + (static_cast<size_t>(b) * 4ULL + h) * 128ULL;
    const int c = lane * 4;
    const float q0 = __half2float(qptr[c + 0]);
    const float q1 = __half2float(qptr[c + 1]);
    const float q2 = __half2float(qptr[c + 2]);
    const float q3 = __half2float(qptr[c + 3]);
    float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t q_ue8 = ue8m0_ceil_exp_from_amax_e4m3(amax);
    const float   q_inv = ue8m0_inv_to_f32(q_ue8);
    *reinterpret_cast<uint32_t*>(q_fp8_out + (static_cast<size_t>(b) * 4ULL + h) * 128ULL + c) =
        f32x4_to_e4m3x4_u32(q0 * q_inv, q1 * q_inv, q2 * q_inv, q3 * q_inv);
    if (lane == 0) {
        q_weff_out[static_cast<size_t>(b) * 4ULL + h] =
            __half2float(w_idx[static_cast<size_t>(b) * 4ULL + h]) * weight_scale * ue8m0_to_f32(q_ue8);
    }
    if (tid == 0 && d_row_lens != nullptr && d_pos_ids != nullptr) {
        if (d_tree_size != nullptr) {
            int T_eff = __ldg(d_tree_size);
            if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;
            if (T_eff < 1) T_eff = 1;
            d_row_lens[b] = (b < T_eff) ? (__ldg(d_pos_ids) + T_eff) : 0;
        } else {
            d_row_lens[b] = __ldg(d_pos_ids + b) + 1;
        }
    }
}

inline void nemo_quant_q_idx_fp8(
    const __half* q_idx, const __half* w_idx,
    uint8_t* q_fp8_out, float* q_weff_out,
    const int32_t* d_pos_ids, const int32_t* d_tree_size, int32_t* d_row_lens,
    int bs, float weight_scale, cudaStream_t stream = nullptr
) {
    if (bs <= 0) return;
    nemo_quant_q_idx_fp8_kernel<<<bs, 128, 0, stream>>>(
        q_idx, w_idx, q_fp8_out, q_weff_out, d_pos_ids, d_tree_size, d_row_lens, bs, weight_scale);
}

// 0.5 FP16 Lerp for L-3/L-4 early NoPE DSA query (`d_idx_q = 0.5*d_idx_q + 0.5*d_idx_q_prev` when valid)
static __global__ __launch_bounds__(256, 4)
void nemo_lerp_q_idx_fp16_kernel(
    __half*        __restrict__ d_idx_q,
    const __half*  __restrict__ d_idx_q_prev,
    const uint8_t* __restrict__ d_valid,
    int n_elems
) {
    if (d_valid != nullptr && __ldg(d_valid) == 0) return;
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= n_elems) return;
    const float cur  = __half2float(d_idx_q[i]);
    const float prev = __half2float(__ldg(d_idx_q_prev + i));
    d_idx_q[i] = __float2half_rn(0.5f * (cur + prev));
}

inline void nemo_lerp_q_idx_fp16(
    __half* d_idx_q, const __half* d_idx_q_prev, const uint8_t* d_valid,
    int n_elems, cudaStream_t stream = nullptr
) {
    if (n_elems <= 0) return;
    nemo_lerp_q_idx_fp16_kernel<<<(n_elems + 255) / 256, 256, 0, stream>>>(
        d_idx_q, d_idx_q_prev, d_valid, n_elems);
}

// Save true layer-L Q_idx -> d_idx_q_prev[q] and set d_valid[q] = 1
static __global__ __launch_bounds__(256, 4)
void nemo_save_q_idx_prev_kernel(
    const __half* __restrict__ d_idx_q,
    __half*       __restrict__ d_idx_q_prev,
    uint8_t*      __restrict__ d_valid,
    int n_elems
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n_elems) {
        d_idx_q_prev[i] = d_idx_q[i];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_valid != nullptr) {
        *d_valid = 1u;
    }
}

inline void nemo_save_q_idx_prev(
    const __half* d_idx_q, __half* d_idx_q_prev, uint8_t* d_valid,
    int n_elems, cudaStream_t stream = nullptr
) {
    if (n_elems <= 0) return;
    nemo_save_q_idx_prev_kernel<<<(n_elems + 255) / 256, 256, 0, stream>>>(
        d_idx_q, d_idx_q_prev, d_valid, n_elems);
}

// Mask non-ancestor tree slots [P .. P + T_eff - 1] to -INF after `score_resident_fp8`
static __global__ __launch_bounds__(32, 4)
void nemo_mask_tree_scores_kernel(
    float*          __restrict__ d_scores,       // [T_cap, score_stride]
    const int32_t*  __restrict__ d_anchor_pos,   // [1]
    const uint32_t* __restrict__ d_ancestor_mask,// [T_cap]
    const int32_t*  __restrict__ d_tree_size,    // [1]
    int T_cap, int score_stride
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T_cap) return;
    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;
    if (t >= T_eff) return;

    const int j = static_cast<int>(threadIdx.x);
    if (j >= T_eff) return;
    const int P = __ldg(d_anchor_pos);
    const uint32_t anc_mask = __ldg(d_ancestor_mask + t);
    if (((anc_mask >> j) & 1u) == 0u && (P + j) < score_stride) {
        d_scores[static_cast<size_t>(t) * static_cast<size_t>(score_stride) + (P + j)] = __uint_as_float(0xFF800000u);
    }
}

template <typename TreePlanT>
inline void nemo_mask_tree_scores_plan(
    float* d_scores, const TreePlanT* d_plan,
    int T_cap, int score_stride, cudaStream_t stream = nullptr
) {
    if (T_cap <= 0) return;
    nemo_mask_tree_scores_kernel<<<T_cap, 32, 0, stream>>>(
        d_scores,
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, kv_slot)),
        tree_plan_field_ptr<uint32_t>(d_plan, offsetof(TreePlanT, ancestor_mask)),
        tree_plan_field_ptr<int32_t>(d_plan, offsetof(TreePlanT, size)),
        T_cap, score_stride);
}

// Broadcast root row 0 -> rows 1..T_eff-1 on Tree-DFlash2 StrideKV reuse steps BEFORE patching row 0
// (eliminates any inter-CTA read/write hazard on `d_topk[0, :]`!).
static __global__ __launch_bounds__(256, 4)
void nemo_stride_broadcast_tree_row0_kernel(
    int32_t*       __restrict__ d_topk,        // [T_cap, topk]
    const int32_t* __restrict__ d_anchor_pos,  // [1]
    const int32_t* __restrict__ d_tree_size,   // optional [1]
    const int32_t* __restrict__ d_stride_step, // [1]
    int T_cap, int topk, int stride_s
) {
    if (stride_s <= 1 || d_stride_step == nullptr) return;
    if ((__ldg(d_stride_step) % stride_s) == 0) return;

    const int t = static_cast<int>(blockIdx.x) + 1;
    if (t >= T_cap) return;
    int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
    if (T_eff > T_cap) T_eff = T_cap;
    if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;
    if (t >= T_eff) return;

    const int P = __ldg(d_anchor_pos);
    const int32_t* row0 = d_topk;
    int32_t* row_t = d_topk + static_cast<size_t>(t) * static_cast<size_t>(topk);
    for (int i = static_cast<int>(threadIdx.x); i < topk; i += 256) {
        int32_t v = __ldg(row0 + i);
        if (v >= P) v = -1;
        row_t[i] = v;
    }
}

// Self-token & newly-committed token patcher for StrideKV reuse steps AND Cold-KV boundary steps!
// - When `force_patch == false`: runs ONLY on StrideKV reuse steps (`stride_s > 1 && (step % stride_s) != 0`).
// - When `force_patch == true` (Cold-KV): also ensures newly-written self-token(s) are included even when
//   a token starts a brand-new 8-tok micro-page `(pos & 7) == 0` that wasn't resident during `score_resident_fp8`.
// - Guarantees zero duplicate indices in `d_topk[t, 0..topk-1]` and 100% causal/tree visibility!
static __global__ __launch_bounds__(256, 2)
void nemo_stride_patch_self_tokens_kernel(
    int32_t*        __restrict__ d_topk,          // [T_cap, topk]
    const int32_t*  __restrict__ d_pos_ids,       // [T_cap] (or &d_plan->kv_slot[0] if is_tree)
    const int32_t*  __restrict__ d_tree_depth,    // optional [T_cap]
    const uint32_t* __restrict__ d_ancestor_mask, // optional [T_cap]
    const int32_t*  __restrict__ d_tree_size,     // optional [1]
    const int32_t*  __restrict__ d_stride_step,   // optional [1]
    const int32_t*  __restrict__ d_stride_prev_pos,// optional [1]
    int T_cap, int topk, int stride_s, bool is_tree, bool force_patch
) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T_cap || topk <= 0) return;

    const bool is_reuse_step =
        (stride_s > 1) && (d_stride_step != nullptr) && ((__ldg(d_stride_step) % stride_s) != 0);
    if (!is_reuse_step && !force_patch) return;

    int32_t* row = d_topk + static_cast<size_t>(t) * static_cast<size_t>(topk);

    if (!is_tree) {
        const int pos_t = __ldg(d_pos_ids + t);
        if (pos_t + 1 <= topk) return; // Dense attention runs; sparse_idx unused!
        const int pos_0 = __ldg(d_pos_ids + 0);
        int beg_new = pos_0;
        if (is_reuse_step && d_stride_prev_pos != nullptr) {
            const int prev_p = __ldg(d_stride_prev_pos);
            if (prev_p >= 0 && prev_p + 1 < beg_new && (pos_t - prev_p) <= 32) {
                beg_new = prev_p + 1;
            }
        }
        int n_new = pos_t - beg_new + 1;
        if (n_new > 32) { beg_new = pos_t - 31; n_new = 32; }
        if (n_new <= 0) return;

        __shared__ uint32_t sh_present;
        if (tid == 0) sh_present = 0u;
        __syncthreads();

        uint32_t local_mask = 0u;
        for (int i = tid; i < topk; i += 256) {
            const int32_t v = row[i];
            if (v >= beg_new && v <= pos_t) {
                local_mask |= (1u << (v - beg_new));
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) local_mask |= __shfl_xor_sync(0xffffffffu, local_mask, o);
        if ((tid & 31) == 0 && local_mask != 0u) atomicOr(&sh_present, local_mask);
        __syncthreads();

        if (tid == 0) {
            const uint32_t present = sh_present;
            int write_k = topk - 1;
            for (int k = n_new - 1; k >= 0 && write_k >= 0; --k) {
                if (((present >> k) & 1u) == 0u) {
                    const int32_t tok = beg_new + k;
                    while (write_k >= 0) {
                        const int32_t cur_v = row[write_k];
                        if (cur_v < beg_new || cur_v > pos_t) {
                            row[write_k] = tok;
                            --write_k;
                            break;
                        }
                        --write_k;
                    }
                }
            }
        }
    } else {
        int T_eff = (d_tree_size != nullptr) ? __ldg(d_tree_size) : T_cap;
        if (T_eff > T_cap) T_eff = T_cap;
        if (T_eff > kTreeDFlashMaxNodes) T_eff = kTreeDFlashMaxNodes;
        if (t >= T_eff) return;

        const int P = __ldg(d_pos_ids + 0);
        const int depth_t = (d_tree_depth != nullptr) ? __ldg(d_tree_depth + t) : 0;
        if (P + depth_t + 1 <= topk) return; // Dense attention runs!

        const uint32_t anc_mask = (d_ancestor_mask != nullptr) ? __ldg(d_ancestor_mask + t) : 1u;

        // Build list of new tokens (newly committed since prev_p + current tree ancestors) in SMEM
        __shared__ int32_t sh_new[48];
        __shared__ int32_t sh_n_new;
        __shared__ uint64_t sh_present_mask;
        if (tid == 0) {
            int cnt = 0;
            if (is_reuse_step && d_stride_prev_pos != nullptr) {
                const int prev_p = __ldg(d_stride_prev_pos);
                int beg_c = prev_p + 1;
                if (beg_c < P - 16) beg_c = P - 16;
                if (beg_c < 0) beg_c = 0;
                for (int p = beg_c; p < P && cnt < 16; ++p) {
                    sh_new[cnt++] = p;
                }
            }
            for (int j = 0; j < T_eff && cnt < 48; ++j) {
                if ((anc_mask >> j) & 1u) {
                    sh_new[cnt++] = P + j;
                }
            }
            sh_n_new = cnt;
            sh_present_mask = 0ULL;
        }
        __syncthreads();

        const int n_new = sh_n_new;
        if (n_new <= 0) return;

        uint64_t local_mask = 0ULL;
        for (int i = tid; i < topk; i += 256) {
            const int32_t v = row[i];
            for (int k = 0; k < n_new; ++k) {
                if (v == sh_new[k]) {
                    local_mask |= (1ULL << k);
                    break;
                }
            }
        }
        uint32_t lo = static_cast<uint32_t>(local_mask & 0xFFFFFFFFULL);
        uint32_t hi = static_cast<uint32_t>(local_mask >> 32);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            lo |= __shfl_xor_sync(0xffffffffu, lo, o);
            hi |= __shfl_xor_sync(0xffffffffu, hi, o);
        }
        if ((tid & 31) == 0) {
            if (lo) atomicOr(reinterpret_cast<uint32_t*>(&sh_present_mask) + 0, lo);
            if (hi) atomicOr(reinterpret_cast<uint32_t*>(&sh_present_mask) + 1, hi);
        }
        __syncthreads();

        if (tid == 0) {
            const uint64_t present = sh_present_mask;
            int write_k = topk - 1;
            for (int k = n_new - 1; k >= 0 && write_k >= 0; --k) {
                if (((present >> k) & 1ULL) == 0ULL) {
                    const int32_t tok = sh_new[k];
                    while (write_k >= 0) {
                        const int32_t cur_v = row[write_k];
                        bool is_protected = false;
                        for (int m = 0; m < n_new; ++m) {
                            if (cur_v == sh_new[m]) { is_protected = true; break; }
                        }
                        if (!is_protected) {
                            row[write_k] = tok;
                            --write_k;
                            break;
                        }
                        --write_k;
                    }
                }
            }
        }
    }
}

template <typename TreePlanT = void>
inline void nemo_stride_patch_self_tokens(
    int32_t* d_topk,
    const int32_t* d_pos_ids,
    const int32_t* d_tree_depth,
    const uint32_t* d_ancestor_mask,
    const int32_t* d_tree_size,
    const int32_t* d_stride_step,
    const int32_t* d_stride_prev_pos,
    int T_cap, int topk, int stride_s, bool is_tree, bool force_patch,
    cudaStream_t stream = nullptr
) {
    if (T_cap <= 0 || topk <= 0) return;
    if (!force_patch && stride_s <= 1) return;
    if (is_tree && stride_s > 1 && T_cap > 1) {
        nemo_stride_broadcast_tree_row0_kernel<<<T_cap - 1, 256, 0, stream>>>(
            d_topk, d_pos_ids, d_tree_size, d_stride_step, T_cap, topk, stride_s);
    }
    nemo_stride_patch_self_tokens_kernel<<<T_cap, 256, 0, stream>>>(
        d_topk, d_pos_ids, d_tree_depth, d_ancestor_mask, d_tree_size,
        d_stride_step, d_stride_prev_pos, T_cap, topk, stride_s, is_tree, force_patch);
}

// ============================================================================
// Wave N6-6b: O(1) Long-Context DFlash-2 Layer-4 Sparse Attention
//             (`SWA-2048 U Layer-36 QSA Top-2048` -> <= 4,096 + B keys flat at 32K-64K!)
//   - Eliminates 268.4 MB full-64K BF16 KV read on DFlash-2 Layer 4 (`<= 16.8 MB` flat!).
//   - At `anchor_pos <= 2048`: `swa_lo == 0`, `n_distant == 0` -> scans exact `[0..anchor_pos+B-1]`
//     with IDENTICAL `m16n8k16` BF16 TC tile loop & log2-space reduce (`diff_bits == 0` vs dense!).
//   - Zero static BSS VRAM: reuses caller scratch (`d_exl3_ws_`, idle during DFlash-2 draft!).
// ============================================================================
static __global__ __launch_bounds__(256)
void nemo_copy_dsa_topk_win_row_kernel(
    const int32_t* __restrict__ src_topk,    // [T_cap, topk]
    const int32_t* __restrict__ d_win_path,  // optional [T_cap] (tree verify)
    const int32_t* __restrict__ d_n_commit,  // optional [1] (tree verify)
    const int32_t* __restrict__ d_last_acc,  // optional [1] (linear spec verify)
    int32_t*       __restrict__ dst_topk,    // [topk]
    int topk, int T_cap, int fixed_row
) {
    int row = fixed_row;
    if (row < 0) {
        if (d_win_path != nullptr && d_n_commit != nullptr) {
            const int nc  = __ldg(d_n_commit);
            const int idx = (nc > 0) ? (nc - 1) : 0;
            row = __ldg(d_win_path + idx);
        } else if (d_last_acc != nullptr) {
            row = __ldg(d_last_acc);
        } else {
            row = 0;
        }
    }
    if (row < 0) row = 0;
    if (row >= T_cap) row = T_cap - 1;
    const int32_t* src = src_topk + static_cast<size_t>(row) * static_cast<size_t>(topk);
    const int tid = static_cast<int>(threadIdx.x);

    // Wave N6-6b Pro-Review Fix (H2): `dsa_topk_select_fast_vec_kernel` & StrideKV tail-patch can emit
    // unsorted/duplicate token indices, whereas `nemo_dflash2_l4_sparse_attn_split_kernel` binary-searches
    // `d_qsa_topk`. Sort + deduplicate + `-1`-pad in-SMEM (16 KiB, ~1.4 us) so `dst_topk` is ALWAYS
    // strictly ascending, unique, non-negative, and `-1`-tailed (and safe for any `topk` alignment)!
    if (topk <= 2048) {
        constexpr int kInf = 0x7FFFFFFF;
        __shared__ int32_t sh_a[2048];
        __shared__ int32_t sh_b[2048];
        __shared__ int32_t sh_blk[256];

        for (int i = tid; i < 2048; i += 256) {
            const int32_t v = (i < topk) ? __ldg(src + i) : -1;
            sh_a[i] = (v >= 0) ? v : kInf;
        }
        __shared__ int s_needs_sort;
        if (tid == 0) s_needs_sort = 0;
        __syncthreads();

        // O(1) fast path (~0.8 us vs ~25 us bitonic sort): check if `sh_a[0..topk-1]` is already strictly
        // ascending, unique, and `-1`-tailed (true for 100% of <=2K rounds and sorted tree-plan outputs!).
        int bad = 0;
        for (int i = tid; i < topk; i += 256) {
            if (i > 0) {
                const int32_t prev = sh_a[i - 1];
                const int32_t cur  = sh_a[i];
                if (prev == kInf) {
                    if (cur != kInf) bad = 1;
                } else if (cur != kInf && cur <= prev) {
                    bad = 1;
                }
            }
        }
        if (__any_sync(0xffffffffu, bad) && (tid & 31) == 0) {
            atomicOr(&s_needs_sort, 1);
        }
        __syncthreads();

        if (!s_needs_sort) {
            for (int i = tid; i < topk; i += 256) {
                const int32_t v = sh_a[i];
                dst_topk[i] = (v < kInf) ? v : -1;
            }
            return;
        }

        // 2048-element ascending bitonic sort (256 threads x 4 pairs/step = 1024 disjoint pairs)
        for (int k = 2; k <= 2048; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int mask = j - 1;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int pair = (p << 8) | tid;
                    const int lo   = ((pair & ~mask) << 1) | (pair & mask);
                    const int hi   = lo | j;
                    const int32_t a = sh_a[lo];
                    const int32_t b = sh_a[hi];
                    const bool asc = ((lo & k) == 0);
                    if (asc ? (a > b) : (a < b)) {
                        sh_a[lo] = b;
                        sh_a[hi] = a;
                    }
                }
                __syncthreads();
            }
        }

        // Deduplicate & compact unique valid entries to the front; pad remainder with -1
        for (int i = tid; i < 2048; i += 256) {
            const int32_t v = sh_a[i];
            const bool keep = (v < kInf) && (i == 0 || v != sh_a[i - 1]);
            sh_b[i] = keep ? 1 : 0;
        }
        __syncthreads();

        const int base = tid << 3;
        int local_sum = 0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int flag = sh_b[base + r];
            sh_b[base + r] = local_sum;
            local_sum += flag;
        }
        sh_blk[tid] = local_sum;
        __syncthreads();

        // Inclusive Hillis-Steele scan over 256 block totals
        for (int off = 1; off < 256; off <<= 1) {
            const int v = (tid >= off) ? sh_blk[tid - off] : 0;
            __syncthreads();
            sh_blk[tid] += v;
            __syncthreads();
        }
        const int blk_off   = (tid > 0) ? sh_blk[tid - 1] : 0;
        const int n_unique  = sh_blk[255];

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int idx = base + r;
            const int32_t v = sh_a[idx];
            if (v < kInf && (idx == 0 || v != sh_a[idx - 1])) {
                const int out_pos = blk_off + sh_b[idx];
                if (out_pos < topk) dst_topk[out_pos] = v;
            }
        }
        for (int i = n_unique + tid; i < topk; i += 256) {
            dst_topk[i] = -1;
        }
        return;
    }

    for (int i = tid; i < topk; i += 256) {
        dst_topk[i] = __ldg(src + i);
    }
}

inline void nemo_copy_dsa_topk_win_row(
    const int32_t* src_topk,
    const int32_t* d_win_path,
    const int32_t* d_n_commit,
    const int32_t* d_last_acc,
    int32_t* dst_topk,
    int topk, int T_cap, int fixed_row = -1,
    cudaStream_t stream = nullptr
) {
    if (src_topk == nullptr || dst_topk == nullptr || topk <= 0 || T_cap <= 0) return;
    nemo_copy_dsa_topk_win_row_kernel<<<1, 256, 0, stream>>>(
        src_topk, d_win_path, d_n_commit, d_last_acc, dst_topk, topk, T_cap, fixed_row);
}

__device__ __forceinline__ int nemo_df_swz128_chunk(int row, int chunk) {
    return (chunk ^ (row & 7)) << 3;
}

__device__ __forceinline__ void nemo_df_cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = __ldg(reinterpret_cast<const uint4*>(gmem_src));
    else *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void nemo_df_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void nemo_df_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (N == 0) {
        asm volatile("cp.async.wait_all;\n" ::: "memory");
    } else {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
    }
#endif
}

__device__ __forceinline__ void nemo_df_ldmatrix_x4_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void nemo_df_ldmatrix_x2_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void nemo_df_ldmatrix_x2_trans_bf16(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ uint32_t nemo_df_pack_f2_bf162_u32(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ int nemo_df_ring_slot_mod(int pos, int rcap) {
    return ((rcap & (rcap - 1)) == 0) ? (pos & (rcap - 1)) : (pos % rcap);
}

// Lower-bound in sorted ascending `arr[lo..hi)` where negative entries (`< 0`) are treated as +INF.
__device__ __forceinline__ int nemo_df_topk_lower_bound(
    const int32_t* __restrict__ arr, int lo, int hi, int target
) {
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const int v   = __ldg(arr + mid);
        if (v >= 0 && v < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template <int S_SPLITS, int BM_Q = 64>
static __global__ __launch_bounds__((BM_Q / 16) * 32, 2)
void nemo_dflash2_l4_sparse_attn_split_kernel(
    const __nv_bfloat16* __restrict__ Q_block,     // [B, Hq, 128]
    const __nv_bfloat16* __restrict__ K_ctx_ring,  // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ V_ctx_ring,  // [Hkv, rcap, 128]
    const __nv_bfloat16* __restrict__ K_block,     // [B, Hkv, 128]
    const __nv_bfloat16* __restrict__ V_block,     // [B, Hkv, 128]
    const int32_t*       __restrict__ d_qsa_topk,  // [topk_len] ascending Layer-36 token positions (or nullptr)
    float*               __restrict__ part_m,      // [B, Hq, S_SPLITS]
    float*               __restrict__ part_l,      // [B, Hq, S_SPLITS]
    float*               __restrict__ part_o,      // [B, Hq, S_SPLITS, 128]
    const int32_t*       __restrict__ d_anchor_pos,// [1]
    int B, int Hq, int Hkv, int full_window, int rcap, int local_swa, int topk_len
) {
    static_assert(BM_Q == 32 || BM_Q == 64, "BM_Q must be 32 or 64");
    static_assert(S_SPLITS > 1, "S_SPLITS must be > 1");
    constexpr int D             = 128;
    constexpr int kWarps        = BM_Q / 16;          // 2 (40 KiB SMEM) or 4 (48 KiB SMEM)
    constexpr int kThreads      = kWarps * 32;        // 64 or 128
    constexpr int BKV           = 32;
    constexpr int kLoadRowsPerP = kThreads / 16;      // 4 or 8
    constexpr int kLoadPasses   = BKV / kLoadRowsPerP;// 8 or 4
    constexpr float kScaleLog2E = 0.08838834764831844f * 1.44269504088896340736f;

    const int gqa     = Hq / Hkv;
    const int total_q = B * gqa;
    const int q_base  = static_cast<int>(blockIdx.x) * BM_Q;
    const int split   = static_cast<int>(blockIdx.y);
    const int hkv     = static_cast<int>(blockIdx.z);
    if (q_base >= total_q || hkv >= Hkv) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    __shared__ alignas(16) __nv_bfloat16 sh_q[kWarps][16][D]; // 8 KiB (32) or 16 KiB (64)
    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 k[2][BKV][D]; // 16,384 B
            alignas(16) __nv_bfloat16 v[2][BKV][D]; // 16,384 B
        } kv;
        alignas(16) float ep[kWarps][16][D];        // 16 KiB (32) or 32 KiB (64)
    } sh;

    nemo_pdl_wait();

    const int anchor_pos = __ldg(d_anchor_pos);
    int ctx_min = anchor_pos - (full_window - 1);
    if (ctx_min < 0) ctx_min = 0;
    if (ctx_min > anchor_pos) ctx_min = anchor_pos;

    int swa_lo = anchor_pos - local_swa;
    if (swa_lo < ctx_min) swa_lo = ctx_min;
    if (swa_lo > anchor_pos) swa_lo = anchor_pos;

    int lo_i = 0;
    int hi_i = 0;
    if (swa_lo > ctx_min && d_qsa_topk != nullptr && topk_len > 0) {
        const int first_v = __ldg(d_qsa_topk);
        if (first_v >= 0) {
            lo_i = (ctx_min > 0) ? nemo_df_topk_lower_bound(d_qsa_topk, 0, topk_len, ctx_min) : 0;
            hi_i = nemo_df_topk_lower_bound(d_qsa_topk, lo_i, topk_len, swa_lo);
        }
    }
    const int n_distant   = hi_i - lo_i;
    const int ctx_cnt     = anchor_pos - swa_lo;
    const int total_kv    = n_distant + ctx_cnt + B;
    const int total_tiles = (total_kv + BKV - 1) / BKV;
    const int n_act_cta   = (total_tiles < S_SPLITS) ? total_tiles : S_SPLITS;

    int tile_beg = 0;
    int tile_cnt = 0;
    if (split < n_act_cta && n_act_cta > 0) {
        const int base_t = total_tiles / n_act_cta;
        const int rem_t  = total_tiles - base_t * n_act_cta;
        tile_beg = split * base_t + min(split, rem_t);
        tile_cnt = base_t + ((split < rem_t) ? 1 : 0);
    }

    if (tile_cnt <= 0) {
        if (lane < 16) {
            const int q_idx = q_base + wp * 16 + lane;
            if (q_idx < total_q) {
                const int qb = q_idx / gqa;
                const int lq = q_idx - qb * gqa;
                const int hq = hkv * gqa + lq;
                const size_t sp_idx = (static_cast<size_t>(qb) * Hq + hq) * S_SPLITS + split;
                part_m[sp_idx] = -1e30f;
                part_l[sp_idx] = 0.0f;
            }
        }
        nemo_pdl_trigger();
        return;
    }

    const int ld_c8 = tid & 15;
    const int ld_r0 = tid >> 4;
    const int distant_plus_ctx = n_distant + ctx_cnt;

    auto issue_kv_tile = [&](int stage, int tile_idx0) {
        const int tile_n = min(BKV, total_kv - tile_idx0);
        #pragma unroll
        for (int p = 0; p < kLoadPasses; ++p) {
            const int tk = p * kLoadRowsPerP + ld_r0;
            bool valid = (tk < tile_n);
            const __nv_bfloat16* k_src = K_block;
            const __nv_bfloat16* v_src = V_block;
            if (valid) {
                const int idx = tile_idx0 + tk;
                if (idx < n_distant) {
                    const int pos = __ldg(d_qsa_topk + lo_i + idx);
                    if (pos >= ctx_min && pos < swa_lo) {
                        const int slot = nemo_df_ring_slot_mod(pos, rcap);
                        const size_t off = (static_cast<size_t>(hkv) * rcap + slot) * D + ld_c8 * 8;
                        k_src = K_ctx_ring + off;
                        v_src = V_ctx_ring + off;
                    } else {
                        valid = false;
                    }
                } else if (idx < distant_plus_ctx) {
                    const int pos  = swa_lo + (idx - n_distant);
                    const int slot = nemo_df_ring_slot_mod(pos, rcap);
                    const size_t off = (static_cast<size_t>(hkv) * rcap + slot) * D + ld_c8 * 8;
                    k_src = K_ctx_ring + off;
                    v_src = V_ctx_ring + off;
                } else {
                    const int kb = idx - distant_plus_ctx;
                    const size_t off = (static_cast<size_t>(kb) * Hkv + hkv) * D + ld_c8 * 8;
                    k_src = K_block + off;
                    v_src = V_block + off;
                }
            }
            const int swz_c = nemo_df_swz128_chunk(tk, ld_c8);
            nemo_df_cp_async_cg_16_pred(&sh.kv.k[stage][tk][swz_c], k_src, valid ? 16 : 0);
            nemo_df_cp_async_cg_16_pred(&sh.kv.v[stage][tk][swz_c], v_src, valid ? 16 : 0);
        }
        nemo_df_cp_async_commit();
    };

    int cur_tile_idx0 = tile_beg * BKV;
    issue_kv_tile(0, cur_tile_idx0);

    {
        const int c8   = lane & 15;
        const int r_hi = lane >> 4;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r     = p * 2 + r_hi;
            const int q_idx = q_base + wp * 16 + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_idx < total_q) {
                const int qb = q_idx / gqa;
                const int lq = q_idx - qb * gqa;
                const int hq = hkv * gqa + lq;
                qv = __ldg(reinterpret_cast<const uint4*>(
                    Q_block + (static_cast<size_t>(qb) * Hq + hq) * D + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&sh_q[wp][r][nemo_df_swz128_chunk(r, c8)]) = qv;
        }
    }

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int rq   = lane & 15;
    const int cq_h = lane >> 4;
    const int rk   = lane & 7;
    const int ck_h = (lane >> 3) & 1;
    const int rv   = lane & 15;

    int cur_stage = 0;
    for (int it = 0; it < tile_cnt; ++it) {
        const int tile_idx0 = cur_tile_idx0;
        const int tile_n    = min(BKV, total_kv - tile_idx0);

        if (it + 1 < tile_cnt) {
            const int nxt_stage = cur_stage ^ 1;
            const int nxt_idx0  = tile_idx0 + BKV;
            issue_kv_tile(nxt_stage, nxt_idx0);
            cur_tile_idx0 = nxt_idx0;
            nemo_df_cp_async_wait<1>();
        } else {
            nemo_df_cp_async_wait<0>();
        }
        __syncthreads();

        float s[4][4] = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(
                &sh_q[wp][rq][nemo_df_swz128_chunk(rq, kd * 2 + cq_h)]));
            nemo_df_ldmatrix_x4_bf16(a0, a1, a2, a3, aq);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const int r_k = nt * 8 + rk;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.k[cur_stage][r_k][nemo_df_swz128_chunk(r_k, kd * 2 + ck_h)]));
                nemo_df_ldmatrix_x2_bf16(b0, b1, ak);
                mma_m16n8k16_bf16(
                    s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // Wave N6-6b Pro-Review Fix (H3, 0 B extra SMEM): On distant tiles (`tile_idx0 < n_distant`),
        // verify per-key `[ctx_min, swa_lo)` validity so any rejected/zero-filled distant slot is masked
        // to `-1e30f` rather than diluting softmax with score `0.0`!
        const bool is_distant_tile = (tile_idx0 < n_distant);
        const bool full_valid      = (tile_n == BKV) && !is_distant_tile;
        float mt_lo = -1e30f;
        float mt_hi = -1e30f;
        if (full_valid) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] *= kScaleLog2E;
                s[nt][1] *= kScaleLog2E;
                s[nt][2] *= kScaleLog2E;
                s[nt][3] *= kScaleLog2E;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk0 = nt * 8 + t4 * 2;
                const int tk1 = tk0 + 1;
                bool v0 = (tk0 < tile_n);
                bool v1 = (tk1 < tile_n);
                if (is_distant_tile) {
                    if (v0 && (tile_idx0 + tk0) < n_distant) {
                        const int pos0 = __ldg(d_qsa_topk + lo_i + tile_idx0 + tk0);
                        v0 = (pos0 >= ctx_min && pos0 < swa_lo);
                    }
                    if (v1 && (tile_idx0 + tk1) < n_distant) {
                        const int pos1 = __ldg(d_qsa_topk + lo_i + tile_idx0 + tk1);
                        v1 = (pos1 >= ctx_min && pos1 < swa_lo);
                    }
                }
                s[nt][0] = v0 ? (s[nt][0] * kScaleLog2E) : -1e30f;
                s[nt][1] = v1 ? (s[nt][1] * kScaleLog2E) : -1e30f;
                s[nt][2] = v0 ? (s[nt][2] * kScaleLog2E) : -1e30f;
                s[nt][3] = v1 ? (s[nt][3] * kScaleLog2E) : -1e30f;
                mt_lo = fmaxf(mt_lo, fmaxf(s[nt][0], s[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(s[nt][2], s[nt][3]));
            }
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));

        const bool any_lo = full_valid || (mt_lo > -1e29f);
        const bool any_hi = full_valid || (mt_hi > -1e29f);
        const float mn_lo = any_lo ? fmaxf(m_lo, mt_lo) : m_lo;
        const float mn_hi = any_hi ? fmaxf(m_hi, mt_hi) : m_hi;
        const float al_lo = any_lo ? ((l_lo > 0.0f) ? exp2f(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi = any_hi ? ((l_hi > 0.0f) ? exp2f(m_hi - mn_hi) : 0.0f) : 1.0f;

        if ((any_lo && l_lo > 0.0f) || (any_hi && l_hi > 0.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= al_lo; o[dt][1] *= al_lo;
                o[dt][2] *= al_hi; o[dt][3] *= al_hi;
            }
        }

        float ps_lo = 0.0f, ps_hi = 0.0f;
        uint32_t pa[2][4];
        if (full_valid) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int n0 = ks * 2;
                const int n1 = n0 + 1;
                const float p00 = exp2f(s[n0][0] - mn_lo);
                const float p01 = exp2f(s[n0][1] - mn_lo);
                const float p10 = exp2f(s[n1][0] - mn_lo);
                const float p11 = exp2f(s[n1][1] - mn_lo);
                ps_lo += (p00 + p01) + (p10 + p11);

                const float p02 = exp2f(s[n0][2] - mn_hi);
                const float p03 = exp2f(s[n0][3] - mn_hi);
                const float p12 = exp2f(s[n1][2] - mn_hi);
                const float p13 = exp2f(s[n1][3] - mn_hi);
                ps_hi += (p02 + p03) + (p12 + p13);

                pa[ks][0] = nemo_df_pack_f2_bf162_u32(p00, p01);
                pa[ks][1] = nemo_df_pack_f2_bf162_u32(p02, p03);
                pa[ks][2] = nemo_df_pack_f2_bf162_u32(p10, p11);
                pa[ks][3] = nemo_df_pack_f2_bf162_u32(p12, p13);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int n0 = ks * 2;
                const int n1 = n0 + 1;
                const float p00 = (s[n0][0] > -1e29f) ? exp2f(s[n0][0] - mn_lo) : 0.0f;
                const float p01 = (s[n0][1] > -1e29f) ? exp2f(s[n0][1] - mn_lo) : 0.0f;
                const float p10 = (s[n1][0] > -1e29f) ? exp2f(s[n1][0] - mn_lo) : 0.0f;
                const float p11 = (s[n1][1] > -1e29f) ? exp2f(s[n1][1] - mn_lo) : 0.0f;
                ps_lo += (p00 + p01) + (p10 + p11);

                const float p02 = (s[n0][2] > -1e29f) ? exp2f(s[n0][2] - mn_hi) : 0.0f;
                const float p03 = (s[n0][3] > -1e29f) ? exp2f(s[n0][3] - mn_hi) : 0.0f;
                const float p12 = (s[n1][2] > -1e29f) ? exp2f(s[n1][2] - mn_hi) : 0.0f;
                const float p13 = (s[n1][3] > -1e29f) ? exp2f(s[n1][3] - mn_hi) : 0.0f;
                ps_hi += (p02 + p03) + (p12 + p13);

                pa[ks][0] = nemo_df_pack_f2_bf162_u32(p00, p01);
                pa[ks][1] = nemo_df_pack_f2_bf162_u32(p02, p03);
                pa[ks][2] = nemo_df_pack_f2_bf162_u32(p10, p11);
                pa[ks][3] = nemo_df_pack_f2_bf162_u32(p12, p13);
            }
        }
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);
        if (any_lo) { l_lo = l_lo * al_lo + ps_lo; m_lo = mn_lo; }
        if (any_hi) { l_hi = l_hi * al_hi + ps_hi; m_hi = mn_hi; }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int r_v = ks * 16 + rv;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb0, vb1;
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.kv.v[cur_stage][r_v][nemo_df_swz128_chunk(r_v, dt)]));
                nemo_df_ldmatrix_x2_trans_bf16(vb0, vb1, av);
                mma_m16n8k16_bf16(
                    o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                    pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], vb0, vb1);
            }
        }

        if (it + 1 < tile_cnt) __syncthreads();
        cur_stage ^= 1;
    }

    __syncthreads();
    nemo_pdl_trigger();
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        sh.ep[wp][g][dt * 8 + t4 * 2 + 0]     = o[dt][0];
        sh.ep[wp][g][dt * 8 + t4 * 2 + 1]     = o[dt][1];
        sh.ep[wp][g + 8][dt * 8 + t4 * 2 + 0] = o[dt][2];
        sh.ep[wp][g + 8][dt * 8 + t4 * 2 + 1] = o[dt][3];
    }
    __syncwarp();

    for (int r = 0; r < 16; ++r) {
        const int src_lane = (r & 7) * 4;
        const float m_r = __shfl_sync(0xffffffffu, (r < 8) ? m_lo : m_hi, src_lane);
        const float l_r = __shfl_sync(0xffffffffu, (r < 8) ? l_lo : l_hi, src_lane);
        const int q_idx = q_base + wp * 16 + r;
        if (q_idx >= total_q) continue;

        const int qb = q_idx / gqa;
        const int lq = q_idx - qb * gqa;
        const int hq = hkv * gqa + lq;
        const size_t sp_idx = (static_cast<size_t>(qb) * Hq + hq) * S_SPLITS + split;
        if (lane == 0) {
            part_m[sp_idx] = (l_r > 0.0f) ? m_r : -1e30f;
            part_l[sp_idx] = l_r;
        }
        if (l_r > 0.0f) {
            *reinterpret_cast<float4*>(part_o + sp_idx * D + lane * 4) =
                *reinterpret_cast<const float4*>(&sh.ep[wp][r][lane * 4]);
        }
    }
}

template <int S_SPLITS>
static __global__ __launch_bounds__(128, 8)
void nemo_dflash2_l4_sparse_attn_reduce_kernel(
    const float*   __restrict__ part_m, // [B, Hq, S_SPLITS]
    const float*   __restrict__ part_l, // [B, Hq, S_SPLITS]
    const float*   __restrict__ part_o, // [B, Hq, S_SPLITS, 128]
    __nv_bfloat16* __restrict__ Out,    // [B, Hq, 128]
    int B, int Hq
) {
    static_assert(S_SPLITS > 0 && S_SPLITS <= 32 && ((S_SPLITS & (S_SPLITS - 1)) == 0),
                  "S_SPLITS must be a power of 2 in [1, 32]");
    constexpr int D = 128;
    const int wp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int hq   = static_cast<int>(blockIdx.x) * 4 + wp;
    const int b    = static_cast<int>(blockIdx.y);
    if (hq >= Hq || b >= B) return;

    nemo_pdl_wait();

    const size_t base_ml = (static_cast<size_t>(b) * Hq + hq) * S_SPLITS;
    const size_t base_o  = base_ml * D + lane * 4;

    const float ls_lane = (lane < S_SPLITS) ? __ldg(part_l + base_ml + lane) : 0.0f;
    const float ms_lane = (lane < S_SPLITS && ls_lane > 0.0f) ? __ldg(part_m + base_ml + lane) : -1e30f;

    float m_max = ms_lane;
    #pragma unroll
    for (int off = (S_SPLITS >> 1); off > 0; off >>= 1) {
        m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));
    }
    m_max = __shfl_sync(0xffffffffu, m_max, 0);

    const float w_lane = (lane < S_SPLITS && ls_lane > 0.0f) ? exp2f(ms_lane - m_max) : 0.0f;
    float l_tot = ls_lane * w_lane;
    #pragma unroll
    for (int off = (S_SPLITS >> 1); off > 0; off >>= 1) {
        l_tot += __shfl_xor_sync(0xffffffffu, l_tot, off);
    }
    l_tot = __shfl_sync(0xffffffffu, l_tot, 0);
    const float inv_l   = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float sc_lane = w_lane * inv_l;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < S_SPLITS; ++s) {
        const float sc = __shfl_sync(0xffffffffu, sc_lane, s);
        if (sc != 0.0f) {
            const float4 ov = __ldg(reinterpret_cast<const float4*>(part_o + base_o + static_cast<size_t>(s) * D));
            o0 = fmaf(sc, ov.x, o0);
            o1 = fmaf(sc, ov.y, o1);
            o2 = fmaf(sc, ov.z, o2);
            o3 = fmaf(sc, ov.w, o3);
        }
    }

    uint2 out_raw;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    ob[0] = __floats2bfloat162_rn(o0, o1);
    ob[1] = __floats2bfloat162_rn(o2, o3);
    nemo_pdl_trigger();
    *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(b) * Hq + hq) * D + lane * 4) = out_raw;
}

inline size_t nemo_dflash2_l4_sparse_attn_scratch_bytes(int B, int Hq, int splits = 16) noexcept {
    const size_t ml = ((static_cast<size_t>(B) * Hq * splits * sizeof(float)) + 255ULL) & ~255ULL;
    const size_t po = ((static_cast<size_t>(B) * Hq * splits * 128ULL * sizeof(float)) + 255ULL) & ~255ULL;
    return 2ULL * ml + po + 256ULL;
}

inline void nemo_dflash2_l4_sparse_attn(
    const __nv_bfloat16* Q_block,
    const __nv_bfloat16* K_ctx_ring,
    const __nv_bfloat16* V_ctx_ring,
    const __nv_bfloat16* K_block,
    const __nv_bfloat16* V_block,
    const int32_t*       d_qsa_topk,
    __nv_bfloat16*       Out,
    const int32_t*       d_anchor_pos,
    void*                scratch,
    int B, int Hq, int Hkv, int full_window, int ring_cap,
    int local_swa = 2048, int topk_len = 2048,
    cudaStream_t stream = nullptr
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || full_window <= 0 || scratch == nullptr) return;
    const int rcap    = (ring_cap > 0) ? ring_cap : full_window;
    const int gqa     = Hq / Hkv;
    const int total_q = B * gqa;
    const int q_tiles = (total_q + 63) / 64;
    const bool use_s8 = (q_tiles >= 2);
    const int splits  = use_s8 ? 8 : 16;

    const uintptr_t base = (reinterpret_cast<uintptr_t>(scratch) + 255ULL) & ~255ULL;
    const size_t ml_bytes = ((static_cast<size_t>(B) * Hq * splits * sizeof(float)) + 255ULL) & ~255ULL;
    float* pm = reinterpret_cast<float*>(base);
    float* pl = reinterpret_cast<float*>(base + ml_bytes);
    float* po = reinterpret_cast<float*>(base + 2ULL * ml_bytes);

    if (use_s8) {
        nemo_launch_pdl(
            dim3(q_tiles, 8, Hkv), dim3(128), 0, stream,
            nemo_dflash2_l4_sparse_attn_split_kernel<8, 64>,
            Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, d_qsa_topk,
            pm, pl, po, d_anchor_pos, B, Hq, Hkv, full_window, rcap, local_swa, topk_len);
        nemo_launch_pdl(
            dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
            nemo_dflash2_l4_sparse_attn_reduce_kernel<8>,
            pm, pl, po, Out, B, Hq);
    } else if (total_q <= 32) {
        nemo_launch_pdl(
            dim3(1, 16, Hkv), dim3(64), 0, stream,
            nemo_dflash2_l4_sparse_attn_split_kernel<16, 32>,
            Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, d_qsa_topk,
            pm, pl, po, d_anchor_pos, B, Hq, Hkv, full_window, rcap, local_swa, topk_len);
        nemo_launch_pdl(
            dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
            nemo_dflash2_l4_sparse_attn_reduce_kernel<16>,
            pm, pl, po, Out, B, Hq);
    } else {
        nemo_launch_pdl(
            dim3(q_tiles, 16, Hkv), dim3(128), 0, stream,
            nemo_dflash2_l4_sparse_attn_split_kernel<16, 64>,
            Q_block, K_ctx_ring, V_ctx_ring, K_block, V_block, d_qsa_topk,
            pm, pl, po, d_anchor_pos, B, Hq, Hkv, full_window, rcap, local_swa, topk_len);
        nemo_launch_pdl(
            dim3((Hq + 3) / 4, B), dim3(128), 0, stream,
            nemo_dflash2_l4_sparse_attn_reduce_kernel<16>,
            pm, pl, po, Out, B, Hq);
    }
}

} // namespace optc::kernels::nemochonk
