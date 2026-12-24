#pragma once
// Option C Kernel #1 — FLASHNEXT_READOUT_FUSED + BF16 Residual Stream X (PoC B + Stage 2a locked: 0.000000 KLD, -31.8% HC!)
// Eliminates [T, 4, H] X_norm HBM round-trip; supports ANY multiple-of-64 hidden_size (2048 for 35B, 2560 for Flash-Next 125B).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include "ptx_cache_hints.cuh"

namespace optc::kernels {

// Fused 4-stream per-stream RMSNorm + sigmoid-gated stream readout:
//   X:     [T, 4, H] BF16 residual streams
//   gamma: [4, H]    FP32 per-stream RMSNorm weights
//   gate:  [T, 4, H] BF16 up-projected HC gates
//   Y:     [T, H]    BF16 fused block input
__global__ void hc_fused_readout_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ Y,
    int T,
    int H,
    float eps = 1e-6f
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float inv_s[4];
    __shared__ float sm[8];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const __nv_bfloat16* xr = X + (static_cast<size_t>(t) * 4 + s) * H;
        float ss = 0.0f;
        for (int i = tid; i < H; i += blockDim.x) {
            float v = __bfloat162float(xr[i]);
            ss += v * v;
        }
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((tid & 31) == 0) sm[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (tid == 0) inv_s[s] = rsqrtf(v / static_cast<float>(H) + eps);
        }
        __syncthreads();
    }

    for (int i = tid; i < H; i += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t idx = (static_cast<size_t>(t) * 4 + s) * H + i;
            float xv = __bfloat162float(X[idx]) * inv_s[s] * gamma[s * H + i];
            float gv = (gate != nullptr) ? (1.0f / (1.0f + __expf(-__bfloat162float(gate[idx])))) : 0.5f;
            acc += xv * gv;
        }
        Y[static_cast<size_t>(t) * H + i] = __float2bfloat16(acc * 0.25f);
    }
}

// Residual writeback: X[t, s, i] += block_out[t, i] * 2 * sigmoid(inj[t, s]) (exact BF16 boundary)
__global__ void hc_writeback_bf16_kernel(
    __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ inj,
    int T,
    int H
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    float ws[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        ws[s] = 2.0f / (1.0f + __expf(-inj[static_cast<size_t>(t) * 4 + s]));
    }
    for (int i = tid; i < H; i += blockDim.x) {
        float bo = __bfloat162float(block_out[static_cast<size_t>(t) * H + i]);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t idx = (static_cast<size_t>(t) * 4 + s) * H + i;
            X[idx] = __float2bfloat16(__bfloat162float(X[idx]) + bo * ws[s]);
        }
    }
}

inline void launch_hc_fused_readout_bf16(
    const __nv_bfloat16* X, const float* gamma, const __nv_bfloat16* gate, __nv_bfloat16* Y,
    int T, int H, cudaStream_t stream = nullptr
) {
    hc_fused_readout_bf16_kernel<<<T, 256, 0, stream>>>(X, gamma, gate, Y, T, H);
}

// MEGA-FUSED KERNEL: Writeback (optional) + 4-Stream Per-Stream RMSNorm + Sigmoid Gate Readout + WHT-64 Rotation!
// Collapses 3 separate kernel launches (`hc_writeback` + `hc_fused_readout` + `h64_rotate`) into ONE launch:
//   - Eliminates 160 CUDA Graph node barriers across 40 layers!
//   - Writes BOTH `Y_bf16` (for MoE NVFP4 / routers) AND `X_rot_fp16` (ready directly for H64-INT6 dense GEMV)!
//   - Works for ANY H % 64 == 0 (2048 for Qwen4-35B, 2560 for Flash-Next 125B).
template <bool DO_WRITEBACK>
__global__ void hc_fused_mega_bf16_h64_kernel(
    __nv_bfloat16* __restrict__ X,              // [T, 4, H] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out,// [T, H] BF16 (unused if !DO_WRITEBACK)
    const float* __restrict__ inj,              // [T, 4] FP32 (unused if !DO_WRITEBACK)
    const float* __restrict__ gamma,            // [4, H] FP32
    const __nv_bfloat16* __restrict__ gate,     // [T, 4, H] BF16
    __nv_bfloat16* __restrict__ Y_bf16,         // [T, H] BF16
    __half* __restrict__ X_rot_fp16,            // [T, H] FP16 (WHT-64 rotated, optional if nullptr)
    int T,
    int H,
    float eps = 1e-6f
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x; // 0..255 (8 warps; each warp handles 64-element blocks = 2 elems/lane!)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm[4][8];
    __shared__ float inv_s[4];

    float ws[4];
    if constexpr (DO_WRITEBACK) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            ws[s] = 2.0f / (1.0f + __expf(-inj[static_cast<size_t>(t) * 4 + s]));
        }
    }

    // Pass 1: Optional writeback + 4-stream sum-of-squares ALL in ONE pass!
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_kb64 = H >> 6;
    for (int kb = warp; kb < n_kb64; kb += 8) {
        const int i0 = kb * 64 + lane * 2;
        float bo0 = 0.0f, bo1 = 0.0f;
        if constexpr (DO_WRITEBACK) {
            __nv_bfloat162 bo2 = *reinterpret_cast<const __nv_bfloat162*>(block_out + static_cast<size_t>(t) * H + i0);
            float2 bf = __bfloat1622float2(bo2);
            bo0 = bf.x; bo1 = bf.y;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            size_t base = (static_cast<size_t>(t) * 4 + s) * H + i0;
            __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(X + base);
            float2 xf = __bfloat1622float2(x2);
            if constexpr (DO_WRITEBACK) {
                xf.x = __bfloat162float(__float2bfloat16(xf.x + bo0 * ws[s]));
                xf.y = __bfloat162float(__float2bfloat16(xf.y + bo1 * ws[s]));
                *reinterpret_cast<__nv_bfloat162*>(X + base) = __floats2bfloat162_rn(xf.x, xf.y);
            }
            ss[s] = fmaf(xf.x, xf.x, ss[s]);
            ss[s] = fmaf(xf.y, xf.y, ss[s]);
        }
    }

    // Reduce all 4 streams in parallel with ONE __syncthreads()!
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float v = ss[s];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) sm[s][warp] = v;
    }
    __syncthreads();
    if (warp < 4) {
        float v = (lane < 8) ? sm[warp][lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) inv_s[warp] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();

    // Pass 2: Readout + inline warp WHT-64 butterfly -> write Y_bf16 & X_rot_fp16!
    for (int kb = warp; kb < n_kb64; kb += 8) {
        const int i0 = kb * 64 + lane * 2;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            size_t base = (static_cast<size_t>(t) * 4 + s) * H + i0;
            float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(X + base));
            float2 gm = *reinterpret_cast<const float2*>(gamma + static_cast<size_t>(s) * H + i0);
            float is = inv_s[s];
            float g0 = 0.5f, g1 = 0.5f;
            if (gate != nullptr) {
                float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + base));
                g0 = 1.0f / (1.0f + __expf(-gf.x));
                g1 = 1.0f / (1.0f + __expf(-gf.y));
            }
            a0 += (xf.x * is * gm.x) * g0;
            a1 += (xf.y * is * gm.y) * g1;
        }
        a0 *= 0.25f;
        a1 *= 0.25f;
        *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + static_cast<size_t>(t) * H + i0) = __floats2bfloat162_rn(a0, a1);

        if (X_rot_fp16 != nullptr) {
            float t0 = a0 + a1;
            float t1 = a0 - a1;
            a0 = t0; a1 = t1;
            #pragma unroll
            for (int mask = 1; mask <= 16; mask <<= 1) {
                float oa = __shfl_xor_sync(0xffffffffu, a0, mask);
                float ob = __shfl_xor_sync(0xffffffffu, a1, mask);
                bool hi = (lane & mask) != 0;
                a0 = hi ? (oa - a0) : (a0 + oa);
                a1 = hi ? (ob - a1) : (a1 + ob);
            }
            *reinterpret_cast<__half2*>(X_rot_fp16 + static_cast<size_t>(t) * H + i0) = __floats2half2_rn(a0 * 0.125f, a1 * 0.125f);
        }
    }
}

inline void launch_hc_readout_h64_bf16(
    __nv_bfloat16* X, const float* gamma, const __nv_bfloat16* gate,
    __nv_bfloat16* Y_bf16, __nv_bfloat16* X_rot_scratch, int T, int H, cudaStream_t stream = nullptr
) {
    hc_fused_mega_bf16_h64_kernel<false><<<T, 256, 0, stream>>>(
        X, nullptr, nullptr, gamma, gate, Y_bf16, reinterpret_cast<__half*>(X_rot_scratch), T, H);
}

inline void launch_hc_writeback_readout_h64_bf16(
    __nv_bfloat16* X, const __nv_bfloat16* block_out, const float* inj,
    const float* gamma, const __nv_bfloat16* gate,
    __nv_bfloat16* Y_bf16, __nv_bfloat16* X_rot_scratch, int T, int H, cudaStream_t stream = nullptr
) {
    hc_fused_mega_bf16_h64_kernel<true><<<T, 256, 0, stream>>>(
        X, block_out, inj, gamma, gate, Y_bf16, reinterpret_cast<__half*>(X_rot_scratch), T, H);
}

inline void launch_hc_writeback_bf16(
    __nv_bfloat16* X, const __nv_bfloat16* block_out, const float* inj,
    int T, int H, cudaStream_t stream = nullptr
) {
    hc_writeback_bf16_kernel<<<T, 256, 0, stream>>>(X, block_out, inj, T, H);
}

// ============================================================================
// Wave 3B1 — Static-HC Collapse (`M1` / `P4`) Ultra-Fast 1-Launch Kernels:
//   Replaces Dynamic HC `W_down/W_up/W_inj` (350 MB HBM!) with L1/L2-resident
//   per-layer `static_gate` (`[4, H]` or `[4]` scalar) + `static_inj` (`[4]`),
//   unlocking -15.2 ms 4K prefill & -1.17 ms Tree-16 verify!
//
//   Math (0-ULP exact match with `train_moonshot_static_hc_and_fp4_dense.py`):
//     1. Optional Writeback: `X[t, s, i] = bf16(X[t, s, i] + block_out[t, i] * static_inj[s])`
//        (where `static_inj[s]` is already the direct multiplier `mean(2 * sigmoid(inj))`, default 1.0f)
//     2. Per-stream RMSNorm: `inv_s[s] = rsqrt(mean_i(X[t, s, i]^2) + eps)`
//     3. Static Readout: `Y[t, i] = bf16(0.25 * sum_s(X[t, s, i] * inv_s[s] * gamma[s, i] * static_gate[s, i]))`
//        (where `static_gate` is already `mean(sigmoid(gate))`, `[4, H]` or `[4]` scalar, default 0.5f)
//     4. Optional fused epilogue in the SAME launch (ZERO extra HBM round-trip!):
//        - `EMIT_FP16_ROT = true` : inline warp WHT-64 butterfly -> `X_rot_fp16[T, H]`
//        - `EMIT_MXF4_1T  = true` : inline Blackwell `cvt.rn.satfinite.e2m1x2.f32` -> `(X_mxf4_q4, X_mxf4_s1)`
//          quantizing BF16-rounded `Y` (0-byte diff vs unfused `Y_bf16 -> quant_bf16_to_mxf4_1t_kernel`!)
// ============================================================================

__device__ __forceinline__ uint32_t hc_static_quant_e2m1_nib_sw(float v) {
    const uint32_t sign = signbit(v) ? 8u : 0u;
    const float av = fabsf(v);
    uint32_t mag;
    if (av <= 0.25f)      mag = 0u;
    else if (av < 0.75f)  mag = 1u;
    else if (av <= 1.25f) mag = 2u;
    else if (av < 1.75f)  mag = 3u;
    else if (av <= 2.50f) mag = 4u;
    else if (av < 3.50f)  mag = 5u;
    else if (av <= 5.00f) mag = 6u;
    else                  mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ uint32_t hc_static_quant_e2m1x2_nodeq(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    unsigned short packed_u16;
    asm("{ .reg .b8 __hc_e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __hc_e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__hc_e2m1_b, 0};                  }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    return hc_static_quant_e2m1_nib_sw(v0) | (hc_static_quant_e2m1_nib_sw(v1) << 4);
#endif
}

template <bool DO_WRITEBACK, bool EMIT_FP16_ROT, bool EMIT_MXF4_1T, int BLOCK_THREADS = 256>
__global__ __launch_bounds__(BLOCK_THREADS, (BLOCK_THREADS <= 256 ? 4 : 1))
void hc_static_wb_readout_h64_kernel(
    __nv_bfloat16*       __restrict__ X,              // [T, 4, H] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out,      // [T, H] BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ static_inj,     // [4] FP32 direct multiplier (nullable -> 1.0f)
    const float*         __restrict__ gamma,          // [4, H] FP32 per-stream RMSNorm weight (1.0 + w)
    const float*         __restrict__ static_gate,    // [4, H] or [4] FP32 readout gate (nullable -> 0.5f)
    __nv_bfloat16*       __restrict__ Y_bf16,         // [T, H] BF16 output (nullable)
    __half*              __restrict__ X_rot_fp16,     // [T, H] FP16 WHT-64 rotated (used iff EMIT_FP16_ROT)
    uint32_t*            __restrict__ X_mxf4_q4,      // [T, H/8] E2M1 packed (used iff EMIT_MXF4_1T)
    uint8_t*             __restrict__ X_mxf4_s1,      // [T, H/16] UE4M3 g16 (used iff EMIT_MXF4_1T)
    int T,
    int H,
    bool gate_is_scalar = false,
    float eps = 1e-6f
) {
    constexpr int N_WARPS = BLOCK_THREADS >> 5;
    static_assert(N_WARPS == 8 || N_WARPS == 16 || N_WARPS == 32, "BLOCK_THREADS must be 256, 512, or 1024");

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm[4][N_WARPS];
    __shared__ float inv_s[4];

    float ws[4];
    if constexpr (DO_WRITEBACK) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            ws[s] = (static_inj != nullptr) ? __ldg(static_inj + s) : 1.0f;
        }
    }

    float g_sc[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    if (static_gate != nullptr && gate_is_scalar) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) g_sc[s] = __ldg(static_gate + s);
    }

    auto emit_outputs = [&](int kb, int i0, float a0, float a1) {
        a0 *= 0.25f;
        a1 *= 0.25f;
        const __nv_bfloat162 y2 = __floats2bfloat162_rn(a0, a1);
        if (Y_bf16 != nullptr) {
            *reinterpret_cast<__nv_bfloat162*>(Y_bf16 + static_cast<size_t>(t) * H + i0) = y2;
        }
        if constexpr (EMIT_FP16_ROT) {
            if (X_rot_fp16 != nullptr) {
                float r0 = a0 + a1;
                float r1 = a0 - a1;
                #pragma unroll
                for (int mask = 1; mask <= 16; mask <<= 1) {
                    const float oa = __shfl_xor_sync(0xffffffffu, r0, mask);
                    const float ob = __shfl_xor_sync(0xffffffffu, r1, mask);
                    const bool hi  = (lane & mask) != 0;
                    r0 = hi ? (oa - r0) : (r0 + oa);
                    r1 = hi ? (ob - r1) : (r1 + ob);
                }
                *reinterpret_cast<__half2*>(X_rot_fp16 + static_cast<size_t>(t) * H + i0) =
                    __floats2half2_rn(r0 * 0.125f, r1 * 0.125f);
            }
        }
        if constexpr (EMIT_MXF4_1T) {
            if (X_mxf4_q4 != nullptr && X_mxf4_s1 != nullptr) {
                const float2 yf = __bfloat1622float2(y2);
                float ax = fmaxf(fabsf(yf.x), fabsf(yf.y));
                ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 4, 8));
                ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 8));
                ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 8));

                const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                const __nv_fp8_e4m3 fp8(sc_raw);
                const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

                const uint32_t b_hi = hc_static_quant_e2m1x2_nodeq(yf.x * inv_sc, yf.y * inv_sc);
                const int lane8 = lane & 7;
                uint32_t pack_hi = b_hi << ((lane8 & 3) * 8);
                pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 2, 4);
                pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 1, 4);
                const uint32_t pack_hi_other = __shfl_xor_sync(0xffffffffu, pack_hi, 4, 8);
                if (lane8 == 0) {
                    const size_t gid = static_cast<size_t>(t) * (H >> 4) + static_cast<size_t>(kb) * 4 + (lane >> 3);
                    *reinterpret_cast<uint2*>(X_mxf4_q4 + gid * 2) = make_uint2(pack_hi, pack_hi_other);
                    X_mxf4_s1[gid] = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
                }
            }
        }
    };

    auto reduce_rms = [&](float (&ss)[4]) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float v = ss[s];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) sm[s][warp] = v;
        }
        __syncthreads();
        if (warp < 4) {
            float v = (lane < N_WARPS) ? sm[warp][lane] : 0.0f;
            #pragma unroll
            for (int o = (N_WARPS >> 1); o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) inv_s[warp] = rsqrtf(v / static_cast<float>(H) + eps);
        }
        __syncthreads();
    };

    // Fast Path (Qwen4-35B H=2048): single-pass register-cached X (ZERO Pass-2 HBM/L2 reload of X, 0 spills!)
    if (H == 2048) {
        constexpr int kIters = 32 / N_WARPS; // 4 for 256T, 2 for 512T, 1 for 1024T!
        __nv_bfloat162 x_reg[kIters][4];
        float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int kb = warp + it * N_WARPS;
            const int i0 = kb * 64 + lane * 2;
            float bo0 = 0.0f, bo1 = 0.0f;
            if constexpr (DO_WRITEBACK) {
                const __nv_bfloat162 bo2 = __ldg(reinterpret_cast<const __nv_bfloat162*>(
                    block_out + static_cast<size_t>(t) * 2048 + i0));
                const float2 bf = __bfloat1622float2(bo2);
                bo0 = bf.x; bo1 = bf.y;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const size_t base = (static_cast<size_t>(t) * 4 + s) * 2048 + i0;
                __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(X + base);
                float2 xf = __bfloat1622float2(x2);
                if constexpr (DO_WRITEBACK) {
                    const __nv_bfloat162 nx2 = __floats2bfloat162_rn(
                        fmaf(bo0, ws[s], xf.x), fmaf(bo1, ws[s], xf.y));
                    *reinterpret_cast<__nv_bfloat162*>(X + base) = nx2;
                    x2 = nx2;
                    xf = __bfloat1622float2(nx2);
                }
                x_reg[it][s] = x2;
                ss[s] = fmaf(xf.x, xf.x, ss[s]);
                ss[s] = fmaf(xf.y, xf.y, ss[s]);
            }
        }

        reduce_rms(ss);

        #pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int kb = warp + it * N_WARPS;
            const int i0 = kb * 64 + lane * 2;
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float2 xf = __bfloat1622float2(x_reg[it][s]);
                const float2 gm = __ldg(reinterpret_cast<const float2*>(gamma + static_cast<size_t>(s) * 2048 + i0));
                const float is  = inv_s[s];
                float g0 = g_sc[s], g1 = g_sc[s];
                if (static_gate != nullptr && !gate_is_scalar) {
                    const float2 gf = __ldg(reinterpret_cast<const float2*>(static_gate + static_cast<size_t>(s) * 2048 + i0));
                    g0 = gf.x;
                    g1 = gf.y;
                }
                a0 = fmaf(xf.x * is * gm.x, g0, a0);
                a1 = fmaf(xf.y * is * gm.y, g1, a1);
            }
            emit_outputs(kb, i0, a0, a1);
        }
        return;
    }

    // General Path (any H % 64 == 0, e.g. Flash-Next H=2560 or mini unit tests H=256)
    const int n_kb64 = H >> 6;
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kb = warp; kb < n_kb64; kb += N_WARPS) {
        const int i0 = kb * 64 + lane * 2;
        float bo0 = 0.0f, bo1 = 0.0f;
        if constexpr (DO_WRITEBACK) {
            const __nv_bfloat162 bo2 = __ldg(reinterpret_cast<const __nv_bfloat162*>(
                block_out + static_cast<size_t>(t) * H + i0));
            const float2 bf = __bfloat1622float2(bo2);
            bo0 = bf.x; bo1 = bf.y;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t base = (static_cast<size_t>(t) * 4 + s) * H + i0;
            __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(X + base);
            float2 xf = __bfloat1622float2(x2);
            if constexpr (DO_WRITEBACK) {
                const __nv_bfloat162 nx2 = __floats2bfloat162_rn(
                    fmaf(bo0, ws[s], xf.x), fmaf(bo1, ws[s], xf.y));
                *reinterpret_cast<__nv_bfloat162*>(X + base) = nx2;
                xf = __bfloat1622float2(nx2);
            }
            ss[s] = fmaf(xf.x, xf.x, ss[s]);
            ss[s] = fmaf(xf.y, xf.y, ss[s]);
        }
    }

    reduce_rms(ss);

    for (int kb = warp; kb < n_kb64; kb += N_WARPS) {
        const int i0 = kb * 64 + lane * 2;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t base = (static_cast<size_t>(t) * 4 + s) * H + i0;
            const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(X + base));
            const float2 gm = __ldg(reinterpret_cast<const float2*>(gamma + static_cast<size_t>(s) * H + i0));
            const float is  = inv_s[s];
            float g0 = g_sc[s], g1 = g_sc[s];
            if (static_gate != nullptr && !gate_is_scalar) {
                const float2 gf = __ldg(reinterpret_cast<const float2*>(static_gate + static_cast<size_t>(s) * H + i0));
                g0 = gf.x;
                g1 = gf.y;
            }
            a0 = fmaf(xf.x * is * gm.x, g0, a0);
            a1 = fmaf(xf.y * is * gm.y, g1, a1);
        }
        emit_outputs(kb, i0, a0, a1);
    }
}

// High-occupancy Static-HC writeback-only kernel: `dim3(T, H/64)` x 32 threads (1 warp = 64 elems)
// Applies direct static multiplier `static_inj[4]` (no sigmoid) for MLP+Shared end-of-layer writeback!
__global__ __launch_bounds__(32, 8)
void hc_static_writeback_bf16_kernel(
    __nv_bfloat16*       __restrict__ X,           // [T, 4, H] BF16
    const __nv_bfloat16* __restrict__ block_out,   // [T, H] BF16
    const float*         __restrict__ static_inj,  // [4] FP32 direct multiplier (nullable -> 1.0f)
    int T,
    int H
) {
    const int t  = blockIdx.x;
    const int kb = blockIdx.y;
    const int i0 = kb * 64 + threadIdx.x * 2;
    if (t >= T || i0 >= H) return;

    const float2 bf = __bfloat1622float2(
        __ldg(reinterpret_cast<const __nv_bfloat162*>(block_out + static_cast<size_t>(t) * H + i0)));
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float w = (static_inj != nullptr) ? __ldg(static_inj + s) : 1.0f;
        const size_t base = (static_cast<size_t>(t) * 4 + s) * H + i0;
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(X + base));
        *reinterpret_cast<__nv_bfloat162*>(X + base) =
            __floats2bfloat162_rn(fmaf(bf.x, w, xf.x), fmaf(bf.y, w, xf.y));
    }
}

template <bool DO_WRITEBACK, bool EMIT_FP16_ROT = false, bool EMIT_MXF4_1T = false>
inline void launch_hc_static_wb_readout_h64(
    __nv_bfloat16*       X,
    const __nv_bfloat16* block_out,
    const float*         static_inj,
    const float*         gamma,
    const float*         static_gate,
    __nv_bfloat16*       Y_bf16,
    __half*              X_rot_fp16,
    uint32_t*            X_mxf4_q4,
    uint8_t*             X_mxf4_s1,
    int T, int H,
    bool gate_is_scalar = false,
    cudaStream_t stream = nullptr,
    float eps = 1e-6f
) {
    if (T <= 0 || H <= 0) return;
    if (T <= 16 && H >= 2048) {
        hc_static_wb_readout_h64_kernel<DO_WRITEBACK, EMIT_FP16_ROT, EMIT_MXF4_1T, 1024><<<T, 1024, 0, stream>>>(
            X, block_out, static_inj, gamma, static_gate, Y_bf16, X_rot_fp16, X_mxf4_q4, X_mxf4_s1,
            T, H, gate_is_scalar, eps);
    } else {
        hc_static_wb_readout_h64_kernel<DO_WRITEBACK, EMIT_FP16_ROT, EMIT_MXF4_1T, 256><<<T, 256, 0, stream>>>(
            X, block_out, static_inj, gamma, static_gate, Y_bf16, X_rot_fp16, X_mxf4_q4, X_mxf4_s1,
            T, H, gate_is_scalar, eps);
    }
}

inline void launch_hc_static_writeback_bf16(
    __nv_bfloat16* X,
    const __nv_bfloat16* block_out,
    const float* static_inj,
    int T, int H,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || H <= 0) return;
    hc_static_writeback_bf16_kernel<<<dim3(T, H >> 6), 32, 0, stream>>>(X, block_out, static_inj, T, H);
}

// ============================================================================
// Wave 4A — Zero-KLD SRAM-Fused Exact Dynamic HC8 Kernels (`hc_dyn_fused_*`)
//
// Exact mathematical parity (0.000000 KLD, zero retraining!) with Qwen4-35B-A3B
// `Qwen4MoeTextGatedResidual` (H=2048, S=4, 4H=8192, R=256, INT8 W_down/W_up + BF16 W_inj):
//
//   Key Algebraic Identity (Exact Stream-Linearity):
//     sum_{i=0..H-1} (X[t,s,i] * inv_rms[t,s] * gamma[s,i]) * W[r,s,i]
//       == inv_rms[t,s] * sum_{i=0..H-1} (X[t,s,i] * gamma[s,i]) * W[r,s,i]
//
//   Eliminates:
//     1. The `hc_wb_invrms_inj` / `hc_wb_per_stream_rmsnorm` kernel launch completely!
//     2. The 64 MB `dHcNorm` buffer and 2x redundant HBM re-reads of `X` at T=4096
//        via L2-pinned `T_chunk` tiling (X_chunk <= 33.5 MB << 96 MB RTX 5090 L2!).
//     3. The `W_inj` scalar FMA tail straggler at T=2..32 (replaced with BF16 TC MMA!)
//        and cuts `W_inj` L2 traffic 128x at T=4096 (piggybacked on `load_quant_x` regs!).
//     4. Separate `h64_rotate_to_fp16` and `quant_bf16_to_mxf4_1t` launches via
//        optional inline WHT-64 (`EMIT_FP16_ROT`) and Blackwell `cvt.e2m1x2` (`EMIT_MXF4_1T`).
//
//   Three specialized regimes (all 0 register spills verified via `-Xptxas -v` on sm_120a):
//     - T == 1       : 2-launch high-MLP streaming (`260 CTAs` -> `32 CTAs x 512T`).
//     - 2 <= T <= 64 : 2-launch exact overflow-proof FP16 TC + BF16 TC `W_inj`
//                      (`136 CTAs` -> `32 CTAs x 512T` [WHT-64] or `128 CTAs x 128T` [MXF4/BF16]).
//     - T > 64       : L2-pinned chunked 2-launch 2-stage `cp.async` INT8 IMMA `m16n8k32`
//                      (`2 CTAs/SM`, bank-conflict-free `g_h[4][64][66]`, L2 CTA swizzle).
// ============================================================================

__device__ __forceinline__ uint32_t hc_dyn_unpack_i8x2_to_fp16x2_u32(uint32_t low16, __half2 bias) {
    const uint32_t u = low16 ^ 0x8080u;
    const uint32_t h = 0x64006400u | (u & 0xFFu) | ((u & 0xFF00u) << 8);
    const __half2 v = __hadd2(*reinterpret_cast<const __half2*>(&h), bias);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void hc_dyn_wht64_warp(float& a, float& b, int lane) {
    const float t0 = a + b;
    const float t1 = a - b;
    a = t0;
    b = t1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
        const float ob = __shfl_xor_sync(0xffffffffu, b, mask);
        const bool hi = (lane & mask) != 0;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

__device__ __forceinline__ void hc_dyn_emit_mxf4_g16_lane8(
    __nv_bfloat162 y2,
    int lane8,
    size_t gid,
    uint32_t* __restrict__ X_mxf4_q4,
    uint8_t*  __restrict__ X_mxf4_s1
) {
    const float2 yf = __bfloat1622float2(y2);
    float ax = fmaxf(fabsf(yf.x), fabsf(yf.y));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 4, 8));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 8));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 8));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8(sc_raw);
    const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

    const uint32_t b_hi = hc_static_quant_e2m1x2_nodeq(yf.x * inv_sc, yf.y * inv_sc);
    uint32_t pack_hi = b_hi << ((lane8 & 3) * 8);
    pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 2, 4);
    pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 1, 4);
    const uint32_t pack_hi_other = __shfl_xor_sync(0xffffffffu, pack_hi, 4, 8);
    if (lane8 == 0) {
        *reinterpret_cast<uint2*>(X_mxf4_q4 + gid * 2) = make_uint2(pack_hi, pack_hi_other);
        X_mxf4_s1[gid] = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
    }
}

// High-occupancy vectorized Dynamic-HC post-layer writeback: `dim3(T, H/64)` x 32 threads
// Replaces slow `<<<T, 256>>>` scalar `hc_writeback_bf16_kernel` (32x more CTAs at T=1..32, bf16x2 loads!)
__global__ __launch_bounds__(32, 8)
void hc_dyn_writeback_bf16_fast_kernel(
    __nv_bfloat16*       __restrict__ X,          // [T, 4, H] BF16
    const __nv_bfloat16* __restrict__ block_out,  // [T, H] BF16
    const float*         __restrict__ inj,        // [T, 4] FP32 logits
    int T,
    int H
) {
    const int t  = blockIdx.x;
    const int kb = blockIdx.y;
    const int i0 = kb * 64 + threadIdx.x * 2;
    if (t >= T || i0 >= H) return;

    const float4 p4 = __ldg(reinterpret_cast<const float4*>(inj + static_cast<size_t>(t) * 4));
    const float ws[4] = {
        2.0f / (1.0f + __expf(-p4.x)),
        2.0f / (1.0f + __expf(-p4.y)),
        2.0f / (1.0f + __expf(-p4.z)),
        2.0f / (1.0f + __expf(-p4.w))
    };
    const float2 bf = __bfloat1622float2(
        __ldg(reinterpret_cast<const __nv_bfloat162*>(block_out + static_cast<size_t>(t) * H + i0)));
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t base = (static_cast<size_t>(t) * 4 + s) * H + i0;
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(X + base));
        *reinterpret_cast<__nv_bfloat162*>(X + base) =
            __floats2bfloat162_rn(fmaf(bf.x, ws[s], xf.x), fmaf(bf.y, ws[s], xf.y));
    }
}

inline void launch_hc_dyn_writeback_bf16_fast(
    __nv_bfloat16* X,
    const __nv_bfloat16* block_out,
    const float* inj,
    int T, int H,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || H <= 0) return;
    hc_dyn_writeback_bf16_fast_kernel<<<dim3(T, H >> 6), 32, 0, stream>>>(X, block_out, inj, T, H);
}

// ============================================================================
// REGIME 3: T == 1 Single-Token Decode (2 Launches, 0 X_norm HBM, 0 Spills!)
//   Kernel D1: `hc_dyn_fused_t1_rms_down_inj_kernel` (260 CTAs x 256T)
//     - READ-ONLY on X & block_out (zero write race; X updated in-place in D2!)
//     - Warps 0..3 own streams (0, 2), Warps 4..7 own streams (1, 3) -> 1 barrier!
//     - 2x upfront `ldg_stream_i4` (`evict_first`) prefetch -> 1 DRAM RTT!
//   Kernel D2: `hc_dyn_fused_t1_up_mix_wb_kernel` (32 CTAs x 512T)
//     - 8x upfront `ldg_stream_i4` (`evict_first`) prefetch -> 1 DRAM RTT!
//     - In-place X writeback + inline WHT-64 + optional inline MXF4!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_INJ>
__global__ __launch_bounds__(256, 2)
void hc_dyn_fused_t1_rms_down_inj_kernel(
    const __nv_bfloat16* __restrict__ X,           // [1, 4*H] BF16 (READ-ONLY)
    const __nv_bfloat16* __restrict__ block_out,   // [1, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,    // [1, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,       // [4*H]    FP32
    const int8_t*        __restrict__ W_down_q8,   // [R, 4*H] INT8
    const float*         __restrict__ W_down_sc,   // [R]      FP32
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 4*H] BF16 (unused if !HAS_INJ)
    __nv_bfloat16*       __restrict__ M_down,      // [1, R]   BF16
    float*               __restrict__ Inj_out,     // [1, 4]   FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out, // [1, 4]   FP32 (written by blockIdx.x == 0)
    int H, int R, float eps = 1e-6f
) {
    const int row  = blockIdx.x; // 0 .. R + (HAS_INJ ? 3 : -1)
    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool is_inj = (row >= R);
    if (is_inj && !HAS_INJ) return;
    const int r = is_inj ? (row - R) : row;
    const int H4 = 4 * H;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
    if constexpr (DO_WRITEBACK) {
        const float4 p4 = __ldg(reinterpret_cast<const float4*>(prev_inj));
        ws0 = 2.0f / (1.0f + __expf(-p4.x));
        ws1 = 2.0f / (1.0f + __expf(-p4.y));
        ws2 = 2.0f / (1.0f + __expf(-p4.z));
        ws3 = 2.0f / (1.0f + __expf(-p4.w));
    }

    // Fast path for H == 2048 (H4 == 8192):
    //   tid*16 in [0..4095]: warps 0..3 -> stream 0, warps 4..7 -> stream 1
    //   tid*16+4096 in [4096..8191]: warps 0..3 -> stream 2, warps 4..7 -> stream 3
    if (H == 2048) {
        const int half_w = warp >> 2; // 0 for warps 0..3, 1 for warps 4..7
        const int s0 = half_w;        // stream 0 or 1
        const int s1 = half_w + 2;    // stream 2 or 3
        const float w_s0 = (half_w == 0) ? ws0 : ws1;
        const float w_s1 = (half_w == 0) ? ws2 : ws3;
        const int i0 = tid * 16;      // 0..4080
        const int i1 = i0 + 4096;     // 4096..8176
        const int ch = i0 & 2047;     // 0..2032 inside stream

        // Load X[i0..+15] and X[i1..+15] + optional block_out[ch..+15]
        uint4 x0a = __ldg(reinterpret_cast<const uint4*>(X + i0));
        uint4 x0b = __ldg(reinterpret_cast<const uint4*>(X + i0 + 8));
        uint4 x1a = __ldg(reinterpret_cast<const uint4*>(X + i1));
        uint4 x1b = __ldg(reinterpret_cast<const uint4*>(X + i1 + 8));

        uint4 boa = make_uint4(0, 0, 0, 0), bob = make_uint4(0, 0, 0, 0);
        if constexpr (DO_WRITEBACK) {
            boa = __ldg(reinterpret_cast<const uint4*>(block_out + ch));
            bob = __ldg(reinterpret_cast<const uint4*>(block_out + ch + 8));
        }

        // Prefetch weights upfront!
        int4 wi0{}, wi1{};
        uint4 wfa0{}, wfb0{}, wfa1{}, wfb1{};
        if (is_inj) {
            const __nv_bfloat16* wr = W_inj + static_cast<size_t>(r) * 8192;
            wfa0 = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + i0),     l2_pol);
            wfb0 = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + i0 + 8), l2_pol);
            wfa1 = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + i1),     l2_pol);
            wfb1 = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + i1 + 8), l2_pol);
        } else {
            const int8_t* wr = W_down_q8 + static_cast<size_t>(r) * 8192;
            wi0 = ldg_stream_i4(reinterpret_cast<const int4*>(wr + i0), l2_pol);
            wi1 = ldg_stream_i4(reinterpret_cast<const int4*>(wr + i1), l2_pol);
        }

        auto proc16 = [&](const uint4& xa, const uint4& xb, int k_off, float w_s,
                          const int4& wi, const uint4& wfa, const uint4& wfb,
                          float& ss_out, float& dot_out) {
            const auto* xv0 = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const auto* xv1 = reinterpret_cast<const __nv_bfloat162*>(&xb);
            const auto* bv0 = reinterpret_cast<const __nv_bfloat162*>(&boa);
            const auto* bv1 = reinterpret_cast<const __nv_bfloat162*>(&bob);
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k_off));
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k_off + 4));
            const float4 g2 = __ldg(reinterpret_cast<const float4*>(gamma + k_off + 8));
            const float4 g3 = __ldg(reinterpret_cast<const float4*>(gamma + k_off + 12));

            float x_u[16];
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv0[p]);
                if constexpr (DO_WRITEBACK) {
                    const float2 bf = __bfloat1622float2(bv0[p]);
                    xf = __bfloat1622float2(__floats2bfloat162_rn(fmaf(bf.x, w_s, xf.x), fmaf(bf.y, w_s, xf.y)));
                }
                ss = fmaf(xf.x, xf.x, ss);
                ss = fmaf(xf.y, xf.y, ss);
                x_u[p * 2 + 0] = xf.x;
                x_u[p * 2 + 1] = xf.y;
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv1[p]);
                if constexpr (DO_WRITEBACK) {
                    const float2 bf = __bfloat1622float2(bv1[p]);
                    xf = __bfloat1622float2(__floats2bfloat162_rn(fmaf(bf.x, w_s, xf.x), fmaf(bf.y, w_s, xf.y)));
                }
                ss = fmaf(xf.x, xf.x, ss);
                ss = fmaf(xf.y, xf.y, ss);
                x_u[8 + p * 2 + 0] = xf.x;
                x_u[8 + p * 2 + 1] = xf.y;
            }
            x_u[0] *= g0.x; x_u[1] *= g0.y; x_u[2] *= g0.z; x_u[3] *= g0.w;
            x_u[4] *= g1.x; x_u[5] *= g1.y; x_u[6] *= g1.z; x_u[7] *= g1.w;
            x_u[8] *= g2.x; x_u[9] *= g2.y; x_u[10] *= g2.z; x_u[11] *= g2.w;
            x_u[12] *= g3.x; x_u[13] *= g3.y; x_u[14] *= g3.z; x_u[15] *= g3.w;

            float dot = 0.0f;
            if (is_inj) {
                const auto* wv0 = reinterpret_cast<const __nv_bfloat162*>(&wfa);
                const auto* wv1 = reinterpret_cast<const __nv_bfloat162*>(&wfb);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 wf = __bfloat1622float2(wv0[p]);
                    dot = fmaf(x_u[p * 2 + 0], wf.x, dot);
                    dot = fmaf(x_u[p * 2 + 1], wf.y, dot);
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 wf = __bfloat1622float2(wv1[p]);
                    dot = fmaf(x_u[8 + p * 2 + 0], wf.x, dot);
                    dot = fmaf(x_u[8 + p * 2 + 1], wf.y, dot);
                }
            } else {
                const int8_t* wb = reinterpret_cast<const int8_t*>(&wi);
                #pragma unroll
                for (int q = 0; q < 16; ++q) {
                    dot = fmaf(x_u[q], static_cast<float>(wb[q]), dot);
                }
            }
            ss_out = ss;
            dot_out = dot;
        };

        float ss0 = 0.0f, dot0 = 0.0f, ss1 = 0.0f, dot1 = 0.0f;
        proc16(x0a, x0b, i0, w_s0, wi0, wfa0, wfb0, ss0, dot0);
        proc16(x1a, x1b, i1, w_s1, wi1, wfa1, wfb1, ss1, dot1);

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ss0  += __shfl_down_sync(0xffffffffu, ss0,  o);
            dot0 += __shfl_down_sync(0xffffffffu, dot0, o);
            ss1  += __shfl_down_sync(0xffffffffu, ss1,  o);
            dot1 += __shfl_down_sync(0xffffffffu, dot1, o);
        }
        __shared__ float sm_ss[4][4];
        __shared__ float sm_dt[4][4];
        if (lane == 0) {
            const int wloc = warp & 3;
            sm_ss[s0][wloc] = ss0;
            sm_dt[s0][wloc] = dot0;
            sm_ss[s1][wloc] = ss1;
            sm_dt[s1][wloc] = dot1;
        }
        __syncthreads();

        if (tid == 0) {
            float total = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float ss_s = sm_ss[s][0] + sm_ss[s][1] + sm_ss[s][2] + sm_ss[s][3];
                const float dt_s = sm_dt[s][0] + sm_dt[s][1] + sm_dt[s][2] + sm_dt[s][3];
                const float ir   = rsqrtf(ss_s * (1.0f / 2048.0f) + eps);
                if (row == 0 && inv_rms_out != nullptr) inv_rms_out[s] = ir;
                total = fmaf(dt_s, ir, total);
            }
            if (is_inj) {
                Inj_out[r] = total * 0.25f;
            } else {
                const float scaled = total * __ldg(W_down_sc + r) * 0.25f;
                M_down[r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
            }
        }
        return;
    }

    // General H path (any H % 16 == 0)
    float ss_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dt_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float w_sg = (s == 0) ? ws0 : ((s == 1) ? ws1 : ((s == 2) ? ws2 : ws3));
        const int base_s = s * H;
        for (int c = tid * 8; c < H; c += 256 * 8) {
            const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + base_s + c));
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            uint4 braw = make_uint4(0, 0, 0, 0);
            if constexpr (DO_WRITEBACK) braw = __ldg(reinterpret_cast<const uint4*>(block_out + c));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw);
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + c));
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + c + 4));
            float xu[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv[p]);
                if constexpr (DO_WRITEBACK) {
                    const float2 bf = __bfloat1622float2(bv[p]);
                    xf = __bfloat1622float2(__floats2bfloat162_rn(fmaf(bf.x, w_sg, xf.x), fmaf(bf.y, w_sg, xf.y)));
                }
                ss_s[s] = fmaf(xf.x, xf.x, ss_s[s]);
                ss_s[s] = fmaf(xf.y, xf.y, ss_s[s]);
                xu[p * 2 + 0] = xf.x;
                xu[p * 2 + 1] = xf.y;
            }
            xu[0] *= g0.x; xu[1] *= g0.y; xu[2] *= g0.z; xu[3] *= g0.w;
            xu[4] *= g1.x; xu[5] *= g1.y; xu[6] *= g1.z; xu[7] *= g1.w;
            if (is_inj) {
                const uint4 wraw = ldg_stream_u4(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(r) * H4 + base_s + c), l2_pol);
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 wf = __bfloat1622float2(wv[p]);
                    dt_s[s] = fmaf(xu[p * 2 + 0], wf.x, dt_s[s]);
                    dt_s[s] = fmaf(xu[p * 2 + 1], wf.y, dt_s[s]);
                }
            } else {
                const int2 wraw = *reinterpret_cast<const int2*>(W_down_q8 + static_cast<size_t>(r) * H4 + base_s + c);
                const int8_t* wb = reinterpret_cast<const int8_t*>(&wraw);
                #pragma unroll
                for (int q = 0; q < 8; ++q) dt_s[s] = fmaf(xu[q], static_cast<float>(wb[q]), dt_s[s]);
            }
        }
    }
    __shared__ float sm_ss_g[4][8];
    __shared__ float sm_dt_g[4][8];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float vs = ss_s[s], vd = dt_s[s];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            vs += __shfl_down_sync(0xffffffffu, vs, o);
            vd += __shfl_down_sync(0xffffffffu, vd, o);
        }
        if (lane == 0) { sm_ss_g[s][warp] = vs; sm_dt_g[s][warp] = vd; }
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float vs = 0.0f, vd = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { vs += sm_ss_g[s][w]; vd += sm_dt_g[s][w]; }
            const float ir = rsqrtf(vs / static_cast<float>(H) + eps);
            if (row == 0 && inv_rms_out != nullptr) inv_rms_out[s] = ir;
            total = fmaf(vd, ir, total);
        }
        if (is_inj) {
            Inj_out[r] = total * 0.25f;
        } else {
            const float scaled = total * __ldg(W_down_sc + r) * 0.25f;
            M_down[r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
        }
    }
}

template <bool DO_WRITEBACK, bool EMIT_FP16_ROT, bool EMIT_MXF4_1T>
__global__ __launch_bounds__(512, 1)
void hc_dyn_fused_t1_up_mix_wb_kernel(
    __nv_bfloat16*       __restrict__ X,          // [1, 4*H] BF16 (updated in-place if DO_WRITEBACK!)
    const __nv_bfloat16* __restrict__ block_out,  // [1, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,   // [1, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ inv_rms,    // [1, 4]   FP32
    const float*         __restrict__ gamma,      // [4*H]    FP32
    const __nv_bfloat16* __restrict__ M_down,     // [1, R]   BF16
    const int8_t*        __restrict__ W_up_q8,    // [4*H, R] INT8
    const float*         __restrict__ W_up_sc,    // [4*H]    FP32
    __nv_bfloat16*       __restrict__ Y_out,      // [1, H]   BF16
    __half*              __restrict__ Y_rot,      // [1, H]   FP16 (used if EMIT_FP16_ROT)
    uint32_t*            __restrict__ Y_mxf4_q4,  // [1, H/8] E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             __restrict__ Y_mxf4_s1,  // [1, H/16] UE4M3 (used if EMIT_MXF4_1T)
    int H, int R
) {
    const int i_base = blockIdx.x * 64;
    if (i_base >= H) return;

    const int tid = threadIdx.x; // 512 threads = 32 half-warps (16 threads/row)
    const int hw  = tid >> 4;    // 0..31 -> ch0 = hw, ch1 = hw + 32
    const int hl  = tid & 15;    // 0..15 -> 16B int4 chunk (k = hl * 16)
    const int ch0 = hw;
    const int ch1 = hw + 32;

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    __shared__ float sh_y[64];

    const float4 ir4 = __ldg(reinterpret_cast<const float4*>(inv_rms));
    const float ir[4] = {ir4.x, ir4.y, ir4.z, ir4.w};
    float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (DO_WRITEBACK) {
        const float4 p4 = __ldg(reinterpret_cast<const float4*>(prev_inj));
        ws[0] = 2.0f / (1.0f + __expf(-p4.x));
        ws[1] = 2.0f / (1.0f + __expf(-p4.y));
        ws[2] = 2.0f / (1.0f + __expf(-p4.z));
        ws[3] = 2.0f / (1.0f + __expf(-p4.w));
    }

    float bo0 = 0.0f, bo1 = 0.0f;
    if constexpr (DO_WRITEBACK) {
        if (hl == 0) {
            bo0 = __bfloat162float(__ldg(block_out + i_base + ch0));
            bo1 = __bfloat162float(__ldg(block_out + i_base + ch1));
        }
    }

    float y0 = 0.0f, y1 = 0.0f;
    if (R == 256) {
        const int k = hl * 16;
        const uint4 mr0 = __ldg(reinterpret_cast<const uint4*>(M_down + k));
        const uint4 mr1 = __ldg(reinterpret_cast<const uint4*>(M_down + k + 8));
        const auto* mv0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
        const auto* mv1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
        float m[16];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(mv0[p]);
            const float2 f1 = __bfloat1622float2(mv1[p]);
            m[p * 2 + 0]     = f0.x; m[p * 2 + 1]     = f0.y;
            m[8 + p * 2 + 0] = f1.x; m[8 + p * 2 + 1] = f1.y;
        }

        int4 w0[4], w1[4];
        float sc0[4], sc1[4], xn0[4], xn1[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r0 = s * H + i_base + ch0;
            const int r1 = s * H + i_base + ch1;
            w0[s]  = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(r0) * 256 + k), l2_pol);
            w1[s]  = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(r1) * 256 + k), l2_pol);
            sc0[s] = __ldg(W_up_sc + r0);
            sc1[s] = __ldg(W_up_sc + r1);
            if (hl == 0) {
                float x0v = __bfloat162float(X[r0]);
                float x1v = __bfloat162float(X[r1]);
                if constexpr (DO_WRITEBACK) {
                    const __nv_bfloat16 nx0 = __float2bfloat16(fmaf(bo0, ws[s], x0v));
                    const __nv_bfloat16 nx1 = __float2bfloat16(fmaf(bo1, ws[s], x1v));
                    X[r0] = nx0;
                    X[r1] = nx1;
                    x0v = __bfloat162float(nx0);
                    x1v = __bfloat162float(nx1);
                }
                xn0[s] = x0v * ir[s] * __ldg(gamma + r0);
                xn1[s] = x1v * ir[s] * __ldg(gamma + r1);
            } else {
                xn0[s] = 0.0f;
                xn1[s] = 0.0f;
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int8_t* wb0 = reinterpret_cast<const int8_t*>(&w0[s]);
            const int8_t* wb1 = reinterpret_cast<const int8_t*>(&w1[s]);
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int q = 0; q < 16; ++q) {
                a0 = fmaf(m[q], static_cast<float>(wb0[q]), a0);
                a1 = fmaf(m[q], static_cast<float>(wb1[q]), a1);
            }
            a0 += __shfl_down_sync(0xffffffffu, a0, 8, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 4, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 2, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 1, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 8, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 4, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 2, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 1, 16);
            if (hl == 0) {
                y0 = fmaf(xn0[s], 1.0f / (1.0f + __expf(-(a0 * sc0[s]))), y0);
                y1 = fmaf(xn1[s], 1.0f / (1.0f + __expf(-(a1 * sc1[s]))), y1);
            }
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r0 = s * H + i_base + ch0;
            const int r1 = s * H + i_base + ch1;
            float a0 = 0.0f, a1 = 0.0f;
            for (int k = hl * 16; k < R; k += 256) {
                const uint4 mr0 = __ldg(reinterpret_cast<const uint4*>(M_down + k));
                const uint4 mr1 = __ldg(reinterpret_cast<const uint4*>(M_down + k + 8));
                const int4 wr0  = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(r0) * R + k), l2_pol);
                const int4 wr1  = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(r1) * R + k), l2_pol);
                const auto* mv0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
                const auto* mv1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
                const int8_t* wb0 = reinterpret_cast<const int8_t*>(&wr0);
                const int8_t* wb1 = reinterpret_cast<const int8_t*>(&wr1);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f0 = __bfloat1622float2(mv0[p]);
                    a0 = fmaf(f0.x, static_cast<float>(wb0[p * 2 + 0]), a0);
                    a0 = fmaf(f0.y, static_cast<float>(wb0[p * 2 + 1]), a0);
                    a1 = fmaf(f0.x, static_cast<float>(wb1[p * 2 + 0]), a1);
                    a1 = fmaf(f0.y, static_cast<float>(wb1[p * 2 + 1]), a1);
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f1 = __bfloat1622float2(mv1[p]);
                    a0 = fmaf(f1.x, static_cast<float>(wb0[8 + p * 2 + 0]), a0);
                    a0 = fmaf(f1.y, static_cast<float>(wb0[8 + p * 2 + 1]), a0);
                    a1 = fmaf(f1.x, static_cast<float>(wb1[8 + p * 2 + 0]), a1);
                    a1 = fmaf(f1.y, static_cast<float>(wb1[8 + p * 2 + 1]), a1);
                }
            }
            a0 += __shfl_down_sync(0xffffffffu, a0, 8, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 4, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 2, 16);
            a0 += __shfl_down_sync(0xffffffffu, a0, 1, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 8, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 4, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 2, 16);
            a1 += __shfl_down_sync(0xffffffffu, a1, 1, 16);
            if (hl == 0) {
                float x0v = __bfloat162float(X[r0]);
                float x1v = __bfloat162float(X[r1]);
                if constexpr (DO_WRITEBACK) {
                    const __nv_bfloat16 nx0 = __float2bfloat16(fmaf(bo0, ws[s], x0v));
                    const __nv_bfloat16 nx1 = __float2bfloat16(fmaf(bo1, ws[s], x1v));
                    X[r0] = nx0;
                    X[r1] = nx1;
                    x0v = __bfloat162float(nx0);
                    x1v = __bfloat162float(nx1);
                }
                const float xn0 = x0v * ir[s] * __ldg(gamma + r0);
                const float xn1 = x1v * ir[s] * __ldg(gamma + r1);
                y0 = fmaf(xn0, 1.0f / (1.0f + __expf(-(a0 * __ldg(W_up_sc + r0)))), y0);
                y1 = fmaf(xn1, 1.0f / (1.0f + __expf(-(a1 * __ldg(W_up_sc + r1)))), y1);
            }
        }
    }

    if (hl == 0) {
        sh_y[ch0] = y0 * 0.25f;
        sh_y[ch1] = y1 * 0.25f;
    }
    __syncthreads();

    if (tid < 32) {
        const int c0 = tid * 2;
        float a = sh_y[c0];
        float b = sh_y[c0 + 1];
        const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
        if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + i_base + c0) = y2;
        if constexpr (EMIT_FP16_ROT) {
            if (Y_rot != nullptr) {
                float ra = a, rb = b;
                hc_dyn_wht64_warp(ra, rb, tid);
                *reinterpret_cast<__half2*>(Y_rot + i_base + c0) = __floats2half2_rn(ra, rb);
            }
        }
        if constexpr (EMIT_MXF4_1T) {
            if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                const size_t gid = static_cast<size_t>(blockIdx.x) * 4 + (tid >> 3);
                hc_dyn_emit_mxf4_g16_lane8(y2, tid & 7, gid, Y_mxf4_q4, Y_mxf4_s1);
            }
        }
    }
}

// ============================================================================
// REGIME 2: Small-T Batched Decode (T = 2..32; T = 33..64 runs 2x <=32 chunks)
//   Kernel S1: `hc_dyn_fused_small_t_rms_down_inj_kernel<DO_WB, HAS_INJ, T_MAX>`
//     - Grid: dim3(R/16 + (HAS_INJ ? 1 : 0), 8) = 136 CTAs x 256T (1 wave on 170 SMs!)
//     - Eliminates `hc_wb_per_stream_rmsnorm` completely (READ-ONLY on X & block_out!)
//     - Overflow-proof per-(tok, 256) dynamic FP16 TC `m16n8k16` for W_down (1x unpack, 8 barriers!)
//     - Native BF16 TC `m16n8k16` for W_inj (0 tail straggler!)
//     - Self-resetting SK=8 turnstile computes exact `inv_rms[T, 4]`, `M_down[T, R]`, `Inj_out[T, 4]`!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_INJ, int T_MAX>
__global__ __launch_bounds__(256, 2)
void hc_dyn_fused_small_t_rms_down_inj_kernel(
    const __nv_bfloat16* __restrict__ X,           // [T, 4*H] BF16 (READ-ONLY!)
    const __nv_bfloat16* __restrict__ block_out,   // [T, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,    // [T, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,       // [4*H]    FP32
    const int8_t*        __restrict__ W_down_q8,   // [R, 4*H] INT8
    const float*         __restrict__ W_down_sc,   // [R]      FP32
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 4*H] BF16 (unused if !HAS_INJ)
    float*               __restrict__ partial,     // [8, R_tot, T_MAX] FP32
    float*               __restrict__ ss_part,     // [R/16 + 1, 8, T_MAX] FP32
    __nv_bfloat16*       __restrict__ M_down,      // [T, R]   BF16
    float*               __restrict__ Inj_out,     // [T, 4]   FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out, // [T, 4]   FP32 (written by bx == 0)
    uint32_t*            __restrict__ sk_done,     // [R/16 + 1] self-resetting turnstile
    int H, int R, int R_tot, int T, float eps = 1e-6f
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int SK      = 8;
    constexpr int N_TILES = T_MAX / 8; // 1, 2, or 4
    constexpr int TK_MASK = T_MAX - 1;
    constexpr int RR_SH   = (T_MAX == 32) ? 5 : ((T_MAX == 16) ? 4 : 3);

    const int bx   = blockIdx.x;
    const int sk   = blockIdx.y; // 0..7 -> stream s = sk >> 1 (0..3), half = sk & 1
    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    const int H4        = 4 * H;
    const int st_s      = sk >> 1;      // 0..3
    const int k_per_cta = H4 / SK;      // H / 2 (1024 for H=2048)
    const int k_beg     = sk * k_per_cta;
    const int k_end     = k_beg + k_per_cta;
    const int stream_k0 = st_s * H;

    // Precompute writeback scale ws_tok[pt] for this warp's tokens (tk = warp + pt*8)
    float ws_tok[N_TILES];
    #pragma unroll
    for (int pt = 0; pt < N_TILES; ++pt) {
        const int tk = warp + pt * 8;
        if constexpr (DO_WRITEBACK) {
            ws_tok[pt] = (tk < T) ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st_s)))) : 0.0f;
        } else {
            ws_tok[pt] = 0.0f;
        }
    }

    // Shared union across BOTH `bx == R/16` (BF16 TC W_inj) and `bx < R/16` (FP16 TC W_down)
    // so static SMEM stays <= 21.1 KB (4 CTAs/SM instead of 2 CTAs/SM!)
    constexpr int M_TILES_INJ = (T_MAX == 32) ? 2 : 1;
    constexpr int XB_ROWS_INJ = M_TILES_INJ * 16;
    union ShSmallTDown {
        struct {
            __nv_bfloat16 xb[XB_ROWS_INJ][256]; // 8 KB (T<=16) or 16 KB (T=32)
            __nv_bfloat16 wi[8][256];           // 4 KB
        } inj_k;
        float inj_sm[8][T_MAX][4];              // <= 4 KB
        struct {
            int8_t w[16][256];                  //  4,096 B
            __half x[T_MAX][256];               // 16,384 B (T=32) / 8,192 B (T=16) / 4,096 B (T=8)
            float  xsc[T_MAX];                  //    128 B
        } k;
        float sm[8][16][T_MAX];                 // 16,384 B (T=32) / 8,192 B (T=16) / 4,096 B (T=8)
    };
    __shared__ alignas(16) ShSmallTDown sh;
    __shared__ float sh_ir[T_MAX][4];
    __shared__ int sh_is_last;

    // ---- Optional final bx == R/16: Native BF16 TC `W_inj` (0 tail straggler!) ----
    if (bx * 16 >= R) {
        if constexpr (!HAS_INJ) return;
        constexpr int M_TILES = M_TILES_INJ;

        float acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
        float ss_tok[N_TILES];
        #pragma unroll
        for (int pt = 0; pt < N_TILES; ++pt) ss_tok[pt] = 0.0f;

        for (int k0 = k_beg; k0 < k_end; k0 += 256) {
            // Load W_inj[0..3, k0..k0+255] (128 threads x 8 BF16 = 1024 BF16) + zero rows 4..7
            if (tid < 128) {
                const int wr = tid >> 5;       // 0..3
                const int wc = (tid & 31) * 8; // 0..248
                *reinterpret_cast<uint4*>(&sh.inj_k.wi[wr][wc]) =
                    __ldg(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(wr) * H4 + k0 + wc));
                *reinterpret_cast<uint4*>(&sh.inj_k.wi[wr + 4][wc]) = make_uint4(0, 0, 0, 0);
            }
            const int x_col = lane * 8;
            const int bo_col = (k0 - stream_k0) + x_col;
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_col));
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_col + 4));

            #pragma unroll
            for (int pt = 0; pt < N_TILES; ++pt) {
                const int tk = warp + pt * 8;
                if (tk < T) {
                    const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * H4 + k0 + x_col));
                    const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                    uint4 braw = make_uint4(0, 0, 0, 0);
                    if constexpr (DO_WRITEBACK) {
                        braw = __ldg(reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(tk) * H + bo_col));
                    }
                    const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw);
                    float f[8];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 xf = __bfloat1622float2(xv[p]);
                        if constexpr (DO_WRITEBACK) {
                            const float2 bf = __bfloat1622float2(bv[p]);
                            xf = __bfloat1622float2(__floats2bfloat162_rn(
                                fmaf(bf.x, ws_tok[pt], xf.x), fmaf(bf.y, ws_tok[pt], xf.y)));
                        }
                        ss_tok[pt] = fmaf(xf.x, xf.x, ss_tok[pt]);
                        ss_tok[pt] = fmaf(xf.y, xf.y, ss_tok[pt]);
                        f[p * 2 + 0] = xf.x;
                        f[p * 2 + 1] = xf.y;
                    }
                    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh.inj_k.xb[tk][x_col]);
                    dst[0] = __floats2bfloat162_rn(f[0] * g0.x, f[1] * g0.y);
                    dst[1] = __floats2bfloat162_rn(f[2] * g0.z, f[3] * g0.w);
                    dst[2] = __floats2bfloat162_rn(f[4] * g1.x, f[5] * g1.y);
                    dst[3] = __floats2bfloat162_rn(f[6] * g1.z, f[7] * g1.w);
                } else {
                    *reinterpret_cast<uint4*>(&sh.inj_k.xb[tk][x_col]) = make_uint4(0, 0, 0, 0);
                }
            }
            if constexpr (T_MAX == 8) {
                *reinterpret_cast<uint4*>(&sh.inj_k.xb[8 + warp][x_col]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            // 8 warps split k=256 into 32 each -> 2 BF16 m16n8k16 MMAs per M-tile!
            const int wk = warp * 32;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const int kc = wk + ks;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.wi[g][kc + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.wi[g][kc + 8 + tl * 2]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int mr0 = mt * 16 + g;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xb[mr0][kc + tl * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xb[mr0 + 8][kc + tl * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xb[mr0][kc + 8 + tl * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xb[mr0 + 8][kc + 8 + tl * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncthreads();
        }

        // Write ss_part for this bx & sk
        #pragma unroll
        for (int pt = 0; pt < N_TILES; ++pt) {
            float ss = ss_tok[pt];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            const int tk = warp + pt * 8;
            if (lane == 0 && tk < T) {
                ss_part[(static_cast<size_t>(bx) * SK + sk) * T_MAX + tk] = ss;
            }
        }

        // Reduce 8 warps of BF16 MMA accumulators -> partial[sk, R + 0..3, tk]
        if (tl < 2) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int tk0 = mt * 16 + g;
                const int tk1 = tk0 + 8;
                if (tk0 < T_MAX) {
                    sh.inj_sm[warp][tk0][tl * 2 + 0] = acc[mt][0];
                    sh.inj_sm[warp][tk0][tl * 2 + 1] = acc[mt][1];
                }
                if (tk1 < T_MAX) {
                    sh.inj_sm[warp][tk1][tl * 2 + 0] = acc[mt][2];
                    sh.inj_sm[warp][tk1][tl * 2 + 1] = acc[mt][3];
                }
            }
        }
        __syncthreads();

        if (tid < 4 * T_MAX) {
            const int rr = tid >> RR_SH;
            const int tk = tid & TK_MASK;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sh.inj_sm[w][tk][rr];
            partial[(static_cast<size_t>(sk) * R_tot + (R + rr)) * T_MAX + tk] = sum;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
            sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
            if (sh_is_last) sk_done[bx] = 0u;
        }
        __syncthreads();
        if (sh_is_last) {
            if (tid < 4 * T_MAX) {
                const int s  = tid >> RR_SH;
                const int tk = tid & TK_MASK;
                if (tk < T) {
                    const float s0 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 0)) * T_MAX + tk]);
                    const float s1 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 1)) * T_MAX + tk]);
                    sh_ir[tk][s] = rsqrtf((s0 + s1) / static_cast<float>(H) + eps);
                } else {
                    sh_ir[tk][s] = 0.0f;
                }
            }
            __syncthreads();
            if (tid < 4 * T_MAX) {
                const int rr = tid >> RR_SH;
                const int tk = tid & TK_MASK;
                if (tk < T && Inj_out != nullptr) {
                    float v = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float p0 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 0) * R_tot + (R + rr)) * T_MAX + tk]);
                        const float p1 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 1) * R_tot + (R + rr)) * T_MAX + tk]);
                        v = fmaf(p0 + p1, sh_ir[tk][s], v);
                    }
                    Inj_out[static_cast<size_t>(tk) * 4 + rr] = v * 0.25f;
                }
            }
        }
        return;
    }

    // ---- Main bx < R/16: Overflow-Proof Dynamic-Scaled FP16 TC `W_down` ----
    const int r_base = bx * 16;

    const int w_row = tid >> 4;
    const int w_col = (tid & 15) * 16;
    const __half2 bias = __float2half2_rn(-1152.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float d_tot[N_TILES][4];
    float ss_tok[N_TILES];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_tot[nt_i][0] = d_tot[nt_i][1] = d_tot[nt_i][2] = d_tot[nt_i][3] = 0.0f;
        ss_tok[nt_i] = 0.0f;
    }

    auto step_k256 = [&](int k0, const int4& w_val) {
        *reinterpret_cast<int4*>(&sh.k.w[w_row][w_col]) = w_val;
        const int x_col  = lane * 8;
        const int bo_col = (k0 - stream_k0) + x_col;
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_col));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_col + 4));

        #pragma unroll
        for (int pt = 0; pt < N_TILES; ++pt) {
            const int tk = warp + pt * 8;
            __half2* xdst = reinterpret_cast<__half2*>(&sh.k.x[tk][x_col]);
            if (tk < T) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * H4 + k0 + x_col));
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                uint4 braw = make_uint4(0, 0, 0, 0);
                if constexpr (DO_WRITEBACK) {
                    braw = __ldg(reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(tk) * H + bo_col));
                }
                const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw);
                float v[8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 xf = __bfloat1622float2(xv[p]);
                    if constexpr (DO_WRITEBACK) {
                        const float2 bf = __bfloat1622float2(bv[p]);
                        xf = __bfloat1622float2(__floats2bfloat162_rn(
                            fmaf(bf.x, ws_tok[pt], xf.x), fmaf(bf.y, ws_tok[pt], xf.y)));
                    }
                    ss_tok[pt] = fmaf(xf.x, xf.x, ss_tok[pt]);
                    ss_tok[pt] = fmaf(xf.y, xf.y, ss_tok[pt]);
                    v[p * 2 + 0] = xf.x;
                    v[p * 2 + 1] = xf.y;
                }
                v[0] *= g0.x; v[1] *= g0.y; v[2] *= g0.z; v[3] *= g0.w;
                v[4] *= g1.x; v[5] *= g1.y; v[6] *= g1.z; v[7] *= g1.w;

                // Per-(tok, 256) warp dynamic scaling -> [-16, 16] FP16 (0 overflow, 0 subnormal!)
                float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                                   fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float xsc     = (amax > 1e-12f) ? (amax * (1.0f / 16.0f)) : 0.0f;
                const float inv_xsc = (amax > 1e-12f) ? (16.0f / amax) : 0.0f;
                if (lane == 0) sh.k.xsc[tk] = xsc;
                xdst[0] = __floats2half2_rn(v[0] * inv_xsc, v[1] * inv_xsc);
                xdst[1] = __floats2half2_rn(v[2] * inv_xsc, v[3] * inv_xsc);
                xdst[2] = __floats2half2_rn(v[4] * inv_xsc, v[5] * inv_xsc);
                xdst[3] = __floats2half2_rn(v[6] * inv_xsc, v[7] * inv_xsc);
            } else {
                if (lane == 0) sh.k.xsc[tk] = 0.0f;
                const __half2 z2 = __float2half2_rn(0.0f);
                xdst[0] = z2; xdst[1] = z2; xdst[2] = z2; xdst[3] = z2;
            }
        }
        __syncthreads();

        float d_step[N_TILES][4];
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            d_step[nt_i][0] = d_step[nt_i][1] = d_step[nt_i][2] = d_step[nt_i][3] = 0.0f;
        }
        const int wk = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t a0 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[g][kc + tl * 2]), bias);
            const uint32_t a1 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[g + 8][kc + tl * 2]), bias);
            const uint32_t a2 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[g][kc + 8 + tl * 2]), bias);
            const uint32_t a3 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[g + 8][kc + 8 + tl * 2]), bias);
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[nt_i * 8 + g][kc + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[nt_i * 8 + g][kc + 8 + tl * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(d_step[nt_i][0]), "+f"(d_step[nt_i][1]),
                      "+f"(d_step[nt_i][2]), "+f"(d_step[nt_i][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const float sc0 = sh.k.xsc[nt_i * 8 + tl * 2 + 0];
            const float sc1 = sh.k.xsc[nt_i * 8 + tl * 2 + 1];
            d_tot[nt_i][0] = fmaf(d_step[nt_i][0], sc0, d_tot[nt_i][0]);
            d_tot[nt_i][1] = fmaf(d_step[nt_i][1], sc1, d_tot[nt_i][1]);
            d_tot[nt_i][2] = fmaf(d_step[nt_i][2], sc0, d_tot[nt_i][2]);
            d_tot[nt_i][3] = fmaf(d_step[nt_i][3], sc1, d_tot[nt_i][3]);
        }
        __syncthreads();
    };

    if (k_per_cta == 1024) {
        const int8_t* wptr = W_down_q8 + static_cast<size_t>(r_base + w_row) * H4 + k_beg + w_col;
        int4 w_all[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            w_all[p] = ldg_stream_i4(reinterpret_cast<const int4*>(wptr + p * 256), l2_pol);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            step_k256(k_beg + p * 256, w_all[p]);
        }
    } else {
        for (int k0 = k_beg; k0 < k_end; k0 += 256) {
            const int4 w_val = ldg_stream_i4(
                reinterpret_cast<const int4*>(W_down_q8 + static_cast<size_t>(r_base + w_row) * H4 + k0 + w_col), l2_pol);
            step_k256(k0, w_val);
        }
    }

    // Write ss_part for this bx & sk (warp-reduced across 32 lanes, zero extra SMEM!)
    #pragma unroll
    for (int pt = 0; pt < N_TILES; ++pt) {
        float ss = ss_tok[pt];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        const int tk = warp + pt * 8;
        if (lane == 0 && tk < T) {
            ss_part[(static_cast<size_t>(bx) * SK + sk) * T_MAX + tk] = ss;
        }
    }

    // Reduce 8 warps across sh.sm[8][16][T_MAX] -> partial[sk, r, tk]
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        sh.sm[warp][g][nt_i * 8 + tl * 2 + 0]     = d_tot[nt_i][0];
        sh.sm[warp][g][nt_i * 8 + tl * 2 + 1]     = d_tot[nt_i][1];
        sh.sm[warp][g + 8][nt_i * 8 + tl * 2 + 0] = d_tot[nt_i][2];
        sh.sm[warp][g + 8][nt_i * 8 + tl * 2 + 1] = d_tot[nt_i][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * T_MAX; idx += 256) {
        const int rr = idx >> RR_SH;
        const int tk = idx & TK_MASK;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sh.sm[w][rr][tk];
        partial[(static_cast<size_t>(sk) * R_tot + (r_base + rr)) * T_MAX + tk] = sum;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[bx] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid < 4 * T_MAX) {
        const int s  = tid >> RR_SH;
        const int tk = tid & TK_MASK;
        if (tk < T) {
            const float s0 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 0)) * T_MAX + tk]);
            const float s1 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 1)) * T_MAX + tk]);
            const float ir = rsqrtf((s0 + s1) / static_cast<float>(H) + eps);
            sh_ir[tk][s] = ir;
            if (bx == 0 && inv_rms_out != nullptr) inv_rms_out[static_cast<size_t>(tk) * 4 + s] = ir;
        } else {
            sh_ir[tk][s] = 0.0f;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * T_MAX; idx += 256) {
        const int rr = idx >> RR_SH;
        const int tk = idx & TK_MASK;
        if (tk < T) {
            const int r = r_base + rr;
            float v = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float p0 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 0) * R_tot + r) * T_MAX + tk]);
                const float p1 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 1) * R_tot + r) * T_MAX + tk]);
                v = fmaf(p0 + p1, sh_ir[tk][s], v);
            }
            const float scaled = v * __ldg(W_down_sc + r) * 0.25f;
            M_down[static_cast<size_t>(tk) * R + r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
        }
    }
}

// Kernel S2A (WHT-64 / 64-ch fused epilogue): `H / 64` CTAs x 512T (16 warps = 4 ch-tiles x 4 streams)
//   - Fuses W_up FP16 TC + in-place X writeback + inline WHT-64 + optional inline MXF4!
//   - At T_MAX=32, processes epilogue in 2 halves of 16 tokens -> SMEM = 33 KB (2 CTAs/SM, 0 spills!)
template <bool DO_WRITEBACK, bool EMIT_FP16_ROT, bool EMIT_MXF4_1T, int T_MAX>
__global__ __launch_bounds__(512, 1)
void hc_dyn_fused_small_t_up_mix_wb_h64_kernel(
    __nv_bfloat16*       __restrict__ X,          // [T, 4*H] BF16 (updated in-place if DO_WRITEBACK!)
    const __nv_bfloat16* __restrict__ block_out,  // [T, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,   // [T, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ inv_rms,    // [T, 4]   FP32
    const float*         __restrict__ gamma,      // [4*H]    FP32
    const __nv_bfloat16* __restrict__ M_down,     // [T, R]   BF16
    const int8_t*        __restrict__ W_up_q8,    // [4*H, R] INT8
    const float*         __restrict__ W_up_sc,    // [4*H]    FP32
    __nv_bfloat16*       __restrict__ Y_out,      // [T, H]   BF16
    __half*              __restrict__ Y_rot,      // [T, H]   FP16 (used if EMIT_FP16_ROT)
    uint32_t*            __restrict__ Y_mxf4_q4,  // [T, H/8] E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             __restrict__ Y_mxf4_s1,  // [T, H/16] UE4M3 (used if EMIT_MXF4_1T)
    int H, int R, int T
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES  = T_MAX / 8;
    constexpr int EPI_TOKS = (T_MAX == 32) ? 16 : T_MAX;
    constexpr int N_HALVES = (T_MAX == 32) ? 2 : 1;

    const int i_base = blockIdx.x * 64;
    if (i_base >= H) return;

    const int tid  = threadIdx.x; // 512 threads = 16 warps
    const int warp = tid >> 5;
    const int cn   = warp >> 2;   // 0..3 -> 16-ch tile within 64-ch block
    const int s    = warp & 3;    // 0..3 -> HC stream
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    __shared__ alignas(16) __half sh_m[T_MAX][320]; // <= 20 KB (supports R <= 320)
    union ShUp {
        int8_t w[16][16][64];              // 16,384 B
        float  y[4][EPI_TOKS][65];         // 16,640 B (T=16/32) or 8,320 B (T=8)
    };
    __shared__ alignas(16) ShUp sh;
    __shared__ float sh_ir[T_MAX][4];
    __shared__ float sh_ws[T_MAX][4];

    if (tid < T_MAX * 4) {
        const int tk = tid >> 2;
        const int st = tid & 3;
        sh_ir[tk][st] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + st) : 0.0f;
        if constexpr (DO_WRITEBACK) {
            sh_ws[tk][st] = (tk < T) ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st)))) : 0.0f;
        }
    }

    const int u4_per_row = R >> 3;
    const int tot_u4 = T_MAX * u4_per_row;
    for (int idx = tid; idx < tot_u4; idx += 512) {
        const int tk = idx / u4_per_row;
        const int ki = (idx % u4_per_row) * 8;
        __half2* dst = reinterpret_cast<__half2*>(&sh_m[tk][ki]);
        if (tk < T) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * R + ki));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            dst[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
            dst[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
            dst[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
            dst[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
        } else {
            const __half2 z2 = __float2half2_rn(0.0f);
            dst[0] = z2; dst[1] = z2; dst[2] = z2; dst[3] = z2;
        }
    }

    const int row_base = s * H + i_base + cn * 16;
    const int ld_r0 = lane >> 2;
    const int ld_r1 = ld_r0 + 8;
    const int ld_c  = (lane & 3) * 16;
    const __half2 bias = __float2half2_rn(-1152.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    if (R == 256) {
        int4 wr0[4], wr1[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = p * 64;
            wr0[p] = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * 256 + k0 + ld_c), l2_pol);
            wr1[p] = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * 256 + k0 + ld_c), l2_pol);
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = p * 64;
            *reinterpret_cast<int4*>(&sh.w[warp][ld_r0][ld_c]) = wr0[p];
            *reinterpret_cast<int4*>(&sh.w[warp][ld_r1][ld_c]) = wr1[p];
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const uint32_t a0 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.w[warp][g][ks + tl * 2]), bias);
                const uint32_t a1 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.w[warp][g + 8][ks + tl * 2]), bias);
                const uint32_t a2 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.w[warp][g][ks + 8 + tl * 2]), bias);
                const uint32_t a3 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.w[warp][g + 8][ks + 8 + tl * 2]), bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + tl * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + 8 + tl * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncwarp();
        }
    } else {
        __syncthreads();
        for (int k0 = 0; k0 < R; k0 += 64) {
            *reinterpret_cast<int4*>(&sh.w[warp][ld_r0][ld_c]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * R + k0 + ld_c), l2_pol);
            *reinterpret_cast<int4*>(&sh.w[warp][ld_r1][ld_c]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * R + k0 + ld_c), l2_pol);
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const uint32_t a0 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.w[warp][g][ks + tl * 2]), bias);
                const uint32_t a1 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.w[warp][g + 8][ks + tl * 2]), bias);
                const uint32_t a2 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.w[warp][g][ks + 8 + tl * 2]), bias);
                const uint32_t a3 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.w[warp][g + 8][ks + 8 + tl * 2]), bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + tl * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_m[nt_i * 8 + g][k0 + ks + 8 + tl * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncwarp();
        }
    }
    __syncthreads(); // Done reading sh.w; safe to reuse union as sh.y!

    const int H4  = 4 * H;
    const int r0  = row_base + g;
    const int r1  = row_base + g + 8;
    const int ch0 = cn * 16 + g;
    const int ch1 = ch0 + 8;
    const float sc0 = __ldg(W_up_sc + r0);
    const float sc1 = __ldg(W_up_sc + r1);
    const float gm0 = __ldg(gamma + r0);
    const float gm1 = __ldg(gamma + r1);

    constexpr int NT_PER_HALF = N_TILES / N_HALVES;
    #pragma unroll
    for (int half = 0; half < N_HALVES; ++half) {
        #pragma unroll
        for (int nt_loc = 0; nt_loc < NT_PER_HALF; ++nt_loc) {
            const int nt_i = half * NT_PER_HALF + nt_loc;
            const int tk_l0 = nt_loc * 8 + tl * 2;
            const int tk_l1 = tk_l0 + 1;
            const int tk0   = half * EPI_TOKS + tk_l0;
            const int tk1   = tk0 + 1;

            auto eval_elem = [&](int tk, int row_ch, int ch_off, float sc_w, float gm_w, float logit) -> float {
                if (tk >= T) return 0.0f;
                const size_t x_idx = static_cast<size_t>(tk) * H4 + row_ch;
                float xv = __bfloat162float(X[x_idx]);
                if constexpr (DO_WRITEBACK) {
                    const float bv = __bfloat162float(__ldg(block_out + static_cast<size_t>(tk) * H + i_base + ch_off));
                    const __nv_bfloat16 nx = __float2bfloat16(fmaf(bv, sh_ws[tk][s], xv));
                    X[x_idx] = nx;
                    xv = __bfloat162float(nx);
                }
                const float xn = xv * sh_ir[tk][s] * gm_w;
                return xn / (1.0f + __expf(-(logit * sc_w)));
            };

            sh.y[s][tk_l0][ch0] = eval_elem(tk0, r0, ch0, sc0, gm0, d[nt_i][0]);
            sh.y[s][tk_l1][ch0] = eval_elem(tk1, r0, ch0, sc0, gm0, d[nt_i][1]);
            sh.y[s][tk_l0][ch1] = eval_elem(tk0, r1, ch1, sc1, gm1, d[nt_i][2]);
            sh.y[s][tk_l1][ch1] = eval_elem(tk1, r1, ch1, sc1, gm1, d[nt_i][3]);
        }
        __syncthreads();

        if (warp < EPI_TOKS) {
            const int tk = half * EPI_TOKS + warp;
            if (tk < T) {
                const int c0 = lane * 2;
                float a = (sh.y[0][warp][c0]     + sh.y[1][warp][c0]     + sh.y[2][warp][c0]     + sh.y[3][warp][c0])     * 0.25f;
                float b = (sh.y[0][warp][c0 + 1] + sh.y[1][warp][c0 + 1] + sh.y[2][warp][c0 + 1] + sh.y[3][warp][c0 + 1]) * 0.25f;
                const size_t yoff = static_cast<size_t>(tk) * H + i_base + c0;
                const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + yoff) = y2;
                if constexpr (EMIT_FP16_ROT) {
                    if (Y_rot != nullptr) {
                        float ra = a, rb = b;
                        hc_dyn_wht64_warp(ra, rb, lane);
                        *reinterpret_cast<__half2*>(Y_rot + yoff) = __floats2half2_rn(ra, rb);
                    }
                }
                if constexpr (EMIT_MXF4_1T) {
                    if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                        const size_t gid = static_cast<size_t>(tk) * (H >> 4) + static_cast<size_t>(blockIdx.x) * 4 + (lane >> 3);
                        hc_dyn_emit_mxf4_g16_lane8(y2, lane & 7, gid, Y_mxf4_q4, Y_mxf4_s1);
                    }
                }
            }
        }
        if constexpr (N_HALVES > 1) {
            if (half + 1 < N_HALVES) __syncthreads();
        }
    }
}

// Kernel S2C (128-CTA High-Occupancy WHT-64 path for EMIT_FP16_ROT=true, H64-INT8 / H64-INT6!):
//   - Grid: `dim3(H >> 6, 4)` = 128 CTAs x 128T (4x SM occupancy vs 32-CTA `h64_kernel`: 128 / 170 SMs!)
//   - Each CTA owns 1 WHT-64 group (64 ch) x 1 HC stream `s = blockIdx.y`, runs 4 warps x 16 ch of `W_up_q8`
//     (exact same per-CTA weight footprint as `128cta_kernel`) + in-place X writeback + L2-hot turnstile!
//   - Last-finisher CTA of the 4 streams reduces in deterministic `s = 0..3` order via `ld.global.cg.v2.f32`,
//     writes BF16 `Y_out`, runs inline `hc_dyn_wht64_warp`, and writes FP16 `Y_rot` (2 launches total, 0 spills!).
template <bool DO_WRITEBACK, bool EMIT_FP16_ROT, bool EMIT_MXF4_1T, int T_MAX>
__global__ __launch_bounds__(128, 4)
void hc_dyn_fused_small_t_up_mix_wb_h64_128cta_kernel(
    __nv_bfloat16*       __restrict__ X,          // [T, 4*H] BF16 (updated in-place if DO_WRITEBACK!)
    const __nv_bfloat16* __restrict__ block_out,  // [T, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,   // [T, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ inv_rms,    // [T, 4]   FP32
    const float*         __restrict__ gamma,      // [4*H]    FP32
    const __nv_bfloat16* __restrict__ M_down,     // [T, R]   BF16
    const int8_t*        __restrict__ W_up_q8,    // [4*H, R] INT8
    const float*         __restrict__ W_up_sc,    // [4*H]    FP32
    __nv_bfloat16*       __restrict__ Y_out,      // [T, H]   BF16
    __half*              __restrict__ Y_rot,      // [T, H]   FP16 (used if EMIT_FP16_ROT)
    uint32_t*            __restrict__ Y_mxf4_q4,  // [T, H/8] E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             __restrict__ Y_mxf4_s1,  // [T, H/16] UE4M3 (used if EMIT_MXF4_1T)
    float*               __restrict__ y_part,     // [H/64, 4, T, 64] FP32 L2-hot turnstile scratch
    uint32_t*            __restrict__ sk_done,    // [H/64] zero-init self-resetting turnstile counters
    int H, int R, int T
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES = T_MAX / 8;

    const int bx     = blockIdx.x;
    const int i_base = bx * 64;
    const int s      = blockIdx.y; // 0..3 -> HC stream
    if (i_base >= H) return;

    const int tid  = threadIdx.x; // 128 threads = 4 warps (warp cn = 0..3 -> 16-ch tile within 64-ch group)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    union ShMem {
        struct {
            __half m[T_MAX][320]; // <= 20 KB (supports R <= 320)
            int8_t w[4][16][64];  //  4 KB
        } k;
        float y_loc[T_MAX][65];   // <= 8.3 KB (padded +1 -> zero bank conflicts!)
    };
    __shared__ alignas(16) ShMem sh;
    __shared__ float sh_ir[T_MAX];
    __shared__ float sh_ws[T_MAX];
    __shared__ int   sh_is_last;

    if (tid < T_MAX) {
        sh_ir[tid] = (tid < T) ? __ldg(inv_rms + static_cast<size_t>(tid) * 4 + s) : 0.0f;
        if constexpr (DO_WRITEBACK) {
            sh_ws[tid] = (tid < T) ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tid) * 4 + s)))) : 0.0f;
        }
    }

    const int u4_per_row = R >> 3;
    for (int idx = tid; idx < T_MAX * u4_per_row; idx += 128) {
        const int tk = idx / u4_per_row;
        const int ki = (idx % u4_per_row) * 8;
        __half2* dst = reinterpret_cast<__half2*>(&sh.k.m[tk][ki]);
        if (tk < T) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * R + ki));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            dst[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
            dst[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
            dst[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
            dst[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
        } else {
            const __half2 z2 = __float2half2_rn(0.0f);
            dst[0] = z2; dst[1] = z2; dst[2] = z2; dst[3] = z2;
        }
    }

    const int row_base = s * H + i_base + warp * 16;
    const int ld_r0 = lane >> 2;
    const int ld_r1 = ld_r0 + 8;
    const int ld_c  = (lane & 3) * 16;
    const __half2 bias = __float2half2_rn(-1152.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    if (R == 256) {
        int4 wr0[4], wr1[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = p * 64;
            wr0[p] = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * 256 + k0 + ld_c), l2_pol);
            wr1[p] = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * 256 + k0 + ld_c), l2_pol);
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = p * 64;
            *reinterpret_cast<int4*>(&sh.k.w[warp][ld_r0][ld_c]) = wr0[p];
            *reinterpret_cast<int4*>(&sh.k.w[warp][ld_r1][ld_c]) = wr1[p];
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const uint32_t a0 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[warp][g][ks + tl * 2]), bias);
                const uint32_t a1 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[warp][g + 8][ks + tl * 2]), bias);
                const uint32_t a2 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[warp][g][ks + 8 + tl * 2]), bias);
                const uint32_t a3 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[warp][g + 8][ks + 8 + tl * 2]), bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + tl * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + 8 + tl * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncwarp();
        }
    } else {
        __syncthreads();
        for (int k0 = 0; k0 < R; k0 += 64) {
            *reinterpret_cast<int4*>(&sh.k.w[warp][ld_r0][ld_c]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * R + k0 + ld_c), l2_pol);
            *reinterpret_cast<int4*>(&sh.k.w[warp][ld_r1][ld_c]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * R + k0 + ld_c), l2_pol);
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const uint32_t a0 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[warp][g][ks + tl * 2]), bias);
                const uint32_t a1 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[warp][g + 8][ks + tl * 2]), bias);
                const uint32_t a2 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[warp][g][ks + 8 + tl * 2]), bias);
                const uint32_t a3 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[warp][g + 8][ks + 8 + tl * 2]), bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + tl * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + 8 + tl * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncwarp();
        }
    }
    __syncthreads(); // Done reading sh.k; safe to reuse union as sh.y_loc!

    const int H4  = 4 * H;
    const int r0  = row_base + g;
    const int r1  = row_base + g + 8;
    const int ch0 = warp * 16 + g;
    const int ch1 = ch0 + 8;
    const float sc0 = __ldg(W_up_sc + r0);
    const float sc1 = __ldg(W_up_sc + r1);
    const float gm0 = __ldg(gamma + r0);
    const float gm1 = __ldg(gamma + r1);

    auto eval_e = [&](int tk, int row_ch, int ch_loc, float sc_w, float gm_w, float logit) -> float {
        if (tk >= T) return 0.0f;
        const size_t x_idx = static_cast<size_t>(tk) * H4 + row_ch;
        float xv = __bfloat162float(X[x_idx]);
        if constexpr (DO_WRITEBACK) {
            const float bv = __bfloat162float(__ldg(block_out + static_cast<size_t>(tk) * H + i_base + ch_loc));
            const __nv_bfloat16 nx = __float2bfloat16(fmaf(bv, sh_ws[tk], xv));
            X[x_idx] = nx;
            xv = __bfloat162float(nx);
        }
        return (xv * sh_ir[tk] * gm_w) / (1.0f + __expf(-(logit * sc_w)));
    };

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + tl * 2, tk1 = tk0 + 1;
        sh.y_loc[tk0][ch0] = eval_e(tk0, r0, ch0, sc0, gm0, d[nt_i][0]);
        sh.y_loc[tk1][ch0] = eval_e(tk1, r0, ch0, sc0, gm0, d[nt_i][1]);
        sh.y_loc[tk0][ch1] = eval_e(tk0, r1, ch1, sc1, gm1, d[nt_i][2]);
        sh.y_loc[tk1][ch1] = eval_e(tk1, r1, ch1, sc1, gm1, d[nt_i][3]);
    }
    __syncthreads();

    // Coalesced float4 write of this stream's [T, 64] partial into L2-hot y_part[bx, s, T, 64]
    const size_t s_stride = static_cast<size_t>(T) * 64ULL;
    float* my_part = y_part + (static_cast<size_t>(bx) * 4ULL + static_cast<size_t>(s)) * s_stride;
    const int total_f4 = T * 16;
    for (int idx = tid; idx < total_f4; idx += 128) {
        const int tk = idx >> 4;
        const int c  = (idx & 15) * 4;
        *reinterpret_cast<float4*>(my_part + static_cast<size_t>(tk) * 64 + c) =
            make_float4(sh.y_loc[tk][c], sh.y_loc[tk][c + 1], sh.y_loc[tk][c + 2], sh.y_loc[tk][c + 3]);
    }
    __syncthreads();
    __threadfence();

    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
        sh_is_last = (prev == 3u) ? 1 : 0;
        if (sh_is_last) sk_done[bx] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last-finisher CTA: deterministic s=0..3 reduction + BF16 Y_out + inline WHT-64 -> FP16 Y_rot!
    const float* bx_base = y_part + static_cast<size_t>(bx) * 4ULL * s_stride;
    const int c0 = lane * 2;
    auto load_stream2 = [&](int st_i, int tk) -> float2 {
        if (st_i == s) {
            return make_float2(sh.y_loc[tk][c0], sh.y_loc[tk][c0 + 1]);
        }
        float2 v;
        const void* ptr = bx_base + static_cast<size_t>(st_i) * s_stride + static_cast<size_t>(tk) * 64 + c0;
        asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(ptr));
        return v;
    };

    for (int tk = warp; tk < T; tk += 4) {
        const float2 v0 = load_stream2(0, tk);
        const float2 v1 = load_stream2(1, tk);
        const float2 v2 = load_stream2(2, tk);
        const float2 v3 = load_stream2(3, tk);
        const float a = (v0.x + v1.x + v2.x + v3.x) * 0.25f;
        const float b = (v0.y + v1.y + v2.y + v3.y) * 0.25f;
        const size_t yoff = static_cast<size_t>(tk) * H + i_base + c0;
        const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
        if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + yoff) = y2;
        if constexpr (EMIT_FP16_ROT) {
            if (Y_rot != nullptr) {
                float ra = a, rb = b;
                hc_dyn_wht64_warp(ra, rb, lane);
                *reinterpret_cast<__half2*>(Y_rot + yoff) = __floats2half2_rn(ra, rb);
            }
        }
        if constexpr (EMIT_MXF4_1T) {
            if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                const size_t gid = static_cast<size_t>(tk) * (H >> 4) + static_cast<size_t>(bx) * 4 + (lane >> 3);
                hc_dyn_emit_mxf4_g16_lane8(y2, lane & 7, gid, Y_mxf4_q4, Y_mxf4_s1);
            }
        }
    }
}

// Kernel S2B (128-CTA High-Occupancy path when !EMIT_FP16_ROT, e.g. NVFP4 Dense MXF4 or plain BF16!):
//   - `H / 16 = 128` CTAs x 128T (4 warps = 4 streams) -> 4x SM occupancy (128 / 170 SMs!)
//   - 16 channels = 1 EXACT MXF4 g16 block -> zero-overhead inline `EMIT_MXF4_1T` + in-place X writeback!
template <bool DO_WRITEBACK, bool EMIT_MXF4_1T, int T_MAX>
__global__ __launch_bounds__(128, 4)
void hc_dyn_fused_small_t_up_mix_wb_128cta_kernel(
    __nv_bfloat16*       __restrict__ X,          // [T, 4*H] BF16 (updated in-place if DO_WRITEBACK!)
    const __nv_bfloat16* __restrict__ block_out,  // [T, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,   // [T, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ inv_rms,    // [T, 4]   FP32
    const float*         __restrict__ gamma,      // [4*H]    FP32
    const __nv_bfloat16* __restrict__ M_down,     // [T, R]   BF16
    const int8_t*        __restrict__ W_up_q8,    // [4*H, R] INT8
    const float*         __restrict__ W_up_sc,    // [4*H]    FP32
    __nv_bfloat16*       __restrict__ Y_out,      // [T, H]   BF16
    uint32_t*            __restrict__ Y_mxf4_q4,  // [T, H/8] E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             __restrict__ Y_mxf4_s1,  // [T, H/16] UE4M3 (used if EMIT_MXF4_1T)
    int H, int R, int T
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES = T_MAX / 8;

    const int i_base = blockIdx.x * 16;
    if (i_base >= H) return;
    const int tid  = threadIdx.x; // 128 threads = 4 warps (warp s = stream 0..3)
    const int s    = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    union ShMem {
        struct {
            __half m[T_MAX][320]; // <= 20 KB (supports R <= 320)
            int8_t w[4][16][64];  //  4 KB -> 24 KB total SMEM!
        } k;
        float y[4][T_MAX][17];    // <= 8.7 KB (padded +1 -> zero bank conflicts!)
    };
    __shared__ alignas(16) ShMem sh;
    __shared__ float sh_ir[T_MAX][4];
    __shared__ float sh_ws[T_MAX][4];

    if (tid < T_MAX * 4) {
        const int tk = tid >> 2;
        const int st = tid & 3;
        sh_ir[tk][st] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + st) : 0.0f;
        if constexpr (DO_WRITEBACK) {
            sh_ws[tk][st] = (tk < T) ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st)))) : 0.0f;
        }
    }

    const int u4_per_row = R >> 3;
    for (int idx = tid; idx < T_MAX * u4_per_row; idx += 128) {
        const int tk = idx / u4_per_row;
        const int ki = (idx % u4_per_row) * 8;
        __half2* dst = reinterpret_cast<__half2*>(&sh.k.m[tk][ki]);
        if (tk < T) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * R + ki));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            dst[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
            dst[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
            dst[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
            dst[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
        } else {
            const __half2 z2 = __float2half2_rn(0.0f);
            dst[0] = z2; dst[1] = z2; dst[2] = z2; dst[3] = z2;
        }
    }

    const int row_base = s * H + i_base;
    const int ld_r0 = lane >> 2;
    const int ld_r1 = ld_r0 + 8;
    const int ld_c  = (lane & 3) * 16;
    const __half2 bias = __float2half2_rn(-1152.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float d[N_TILES][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    if (R == 256) {
        int4 wr0[4], wr1[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = p * 64;
            wr0[p] = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * 256 + k0 + ld_c), l2_pol);
            wr1[p] = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * 256 + k0 + ld_c), l2_pol);
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = p * 64;
            *reinterpret_cast<int4*>(&sh.k.w[s][ld_r0][ld_c]) = wr0[p];
            *reinterpret_cast<int4*>(&sh.k.w[s][ld_r1][ld_c]) = wr1[p];
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const uint32_t a0 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g][ks + tl * 2]), bias);
                const uint32_t a1 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g + 8][ks + tl * 2]), bias);
                const uint32_t a2 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g][ks + 8 + tl * 2]), bias);
                const uint32_t a3 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g + 8][ks + 8 + tl * 2]), bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + tl * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + 8 + tl * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncwarp();
        }
    } else {
        __syncthreads();
        for (int k0 = 0; k0 < R; k0 += 64) {
            *reinterpret_cast<int4*>(&sh.k.w[s][ld_r0][ld_c]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * R + k0 + ld_c), l2_pol);
            *reinterpret_cast<int4*>(&sh.k.w[s][ld_r1][ld_c]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * R + k0 + ld_c), l2_pol);
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const uint32_t a0 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g][ks + tl * 2]), bias);
                const uint32_t a1 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g + 8][ks + tl * 2]), bias);
                const uint32_t a2 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g][ks + 8 + tl * 2]), bias);
                const uint32_t a3 = hc_dyn_unpack_i8x2_to_fp16x2_u32(*reinterpret_cast<const uint16_t*>(&sh.k.w[s][g + 8][ks + 8 + tl * 2]), bias);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + tl * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + 8 + tl * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();

    const int H4 = 4 * H;
    const int r0 = row_base + g, r1 = row_base + g + 8;
    const float sc0 = __ldg(W_up_sc + r0), sc1 = __ldg(W_up_sc + r1);
    const float gm0 = __ldg(gamma + r0),   gm1 = __ldg(gamma + r1);

    auto eval_e = [&](int tk, int row_ch, int ch_loc, float sc_w, float gm_w, float logit) -> float {
        if (tk >= T) return 0.0f;
        const size_t x_idx = static_cast<size_t>(tk) * H4 + row_ch;
        float xv = __bfloat162float(X[x_idx]);
        if constexpr (DO_WRITEBACK) {
            const float bv = __bfloat162float(__ldg(block_out + static_cast<size_t>(tk) * H + i_base + ch_loc));
            const __nv_bfloat16 nx = __float2bfloat16(fmaf(bv, sh_ws[tk][s], xv));
            X[x_idx] = nx;
            xv = __bfloat162float(nx);
        }
        return (xv * sh_ir[tk][s] * gm_w) / (1.0f + __expf(-(logit * sc_w)));
    };

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + tl * 2, tk1 = tk0 + 1;
        sh.y[s][tk0][g]     = eval_e(tk0, r0, g,     sc0, gm0, d[nt_i][0]);
        sh.y[s][tk1][g]     = eval_e(tk1, r0, g,     sc0, gm0, d[nt_i][1]);
        sh.y[s][tk0][g + 8] = eval_e(tk0, r1, g + 8, sc1, gm1, d[nt_i][2]);
        sh.y[s][tk1][g + 8] = eval_e(tk1, r1, g + 8, sc1, gm1, d[nt_i][3]);
    }
    __syncthreads();

    // 128 threads = 16 groups of 8 threads (each group owns 1 token x 16 channels = 1 exact MXF4 g16 block!)
    const int grp8  = tid >> 3; // 0..15
    const int lane8 = tid & 7;  // 0..7 -> c0 = lane8 * 2
    const int c0    = lane8 * 2;
    #pragma unroll
    for (int p = 0; p < (T_MAX + 15) / 16; ++p) {
        const int tk = p * 16 + grp8;
        if (tk < T) {
            const float a = (sh.y[0][tk][c0]     + sh.y[1][tk][c0]     + sh.y[2][tk][c0]     + sh.y[3][tk][c0])     * 0.25f;
            const float b = (sh.y[0][tk][c0 + 1] + sh.y[1][tk][c0 + 1] + sh.y[2][tk][c0 + 1] + sh.y[3][tk][c0 + 1]) * 0.25f;
            const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
            if (Y_out != nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<size_t>(tk) * H + i_base + c0) = y2;
            }
            if constexpr (EMIT_MXF4_1T) {
                if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                    const size_t gid = static_cast<size_t>(tk) * (H >> 4) + static_cast<size_t>(blockIdx.x);
                    hc_dyn_emit_mxf4_g16_lane8(y2, lane8, gid, Y_mxf4_q4, Y_mxf4_s1);
                }
            }
        }
    }
}

// Wave D2b: Zero-SMEM, Zero-Barrier, 1-Warp-per-CTA L2-Hot WHT-64 BF16 -> FP16 kernel!
//   - Grid: `dim3(H >> 6, T)` = `32 * T` CTAs (`256` CTAs at `T = 8`, `H = 2048` -> saturates all 170 SMs!)
//   - Block: `32` threads (1 warp = 32 lanes x 2 elements = 64 elements = 1 exact WHT-64 block!)
//   - Stage 0 in-register `(a+b, a-b)`, Stages 1..5 pure `__shfl_xor_sync`, `* 0.125f` scale.
//   - Bit-exact (0 ULP) with `h64_rotate_to_fp16_kernel` / `hc_dyn_wht64_warp`, 0 B SMEM, 0 B spills!
__global__ __launch_bounds__(32, 16)
void hc_l2hot_wht64_bf16_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ Y_in,   // [T, H] BF16 (L2-hot!)
    __half*              __restrict__ Y_rot,  // [T, H] FP16
    int H
) {
    const int kb   = blockIdx.x;  // 0 .. (H/64 - 1)
    const int t    = blockIdx.y;  // 0 .. (T - 1)
    const int lane = threadIdx.x; // 0..31
    const size_t off = static_cast<size_t>(t) * static_cast<size_t>(H)
                     + static_cast<size_t>(kb) * 64ULL
                     + static_cast<size_t>(lane) * 2ULL;
    const __nv_bfloat162 y2 = *reinterpret_cast<const __nv_bfloat162*>(Y_in + off);
    const float2 yf = __bfloat1622float2(y2);
    float a = yf.x;
    float b = yf.y;
    hc_dyn_wht64_warp(a, b, lane);
    *reinterpret_cast<__half2*>(Y_rot + off) = __floats2half2_rn(a, b);
}

// ============================================================================
// REGIME 1: Prefill / Large-T (`T > 64`, tuned for `T = 512..4096`, `R == 256`)
//   L2-Pinned Chunked 2-Launch 2-Stage `cp.async` INT8 IMMA `m16n8k32`:
//     Kernel P1 (`hc_dyn_fused_wb_rms_down_inj_prefill_kernel`):
//       - Fuses Writeback + Per-Stream RMSNorm + W_inj + W_down + Turnstile + SiLU + M_q8/M_sc!
//       - Eliminates `hc_wb_invrms_inj_prefill_kernel` completely (1.00x X read!)
//       - Supports SK in {4, 8, 16} (m = SK/4 splits per stream) with 43.8 KB SMEM (2 CTAs/SM, 0 spills!)
//     Kernel P2 (`hc_dyn_fused_up_mix_prefill_kernel`):
//       - Reads L2-hot X_chunk (<= 33.5 MB << 96 MB RTX 5090 L2!) -> 1.00x DRAM read of X!
//       - Bank-conflict-free `g_h[4][64][66]`, L2 cache-wave swizzle (`kGroupT=4`),
//         inline WHT-64 (`EMIT_FP16_ROT`) + inline MXF4 (`EMIT_MXF4_1T`), 2 CTAs/SM, 0 spills!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_INJ, int SK>
__global__ __launch_bounds__(512, 1)
void hc_dyn_fused_wb_rms_down_inj_prefill_kernel(
    __nv_bfloat16*       __restrict__ X,              // [T_cur, 4*H] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out,      // [T_cur, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,       // [T_cur, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,          // [4*H]        FP32
    const int8_t*        __restrict__ W_down_q8,      // [256, 4*H]   INT8
    const float*         __restrict__ W_down_sc,      // [256]        FP32
    const __nv_bfloat16* __restrict__ W_inj,          // [4, 4*H]     BF16 (unused if !HAS_INJ)
    __nv_bfloat16*       __restrict__ partial_bf16,   // [SK, T_cur, 256] BF16 (L2-pinned)
    float*               __restrict__ ss_part,        // [SK, T_cur]  FP32 (used when SK > 4)
    float*               __restrict__ inj_part,       // [SK, T_cur, 4] FP32 (used when HAS_INJ)
    float*               __restrict__ inv_rms_out,    // [T_cur, 4]   FP32
    int8_t*              __restrict__ M_q8,           // [T_cur, 256] INT8
    float*               __restrict__ M_sc,           // [T_cur]      FP32
    float*               __restrict__ Inj_out,        // [T_cur, 4]   FP32 (unused if !HAS_INJ)
    uint32_t*            __restrict__ sk_done,        // [(T_cur+63)/64] self-resetting turnstile
    int T_cur, int H, float eps = 1e-6f
) {
    static_assert(SK == 4 || SK == 8 || SK == 16, "SK must be 4, 8, or 16");
    constexpr int R        = 256;
    constexpr int M_SHIFT  = (SK == 4) ? 0 : ((SK == 8) ? 1 : 2);
    constexpr int M_SPLITS = 1 << M_SHIFT;

    const int tok_base0 = blockIdx.x * 64;
    if (tok_base0 >= T_cur || blockIdx.y >= SK) return;

    // 43.8 KB static SMEM, 512 threads (16 warps/SM = 4 R-warps x 4 T-warps), 32 accum regs -> 0 spills!
    __shared__ alignas(16) int8_t sh_w[2][256][64];  // 32,768 B (reused as sh_out[64][256] BF16!)
    __shared__ alignas(16) int8_t sh_xq[2][64][64];  //  8,192 B
    __shared__ alignas(16) float  sh_xsc[2][64];     //    512 B
    __shared__ alignas(16) float  sh_ir_all[64][4];  //  1,024 B (also holds sh_ws during k0 loop!)
    __shared__ alignas(16) float  sh_inj[64][4];     //  1,024 B
    __shared__ alignas(16) float  sh_ss[64];         //    256 B
    __shared__ int sh_is_last;

    if (threadIdx.x < 64) {
        sh_ss[threadIdx.x] = 0.0f;
        if constexpr (HAS_INJ) {
            sh_inj[threadIdx.x][0] = sh_inj[threadIdx.x][1] = sh_inj[threadIdx.x][2] = sh_inj[threadIdx.x][3] = 0.0f;
        }
        if constexpr (DO_WRITEBACK) {
            const int tg = tok_base0 + threadIdx.x;
            sh_ir_all[threadIdx.x][0] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tg) * 4 + (blockIdx.y >> M_SHIFT)))))
                : 0.0f;
        }
    }

    // 4 R-tiles x 2 T-tiles x 4 = ONLY 32 live float accumulator regs/thread!
    float tot[4][2][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    auto issue_w = [&](int stage, int k0) {
        const int w_r0  = threadIdx.x >> 2; // 0..127 (2 passes -> 256 rows!)
        const int w_c16 = threadIdx.x & 3;
        const int h4    = H << 2;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wr = w_r0 + p * 128;
            const int sc16 = w_c16 ^ (wr & 3);
            const uint32_t sw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[stage][wr][sc16 << 4]));
            const void* gw = W_down_q8 + static_cast<size_t>(wr) * h4 + k0 + (w_c16 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw), "l"(gw));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Single-pass 512-thread X load + optional writeback + RMSNorm ss + W_inj + INT8 quant!
    auto load_quant_x = [&](int stage, int k0) {
        const int xr    = threadIdx.x >> 3;        // 0..63 (1-to-1 with 64 tokens!)
        const int x_c   = (threadIdx.x & 7) * 8;   // 0, 8, ..., 56
        const int x_c16 = (threadIdx.x & 7) >> 1;  // 0..3
        const int x_h8  = (threadIdx.x & 1) << 3;  // 0 or 8
        const int h4    = H << 2;
        const int tg    = blockIdx.x * 64 + xr;

        uint4 raw = (tg < T_cur)
            ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg) * h4 + k0 + x_c)
            : make_uint4(0, 0, 0, 0);
        auto* bv = reinterpret_cast<__nv_bfloat162*>(&raw);

        if constexpr (DO_WRITEBACK) {
            if (tg < T_cur) {
                const int bo_c = (k0 - (blockIdx.y >> M_SHIFT) * H) + x_c;
                const uint64_t l2_pol = optc_l2_evict_first_policy();
                const uint4 braw = ldg_stream_u4(
                    reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(tg) * H + bo_c), l2_pol);
                const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
                const float ws = sh_ir_all[xr][0];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 xf = __bfloat1622float2(bv[q]);
                    const float2 bf = __bfloat1622float2(bb[q]);
                    bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
                }
                *reinterpret_cast<uint4*>(X + static_cast<size_t>(tg) * h4 + k0 + x_c) = raw;
            }
        }

        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
        float2 v0 = __bfloat1622float2(bv[0]);
        float2 v1 = __bfloat1622float2(bv[1]);
        float2 v2 = __bfloat1622float2(bv[2]);
        float2 v3 = __bfloat1622float2(bv[3]);
        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y,
                   fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, v3.y * v3.y)))))));
        ss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);
        if ((threadIdx.x & 7) == 0) sh_ss[xr] += ss;

        v0.x *= g0.x; v0.y *= g0.y; v1.x *= g0.z; v1.y *= g0.w;
        v2.x *= g1.x; v2.y *= g1.y; v3.x *= g1.z; v3.y *= g1.w;

        if constexpr (HAS_INJ) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 wir = __ldg(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(r) * h4 + k0 + x_c));
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                const float2 w0 = __bfloat1622float2(wv[0]);
                const float2 w1 = __bfloat1622float2(wv[1]);
                const float2 w2 = __bfloat1622float2(wv[2]);
                const float2 w3 = __bfloat1622float2(wv[3]);
                float d_inj = fmaf(v0.x, w0.x, fmaf(v0.y, w0.y, fmaf(v1.x, w1.x, fmaf(v1.y, w1.y,
                              fmaf(v2.x, w2.x, fmaf(v2.y, w2.y, fmaf(v3.x, w3.x, v3.y * w3.y)))))));
                d_inj += __shfl_xor_sync(0xffffffffu, d_inj, 1, 8);
                d_inj += __shfl_xor_sync(0xffffffffu, d_inj, 2, 8);
                d_inj += __shfl_xor_sync(0xffffffffu, d_inj, 4, 8);
                if ((threadIdx.x & 7) == 0) sh_inj[xr][r] += d_inj;
            }
        }

        float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                           fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
        const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        if ((threadIdx.x & 7) == 0) sh_xsc[stage][xr] = sc;
        auto pack4 = [&](float a0, float a1, float a2, float a3) -> uint32_t {
            const int q0 = max(-127, min(127, __float2int_rn(a0 * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(a1 * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(a2 * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(a3 * inv)));
            return static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                 | (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        };
        uint2 p2;
        p2.x = pack4(v0.x, v0.y, v1.x, v1.y);
        p2.y = pack4(v2.x, v2.y, v3.x, v3.y);
        const int sc16 = x_c16 ^ (xr & 3);
        *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = p2;
    };

    const int k_beg0 = (blockIdx.y >> M_SHIFT) * H + (blockIdx.y & (M_SPLITS - 1)) * (H >> M_SHIFT);
    const int k_end0 = k_beg0 + (H >> M_SHIFT);
    __syncthreads();
    issue_w(0, k_beg0);
    load_quant_x(0, k_beg0);

    int cur = 0;
    #pragma unroll 1
    for (int k0 = k_beg0; k0 < k_end0; k0 += 64) {
        const int nxt = cur ^ 1;
        if (k0 + 64 < k_end0) {
            issue_w(nxt, k0 + 64);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int wn   = warp >> 2; // 0..3 -> 64 R-rows
        const int wt   = warp & 3;  // 0..3 -> 16 tokens
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                const int xr = wt * 16 + tm * 8 + (lane & 7);
                #pragma unroll
                for (int k32 = 0; k32 < 2; ++k32) {
                    const int c16_a = (k32 << 1) + (lane >> 4);
                    const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
                    uint32_t a0, a1, a2, a3, b0, b1;
                    const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[cur][wr][(c16_a ^ (wr & 3)) << 4]));
                    const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_xq[cur][xr][(c16_b ^ (xr & 3)) << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(ax));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                const int lt = wt * 16 + tm * 8 + (lane & 3) * 2;
                const float xsc0 = sh_xsc[cur][lt + 0];
                const float xsc1 = sh_xsc[cur][lt + 1];
                tot[rn][tm][0] = fmaf(static_cast<float>(d0), xsc0, tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(d1), xsc1, tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(d2), xsc0, tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(d3), xsc1, tot[rn][tm][3]);
            }
        }
        if (k0 + 64 < k_end0) {
            load_quant_x(nxt, k0 + 64);
            __syncthreads();
        }
        cur = nxt;
    }

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int wn       = warp >> 2;
    const int wt       = warp & 3;
    const int lane     = tid & 31;
    const int tok_base = blockIdx.x * 64;
    const int sk       = blockIdx.y;
    const int st_s     = sk >> M_SHIFT;

    // Finalize ss / inv_rms & flush inj_part!
    __syncthreads();
    if (tid < 64) {
        const int tg = tok_base + tid;
        if (tg < T_cur) {
            if constexpr (M_SPLITS == 1) {
                const float ir = rsqrtf(sh_ss[tid] / static_cast<float>(H) + eps);
                sh_ir_all[tid][st_s] = ir;
                inv_rms_out[static_cast<size_t>(tg) * 4 + st_s] = ir;
                if constexpr (HAS_INJ) {
                    const float sc = ir * 0.25f;
                    *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg) * 4) =
                        make_float4(sh_inj[tid][0] * sc, sh_inj[tid][1] * sc, sh_inj[tid][2] * sc, sh_inj[tid][3] * sc);
                }
            } else {
                ss_part[static_cast<size_t>(sk) * T_cur + tg] = sh_ss[tid];
                if constexpr (HAS_INJ) {
                    *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg) * 4) =
                        make_float4(sh_inj[tid][0] * 0.25f, sh_inj[tid][1] * 0.25f, sh_inj[tid][2] * 0.25f, sh_inj[tid][3] * 0.25f);
                }
            }
        }
    }
    __syncthreads();

    // Stage BF16 partials into dead sh_w (32 KB = 64 x 256 BF16 exact!) -> 100% coalesced uint4 flush!
    auto* sh_out = reinterpret_cast<__nv_bfloat16(*)[256]>(sh_w);
    const int g = lane >> 2;
    const int tl = lane & 3;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt0 = wt * 16 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = (M_SPLITS == 1) ? sh_ir_all[lt0][st_s] : 1.0f;
            const float ir1 = (M_SPLITS == 1) ? sh_ir_all[lt1][st_s] : 1.0f;
            sh_out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh_out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh_out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh_out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    // 64 * 256 BF16 = 2048 uint4 / 512 threads = 4 coalesced uint4 stores/thread!
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 512;
        const int lt  = idx >> 5;       // 0..63
        const int c   = (idx & 31) * 8; // 0..248
        const int tg  = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + c) =
                *reinterpret_cast<const uint4*>(&sh_out[lt][c]);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[blockIdx.x], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[blockIdx.x] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA: if M_SPLITS > 1, reduce ss_part -> inv_rms_out[tg, 0..3] + sh_ir_all[lt][0..3]!
    if constexpr (M_SPLITS > 1) {
        if (tid < 256) {
            const int lt = tid >> 2; // 0..63
            const int s  = tid & 3;  // 0..3
            const int tg = tok_base + lt;
            if (tg < T_cur) {
                float ss_tot = 0.0f;
                #pragma unroll
                for (int sb = 0; sb < M_SPLITS; ++sb) {
                    ss_tot += __ldcg(&ss_part[static_cast<size_t>(s * M_SPLITS + sb) * T_cur + tg]);
                }
                const float ir = rsqrtf(ss_tot / static_cast<float>(H) + eps);
                sh_ir_all[lt][s] = ir;
                inv_rms_out[static_cast<size_t>(tg) * 4 + s] = ir;
            } else {
                sh_ir_all[lt][s] = 0.0f;
            }
        }
        __syncthreads();
    }

    // Last CTA: reduce inj_part -> Inj_out[tg, 0..3] (first 256 threads = 64 tokens x 4 inj!)
    if constexpr (HAS_INJ) {
        if (tid < 256) {
            const int lt = tid >> 2;
            const int r  = tid & 3;
            const int tg = tok_base + lt;
            if (tg < T_cur && Inj_out != nullptr) {
                float iv = 0.0f;
                if constexpr (M_SPLITS == 1) {
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
                    }
                } else {
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        float s_sum = 0.0f;
                        #pragma unroll
                        for (int sb = 0; sb < M_SPLITS; ++sb) {
                            s_sum += __ldcg(&inj_part[(static_cast<size_t>(s * M_SPLITS + sb) * T_cur + tg) * 4 + r]);
                        }
                        iv = fmaf(s_sum, sh_ir_all[lt][s], iv);
                    }
                }
                Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
            }
        }
    }

    // Last CTA: 16 warps x 4 tokens/warp = 64 tokens -> SiLU -> (M_q8, M_sc)
    const int c0 = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int lt  = warp * 4 + j;
        const int tok = tok_base + lt;
        if (tok >= T_cur) break;

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const size_t base_off = static_cast<size_t>(tok) * R + c0;
        #pragma unroll 1
        for (int s = 0; s < SK; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh_out[lt][c0]);
            } else {
                const void* ptr = partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off;
                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                             : "l"(ptr));
            }
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
            const float ir_s = (M_SPLITS == 1) ? 1.0f : sh_ir_all[lt][s >> M_SHIFT];
            acc[0] = fmaf(f0.x, ir_s, acc[0]); acc[1] = fmaf(f0.y, ir_s, acc[1]);
            acc[2] = fmaf(f1.x, ir_s, acc[2]); acc[3] = fmaf(f1.y, ir_s, acc[3]);
            acc[4] = fmaf(f2.x, ir_s, acc[4]); acc[5] = fmaf(f2.y, ir_s, acc[5]);
            acc[6] = fmaf(f3.x, ir_s, acc[6]); acc[7] = fmaf(f3.y, ir_s, acc[7]);
        }
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc[k] = acc[k] / (1.0f + __expf(-acc[k]));
            amax = fmaxf(amax, fabsf(acc[k]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (lane == 0) M_sc[tok] = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        auto pack4 = [&](float x0, float x1, float x2, float x3) -> uint32_t {
            const int q0 = max(-127, min(127, __float2int_rn(x0 * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(x1 * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(x2 * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(x3 * inv)));
            return static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                 | (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        };
        uint2 p2;
        p2.x = pack4(acc[0], acc[1], acc[2], acc[3]);
        p2.y = pack4(acc[4], acc[5], acc[6], acc[7]);
        *reinterpret_cast<uint2*>(M_q8 + base_off) = p2;
    }
}

// ============================================================================
// Regime 1A: 2-CTA/SM 256T Prefill Stage 1 (`BM=32, BN=256, SK=4`, 32 accum regs -> 0 spills!)
//   - Grid: `dim3((T_cur + 31) / 32, 4)` = 512 CTAs @ T=4096 (1.5 waves on 170 SMs @ 2 CTAs/SM!)
//   - Block: 256 threads (8 warps = 4 R-warps x 2 T-warps), 37.2 KB SMEM, ~104 regs -> 2 CTAs/SM, 0 spills!
//   - Single-pass `load_quant_x` (256T = 32 tokens x 8 threads/token), 1-barrier 2-stage cp.async,
//     register-accumulated `ss` & `W_inj` (0 inner-loop shuffles or SMEM RMWs!),
//     hoisted `ldmatrix.x4` (2x fewer W_down SMEM loads!), L2-shared `__ldg` on `block_out`, 0 `ss_part`!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_INJ>
__global__ __launch_bounds__(256, 2)
void hc_dyn_fused_wb_rms_down_inj_prefill_bm32_sk4_kernel(
    __nv_bfloat16*       __restrict__ X,              // [T_cur, 4*H] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out,      // [T_cur, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,       // [T_cur, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,          // [4*H]        FP32
    const int8_t*        __restrict__ W_down_q8,      // [256, 4*H]   INT8
    const float*         __restrict__ W_down_sc,      // [256]        FP32
    const __nv_bfloat16* __restrict__ W_inj,          // [4, 4*H]     BF16 (unused if !HAS_INJ)
    __nv_bfloat16*       __restrict__ partial_bf16,   // [4, T_cur, 256] BF16 (L2-pinned)
    float*               __restrict__ inj_part,       // [4, T_cur, 4] FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out,    // [T_cur, 4]   FP32
    int8_t*              __restrict__ M_q8,           // [T_cur, 256] INT8
    float*               __restrict__ M_sc,           // [T_cur]      FP32
    float*               __restrict__ Inj_out,        // [T_cur, 4]   FP32 (unused if !HAS_INJ)
    uint32_t*            __restrict__ sk_done,        // [(T_cur+31)/32] self-resetting turnstile
    int T_cur, int H, float eps = 1e-6f
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int tok_base = static_cast<int>(blockIdx.x) * 32;
    const int sk       = static_cast<int>(blockIdx.y); // 0..3 == stream index!
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps = 4 R-warps x 2 T-warps
    const int warp = tid >> 5;
    const int wn   = warp >> 1;   // 0..3 -> 64 R-rows
    const int wt   = warp & 1;    // 0..1 -> 16 tokens
    const int lane = tid & 31;
    const int H4   = H << 2;
    const int k_beg = sk * H;

    // 37.2 KB static SMEM -> GUARANTEED 2 CTAs/SM on sm_120a!
    __shared__ alignas(16) int8_t sh_w[2][256][64]; // 32,768 B (reused as sh_out[32][256] BF16!)
    __shared__ alignas(16) int8_t sh_xq[2][32][64]; //  4,096 B
    __shared__ alignas(16) float  sh_xsc[2][32];    //    256 B
    __shared__ alignas(16) float  sh_tok_s[32];     //    128 B (ws during k0 loop, inv_rms in epilogue!)
    __shared__ int sh_is_last;

    if constexpr (DO_WRITEBACK) {
        if (tid < 32) {
            const int tg = tok_base + tid;
            sh_tok_s[tid] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        __syncthreads();
    }

    // ONLY 32 float accumulator regs/thread -> 0 spills + register-resident ss & W_inj + hoisted ldmatrix.x4!
    float tot[4][2][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    float ss_acc = 0.0f;
    float i0 = 0.0f, i1 = 0.0f, i2 = 0.0f, i3 = 0.0f;

    auto issue_w = [&](int stage, int k_loc) {
        const int w_r0  = tid >> 2; // 0..63 (4 passes -> 256 rows)
        const int w_c16 = tid & 3;
        const int k0    = k_beg + k_loc;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ (wr & 3);
            const uint32_t sw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[stage][wr][sc16 << 4]));
            const void* gw = W_down_q8 + static_cast<size_t>(wr) * H4 + k0 + (w_c16 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw), "l"(gw));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int xr    = tid >> 3;        // 0..31 (1-to-1 with 32 tokens — SINGLE PASS!)
    const int x_c   = (tid & 7) * 8;   // 0, 8, ..., 56
    const int x_c16 = (tid & 7) >> 1;  // 0..3
    const int x_h8  = (tid & 1) << 3;  // 0 or 8
    const int tg_x  = tok_base + xr;
    const float ws_x = DO_WRITEBACK ? sh_tok_s[xr] : 0.0f;

    auto load_quant_x = [&](int stage, int k_loc) {
        const int k0 = k_beg + k_loc;
        uint4 raw = (tg_x < T_cur)
            ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg_x) * H4 + k0 + x_c)
            : make_uint4(0, 0, 0, 0);
        auto* bv = reinterpret_cast<__nv_bfloat162*>(&raw);

        if constexpr (DO_WRITEBACK) {
            if (tg_x < T_cur) {
                const uint4 braw = __ldg(reinterpret_cast<const uint4*>(
                    block_out + static_cast<size_t>(tg_x) * H + k_loc + x_c));
                const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 xf = __bfloat1622float2(bv[q]);
                    const float2 bf = __bfloat1622float2(bb[q]);
                    bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_x, xf.x), fmaf(bf.y, ws_x, xf.y));
                }
                *reinterpret_cast<uint4*>(X + static_cast<size_t>(tg_x) * H4 + k0 + x_c) = raw;
            }
        }

        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
        float2 v0 = __bfloat1622float2(bv[0]);
        float2 v1 = __bfloat1622float2(bv[1]);
        float2 v2 = __bfloat1622float2(bv[2]);
        float2 v3 = __bfloat1622float2(bv[3]);
        ss_acc = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y,
                 fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, ss_acc))))))));

        v0.x *= g0.x; v0.y *= g0.y; v1.x *= g0.z; v1.y *= g0.w;
        v2.x *= g1.x; v2.y *= g1.y; v3.x *= g1.z; v3.y *= g1.w;

        if constexpr (HAS_INJ) {
            auto acc_inj = [&](int r, float& acc) {
                const uint4 wir = __ldg(reinterpret_cast<const uint4*>(
                    W_inj + static_cast<size_t>(r) * H4 + k0 + x_c));
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                const float2 w0 = __bfloat1622float2(wv[0]);
                const float2 w1 = __bfloat1622float2(wv[1]);
                const float2 w2 = __bfloat1622float2(wv[2]);
                const float2 w3 = __bfloat1622float2(wv[3]);
                acc = fmaf(v0.x, w0.x, fmaf(v0.y, w0.y, fmaf(v1.x, w1.x, fmaf(v1.y, w1.y,
                      fmaf(v2.x, w2.x, fmaf(v2.y, w2.y, fmaf(v3.x, w3.x, fmaf(v3.y, w3.y, acc))))))));
            };
            acc_inj(0, i0);
            acc_inj(1, i1);
            acc_inj(2, i2);
            acc_inj(3, i3);
        }

        float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                           fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
        const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        if ((tid & 7) == 0) sh_xsc[stage][xr] = sc;
        auto pack4 = [&](float a0, float a1, float a2, float a3) -> uint32_t {
            const int q0 = max(-127, min(127, __float2int_rn(a0 * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(a1 * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(a2 * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(a3 * inv)));
            return static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                 | (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        };
        uint2 p2;
        p2.x = pack4(v0.x, v0.y, v1.x, v1.y);
        p2.y = pack4(v2.x, v2.y, v3.x, v3.y);
        const int sc16 = x_c16 ^ (xr & 3);
        *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = p2;
    };

    issue_w(0, 0);
    load_quant_x(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    const int tl = lane & 3;

    // 1-Barrier 2-Stage Pipeline: issue_w(nxt) overlaps BOTH MMA(cur) AND load_quant_x(nxt)!
    #pragma unroll 1
    for (int k_loc = 0; k_loc < H; k_loc += 64) {
        const int cur = (k_loc >> 6) & 1;
        const int nxt = cur ^ 1;
        if (k_loc + 64 < H) {
            issue_w(nxt, k_loc + 64);
        }

        const int lt0_m = wt * 16 + tl * 2;
        const float xsc00 = sh_xsc[cur][lt0_m + 0], xsc01 = sh_xsc[cur][lt0_m + 1];
        const float xsc10 = sh_xsc[cur][lt0_m + 8], xsc11 = sh_xsc[cur][lt0_m + 9];

        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            int32_t dg00 = 0, dg01 = 0, dg02 = 0, dg03 = 0;
            int32_t dg10 = 0, dg11 = 0, dg12 = 0, dg13 = 0;
            const int wr = wn * 64 + rn * 16 + (lane & 15);
            #pragma unroll
            for (int k32 = 0; k32 < 2; ++k32) {
                const int c16_a = (k32 << 1) + (lane >> 4);
                const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[cur][wr][(c16_a ^ (wr & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                {
                    const int xr0 = wt * 16 + (lane & 7);
                    uint32_t b0, b1;
                    const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_xq[cur][xr0][(c16_b ^ (xr0 & 3)) << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ax));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+r"(dg00), "+r"(dg01), "+r"(dg02), "+r"(dg03)
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                {
                    const int xr1 = wt * 16 + 8 + (lane & 7);
                    uint32_t b0, b1;
                    const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_xq[cur][xr1][(c16_b ^ (xr1 & 3)) << 4]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ax));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+r"(dg10), "+r"(dg11), "+r"(dg12), "+r"(dg13)
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            tot[rn][0][0] = fmaf(static_cast<float>(dg00), xsc00, tot[rn][0][0]);
            tot[rn][0][1] = fmaf(static_cast<float>(dg01), xsc01, tot[rn][0][1]);
            tot[rn][0][2] = fmaf(static_cast<float>(dg02), xsc00, tot[rn][0][2]);
            tot[rn][0][3] = fmaf(static_cast<float>(dg03), xsc01, tot[rn][0][3]);
            tot[rn][1][0] = fmaf(static_cast<float>(dg10), xsc10, tot[rn][1][0]);
            tot[rn][1][1] = fmaf(static_cast<float>(dg11), xsc11, tot[rn][1][1]);
            tot[rn][1][2] = fmaf(static_cast<float>(dg12), xsc10, tot[rn][1][2]);
            tot[rn][1][3] = fmaf(static_cast<float>(dg13), xsc11, tot[rn][1][3]);
        }

        if (k_loc + 64 < H) {
            load_quant_x(nxt, k_loc + 64);
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    // Reduce ss_acc & W_inj ONCE across 8-lane groups (ZERO inner-loop reductions!)
    __syncthreads();
    auto red8 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
        return v;
    };
    const float ss_tot = red8(ss_acc);
    float ir_v = 0.0f;
    if ((tid & 7) == 0) {
        if (tg_x < T_cur) {
            ir_v = rsqrtf(ss_tot / static_cast<float>(H) + eps);
            inv_rms_out[static_cast<size_t>(tg_x) * 4 + sk] = ir_v;
        }
        sh_tok_s[xr] = ir_v;
    }
    if constexpr (HAS_INJ) {
        const float r0 = red8(i0), r1 = red8(i1), r2 = red8(i2), r3 = red8(i3);
        if ((tid & 7) == 0 && tg_x < T_cur) {
            const float sc = ir_v * 0.25f;
            *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg_x) * 4) =
                make_float4(r0 * sc, r1 * sc, r2 * sc, r3 * sc);
        }
    }
    __syncthreads();

    // Stage BF16 partials into dead sh_w (16 KB = 32 x 256 BF16!) -> 100% coalesced uint4 flush!
    auto* sh_out = reinterpret_cast<__nv_bfloat16(*)[256]>(sh_w);
    const int g = lane >> 2;
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
        const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
        const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt0 = wt * 16 + tm * 8 + tl * 2, lt1 = lt0 + 1;
            const float ir0 = sh_tok_s[lt0];
            const float ir1 = sh_tok_s[lt1];
            sh_out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * ir0 * wsc0);
            sh_out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * ir0 * wsc1);
            sh_out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * ir1 * wsc0);
            sh_out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * ir1 * wsc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int lt  = idx >> 5;
        const int c   = (idx & 31) * 8;
        const int tg  = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + c) =
                *reinterpret_cast<const uint4*>(&sh_out[lt][c]);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[blockIdx.x], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[blockIdx.x] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        if (tid < 128) {
            const int lt = tid >> 2;
            const int r  = tid & 3;
            const int tg = tok_base + lt;
            if (tg < T_cur && Inj_out != nullptr) {
                float iv = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
                }
                Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
            }
        }
    }

    // Last CTA: 8 warps x 4 tokens/warp = 32 tokens -> SiLU -> (M_q8, M_sc)
    const int c0 = lane * 8;
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int lt  = warp * 4 + j;
        const int tok = tok_base + lt;
        if (tok >= T_cur) break;

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const size_t base_off = static_cast<size_t>(tok) * R + c0;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh_out[lt][c0]);
            } else {
                const void* ptr = partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off;
                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                             : "l"(ptr));
            }
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
            acc[0] += f0.x; acc[1] += f0.y; acc[2] += f1.x; acc[3] += f1.y;
            acc[4] += f2.x; acc[5] += f2.y; acc[6] += f3.x; acc[7] += f3.y;
        }
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc[k] = acc[k] / (1.0f + __expf(-acc[k]));
            amax = fmaxf(amax, fabsf(acc[k]));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (lane == 0) M_sc[tok] = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        auto pack4 = [&](float x0, float x1, float x2, float x3) -> uint32_t {
            const int q0 = max(-127, min(127, __float2int_rn(x0 * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(x1 * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(x2 * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(x3 * inv)));
            return static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                 | (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        };
        uint2 p2;
        p2.x = pack4(acc[0], acc[1], acc[2], acc[3]);
        p2.y = pack4(acc[4], acc[5], acc[6], acc[7]);
        *reinterpret_cast<uint2*>(M_q8 + base_off) = p2;
    }
}

// ============================================================================
// Regime 1B: 2-CTA/SM 256T Prefill Stage 1 (`BM=32, BN=256, SK in {1, 2}`)
//   - SK == 1: 128 CTAs @ T=4096, ZERO part_bf16, ZERO inj_part, ZERO __threadfence(), ZERO turnstile!
//              Pure FP32 sh_tot[32][256] (32 KB exact in dead sh_w) -> direct (M_q8, M_sc) + Inj_out!
//   - SK == 2: 256 CTAs @ T=4096 (100% of 170 SMs active @ 2 CTAs/SM!), sk=0 owns streams {0,1},
//              sk=1 owns streams {2,3}, only 4.2 MB L2-hot part_bf16, ZERO ss_part!
//   - Both use 36.9 KB SMEM -> 2 CTAs/SM, single-pass 256T load_quant_x, 1-barrier 2-stage cp.async!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_INJ, int SK>
__global__ __launch_bounds__(256, 2)
void hc_dyn_fused_wb_rms_down_inj_prefill_bm32_kernel(
    __nv_bfloat16*       __restrict__ X,              // [T_cur, 4*H] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out,      // [T_cur, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,       // [T_cur, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,          // [4*H]        FP32
    const int8_t*        __restrict__ W_down_q8,      // [256, 4*H]   INT8
    const float*         __restrict__ W_down_sc,      // [256]        FP32
    const __nv_bfloat16* __restrict__ W_inj,          // [4, 4*H]     BF16 (unused if !HAS_INJ)
    __nv_bfloat16*       __restrict__ partial_bf16,   // [2, T_cur, 256] BF16 (unused if SK == 1)
    float*               __restrict__ inj_part,       // [2, T_cur, 4] FP32 (unused if SK == 1 or !HAS_INJ)
    float*               __restrict__ inv_rms_out,    // [T_cur, 4]   FP32
    int8_t*              __restrict__ M_q8,           // [T_cur, 256] INT8
    float*               __restrict__ M_sc,           // [T_cur]      FP32
    float*               __restrict__ Inj_out,        // [T_cur, 4]   FP32 (unused if !HAS_INJ)
    uint32_t*            __restrict__ sk_done,        // [(T_cur+31)/32] self-resetting turnstile (unused if SK == 1)
    int T_cur, int H, float eps = 1e-6f
) {
    static_assert(SK == 1 || SK == 2, "SK must be 1 or 2");
    constexpr int R = 256;

    if (static_cast<int>(blockIdx.x) * 32 >= T_cur || ((SK == 2) && static_cast<int>(blockIdx.y) >= 2)) return;

    // 38.0 KB static SMEM -> GUARANTEED 2 CTAs/SM on sm_120a!
    __shared__ alignas(16) int8_t sh_w[2][256][64]; // 32,768 B (reused as float sh_tot[32][256] or bf16 sh_out[32][256]!)
    __shared__ alignas(16) int8_t sh_xq[2][32][64]; //  4,096 B
    __shared__ alignas(16) float  sh_xsc[2][32];    //    256 B
    __shared__ alignas(16) float  sh_ws[32][4];     //    512 B
    __shared__ alignas(16) float  sh_inj_tot[32][4];//    512 B
    __shared__ alignas(16) float  sh_inj_s[32][4];  //    512 B (keeps 0 extra live regs across MMA -> 0 spills!)
    __shared__ alignas(16) float  sh_ss[32];        //    128 B
    __shared__ alignas(16) float  sh_ir[32];        //    128 B
    __shared__ int sh_is_last;

    if (threadIdx.x < 128) {
        const int lt = threadIdx.x >> 2; // 0..31
        const int st = threadIdx.x & 3;  // 0..3
        if constexpr (HAS_INJ) sh_inj_tot[lt][st] = 0.0f;
        if constexpr (DO_WRITEBACK) {
            const int tg = static_cast<int>(blockIdx.x) * 32 + lt;
            sh_ws[lt][st] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tg) * 4 + st))))
                : 0.0f;
        }
    }

    float tot[4][2][4];
    float acc_s[4][2][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    auto issue_w = [&](int stage, int s, int k_loc) {
        const int w_r0  = threadIdx.x >> 2; // 0..63 (4 passes -> 256 rows)
        const int w_c16 = threadIdx.x & 3;
        const int h4    = H << 2;
        const int k0    = s * H + k_loc;
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int wr   = w_r0 + p * 64;
            const int sc16 = w_c16 ^ (wr & 3);
            const uint32_t sw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[stage][wr][sc16 << 4]));
            const void* gw = W_down_q8 + static_cast<size_t>(wr) * h4 + k0 + (w_c16 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw), "l"(gw));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    constexpr int N_STREAMS = (SK == 1) ? 4 : 2;

    #pragma unroll 1
    for (int ds = 0; ds < N_STREAMS; ++ds) {
        const int s = ((SK == 1) ? 0 : (static_cast<int>(blockIdx.y) * 2)) + ds;
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn)
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm)
                acc_s[rn][tm][0] = acc_s[rn][tm][1] = acc_s[rn][tm][2] = acc_s[rn][tm][3] = 0.0f;

        if (threadIdx.x < 32) {
            sh_ss[threadIdx.x] = 0.0f;
            if constexpr (HAS_INJ) {
                sh_inj_s[threadIdx.x][0] = sh_inj_s[threadIdx.x][1] = sh_inj_s[threadIdx.x][2] = sh_inj_s[threadIdx.x][3] = 0.0f;
            }
        }
        __syncthreads();

        auto load_quant_x = [&](int stage, int k_loc) {
            const int h4    = H << 2;
            const int xr    = threadIdx.x >> 3;        // 0..31 (1-to-1 with 32 tokens — SINGLE PASS!)
            const int x_c   = (threadIdx.x & 7) * 8;   // 0, 8, ..., 56
            const int x_c16 = (threadIdx.x & 7) >> 1;  // 0..3
            const int x_h8  = (threadIdx.x & 1) << 3;  // 0 or 8
            const int tg_x  = static_cast<int>(blockIdx.x) * 32 + xr;
            const int k0    = s * H + k_loc;
            uint4 raw = (tg_x < T_cur)
                ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tg_x) * h4 + k0 + x_c)
                : make_uint4(0, 0, 0, 0);
            auto* bv = reinterpret_cast<__nv_bfloat162*>(&raw);

            if constexpr (DO_WRITEBACK) {
                if (tg_x < T_cur) {
                    const uint4 braw = __ldg(reinterpret_cast<const uint4*>(
                        block_out + static_cast<size_t>(tg_x) * H + k_loc + x_c));
                    const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
                    const float ws_s = sh_ws[xr][s];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 bf = __bfloat1622float2(bb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_s, xf.x), fmaf(bf.y, ws_s, xf.y));
                    }
                    *reinterpret_cast<uint4*>(X + static_cast<size_t>(tg_x) * h4 + k0 + x_c) = raw;
                }
            }

            float2 v0 = __bfloat1622float2(bv[0]);
            float2 v1 = __bfloat1622float2(bv[1]);
            float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, v1.y * v1.y)));
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
            v0.x *= g0.x; v0.y *= g0.y; v1.x *= g0.z; v1.y *= g0.w;

            float2 v2 = __bfloat1622float2(bv[2]);
            float2 v3 = __bfloat1622float2(bv[3]);
            ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, ss))));
            ss += __shfl_xor_sync(0xffffffffu, ss, 1, 8);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);
            ss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);
            if ((threadIdx.x & 7) == 0) sh_ss[xr] += ss;

            const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));
            v2.x *= g1.x; v2.y *= g1.y; v3.x *= g1.z; v3.y *= g1.w;

            if constexpr (HAS_INJ) {
                #pragma unroll 1
                for (int r = 0; r < 4; ++r) {
                    const uint4 wir = __ldg(reinterpret_cast<const uint4*>(
                        W_inj + static_cast<size_t>(r) * h4 + k0 + x_c));
                    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wir);
                    const float2 w0 = __bfloat1622float2(wv[0]);
                    const float2 w1 = __bfloat1622float2(wv[1]);
                    const float2 w2 = __bfloat1622float2(wv[2]);
                    const float2 w3 = __bfloat1622float2(wv[3]);
                    float d_inj = fmaf(v0.x, w0.x, fmaf(v0.y, w0.y, fmaf(v1.x, w1.x, fmaf(v1.y, w1.y,
                                  fmaf(v2.x, w2.x, fmaf(v2.y, w2.y, fmaf(v3.x, w3.x, v3.y * w3.y)))))));
                    d_inj += __shfl_xor_sync(0xffffffffu, d_inj, 1, 8);
                    d_inj += __shfl_xor_sync(0xffffffffu, d_inj, 2, 8);
                    d_inj += __shfl_xor_sync(0xffffffffu, d_inj, 4, 8);
                    if ((threadIdx.x & 7) == 0) sh_inj_s[xr][r] += d_inj;
                }
            }

            float amax = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))),
                               fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v3.x), fabsf(v3.y))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
            const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if ((threadIdx.x & 7) == 0) sh_xsc[stage][xr] = sc;
            auto pack4 = [&](float a0, float a1, float a2, float a3) -> uint32_t {
                const int q0 = max(-127, min(127, __float2int_rn(a0 * inv)));
                const int q1 = max(-127, min(127, __float2int_rn(a1 * inv)));
                const int q2 = max(-127, min(127, __float2int_rn(a2 * inv)));
                const int q3 = max(-127, min(127, __float2int_rn(a3 * inv)));
                return static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                     | (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
            };
            uint2 p2;
            p2.x = pack4(v0.x, v0.y, v1.x, v1.y);
            p2.y = pack4(v2.x, v2.y, v3.x, v3.y);
            const int sc16 = x_c16 ^ (xr & 3);
            *reinterpret_cast<uint2*>(&sh_xq[stage][xr][(sc16 << 4) + x_h8]) = p2;
        };

        issue_w(0, s, 0);
        load_quant_x(0, 0);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        #pragma unroll 1
        for (int k_loc = 0; k_loc < H; k_loc += 64) {
            const int cur = (k_loc >> 6) & 1;
            const int nxt = cur ^ 1;
            if (k_loc + 64 < H) {
                issue_w(nxt, s, k_loc + 64);
            }

            const int warp = threadIdx.x >> 5;
            const int wn   = warp >> 1;
            const int wt   = warp & 1;
            const int lane = threadIdx.x & 31;
            const int tl   = lane & 3;
            #pragma unroll
            for (int rn = 0; rn < 4; ++rn) {
                const int wr = wn * 64 + rn * 16 + (lane & 15);
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    const int xr_m = wt * 16 + tm * 8 + (lane & 7);
                    #pragma unroll
                    for (int k32 = 0; k32 < 2; ++k32) {
                        const int c16_a = (k32 << 1) + (lane >> 4);
                        const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
                        uint32_t a0, a1, a2, a3, b0, b1;
                        const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[cur][wr][(c16_a ^ (wr & 3)) << 4]));
                        const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_xq[cur][xr_m][(c16_b ^ (xr_m & 3)) << 4]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b0), "=r"(b1) : "r"(ax));
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                     : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                    const int lt = wt * 16 + tm * 8 + tl * 2;
                    const float xsc0 = sh_xsc[cur][lt + 0];
                    const float xsc1 = sh_xsc[cur][lt + 1];
                    acc_s[rn][tm][0] = fmaf(static_cast<float>(d0), xsc0, acc_s[rn][tm][0]);
                    acc_s[rn][tm][1] = fmaf(static_cast<float>(d1), xsc1, acc_s[rn][tm][1]);
                    acc_s[rn][tm][2] = fmaf(static_cast<float>(d2), xsc0, acc_s[rn][tm][2]);
                    acc_s[rn][tm][3] = fmaf(static_cast<float>(d3), xsc1, acc_s[rn][tm][3]);
                }
            }

            if (k_loc + 64 < H) {
                load_quant_x(nxt, k_loc + 64);
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

        // Stream s complete: finalize inv_rms, fold sh_inj_s & acc_s * inv_rms -> tot!
        __syncthreads();
        if (threadIdx.x < 32) {
            const int tg_e = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
            float ir_v = 0.0f;
            if (tg_e < T_cur) {
                ir_v = rsqrtf(sh_ss[threadIdx.x] / static_cast<float>(H) + eps);
                inv_rms_out[static_cast<size_t>(tg_e) * 4 + s] = ir_v;
                if constexpr (HAS_INJ) {
                    const float sc = ir_v * 0.25f;
                    sh_inj_tot[threadIdx.x][0] = fmaf(sh_inj_s[threadIdx.x][0], sc, sh_inj_tot[threadIdx.x][0]);
                    sh_inj_tot[threadIdx.x][1] = fmaf(sh_inj_s[threadIdx.x][1], sc, sh_inj_tot[threadIdx.x][1]);
                    sh_inj_tot[threadIdx.x][2] = fmaf(sh_inj_s[threadIdx.x][2], sc, sh_inj_tot[threadIdx.x][2]);
                    sh_inj_tot[threadIdx.x][3] = fmaf(sh_inj_s[threadIdx.x][3], sc, sh_inj_tot[threadIdx.x][3]);
                }
            }
            sh_ir[threadIdx.x] = ir_v;
        }
        __syncthreads(); // broadcasts sh_ir[0..31] AND frees sh_w for next stream or epilogue!

        const int wt_e  = (threadIdx.x >> 5) & 1;
        const int tl_e  = threadIdx.x & 3;
        const int lt0_m = wt_e * 16 + tl_e * 2;
        const float ir00 = sh_ir[lt0_m + 0], ir01 = sh_ir[lt0_m + 1];
        const float ir10 = sh_ir[lt0_m + 8], ir11 = sh_ir[lt0_m + 9];
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            tot[rn][0][0] = fmaf(acc_s[rn][0][0], ir00, tot[rn][0][0]);
            tot[rn][0][1] = fmaf(acc_s[rn][0][1], ir01, tot[rn][0][1]);
            tot[rn][0][2] = fmaf(acc_s[rn][0][2], ir00, tot[rn][0][2]);
            tot[rn][0][3] = fmaf(acc_s[rn][0][3], ir01, tot[rn][0][3]);
            tot[rn][1][0] = fmaf(acc_s[rn][1][0], ir10, tot[rn][1][0]);
            tot[rn][1][1] = fmaf(acc_s[rn][1][1], ir11, tot[rn][1][1]);
            tot[rn][1][2] = fmaf(acc_s[rn][1][2], ir10, tot[rn][1][2]);
            tot[rn][1][3] = fmaf(acc_s[rn][1][3], ir11, tot[rn][1][3]);
        }
    }

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int wn       = warp >> 1;
    const int wt       = warp & 1;
    const int lane     = tid & 31;
    const int tok_base = static_cast<int>(blockIdx.x) * 32;
    const int sk       = (SK == 1) ? 0 : static_cast<int>(blockIdx.y);
    const int g        = lane >> 2;
    const int tl       = lane & 3;
    if constexpr (SK == 1) {
        // ZERO partial_bf16, ZERO inj_part, ZERO __threadfence(), ZERO turnstile!!
        if constexpr (HAS_INJ) {
            if (tid < 32) {
                const int tg = tok_base + tid;
                if (tg < T_cur && Inj_out != nullptr) {
                    *reinterpret_cast<float4*>(Inj_out + static_cast<size_t>(tg) * 4) =
                        *reinterpret_cast<const float4*>(&sh_inj_tot[tid][0]);
                }
            }
        }
        // Stage EXACT FP32 tot[32][256] directly into dead sh_w (32,768 B exact!)
        auto* sh_tot = reinterpret_cast<float(*)[256]>(sh_w);
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
            const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
            const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int lt0 = wt * 16 + tm * 8 + tl * 2, lt1 = lt0 + 1;
                sh_tot[lt0][rr0] = tot[rn][tm][0] * wsc0;
                sh_tot[lt0][rr1] = tot[rn][tm][2] * wsc1;
                sh_tot[lt1][rr0] = tot[rn][tm][1] * wsc0;
                sh_tot[lt1][rr1] = tot[rn][tm][3] * wsc1;
            }
        }
        __syncthreads();

        // 8 warps x 4 tokens/warp = 32 tokens -> SiLU -> (M_q8, M_sc) directly from SMEM!
        const int c0 = lane * 8;
        #pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const int lt  = warp * 4 + j;
            const int tok = tok_base + lt;
            if (tok >= T_cur) break;

            const float4 v0 = *reinterpret_cast<const float4*>(&sh_tot[lt][c0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sh_tot[lt][c0 + 4]);
            float acc[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = acc[k] / (1.0f + __expf(-acc[k]));
                amax = fmaxf(amax, fabsf(acc[k]));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if (lane == 0) M_sc[tok] = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            auto pack4 = [&](float x0, float x1, float x2, float x3) -> uint32_t {
                const int q0 = max(-127, min(127, __float2int_rn(x0 * inv)));
                const int q1 = max(-127, min(127, __float2int_rn(x1 * inv)));
                const int q2 = max(-127, min(127, __float2int_rn(x2 * inv)));
                const int q3 = max(-127, min(127, __float2int_rn(x3 * inv)));
                return static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                     | (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
            };
            uint2 p2;
            p2.x = pack4(acc[0], acc[1], acc[2], acc[3]);
            p2.y = pack4(acc[4], acc[5], acc[6], acc[7]);
            *reinterpret_cast<uint2*>(M_q8 + static_cast<size_t>(tok) * R + c0) = p2;
        }
    } else {
        // SK == 2: flush 2-split inj_part & BF16 partial (only 4.2 MB!) + lightweight turnstile!
        if constexpr (HAS_INJ) {
            if (tid < 32) {
                const int tg = tok_base + tid;
                if (tg < T_cur) {
                    *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg) * 4) =
                        *reinterpret_cast<const float4*>(&sh_inj_tot[tid][0]);
                }
            }
        }
        auto* sh_out = reinterpret_cast<__nv_bfloat16(*)[256]>(sh_w);
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int rr0 = wn * 64 + rn * 16 + g, rr1 = rr0 + 8;
            const float wsc0 = __ldg(W_down_sc + rr0) * 0.25f;
            const float wsc1 = __ldg(W_down_sc + rr1) * 0.25f;
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int lt0 = wt * 16 + tm * 8 + tl * 2, lt1 = lt0 + 1;
                sh_out[lt0][rr0] = __float2bfloat16(tot[rn][tm][0] * wsc0);
                sh_out[lt0][rr1] = __float2bfloat16(tot[rn][tm][2] * wsc1);
                sh_out[lt1][rr0] = __float2bfloat16(tot[rn][tm][1] * wsc0);
                sh_out[lt1][rr1] = __float2bfloat16(tot[rn][tm][3] * wsc1);
            }
        }
        __syncthreads();

        const size_t sk_stride = static_cast<size_t>(T_cur) * R;
        const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int lt  = idx >> 5;
            const int c   = (idx & 31) * 8;
            const int tg  = tok_base + lt;
            if (tg < T_cur) {
                *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + c) =
                    *reinterpret_cast<const uint4*>(&sh_out[lt][c]);
            }
        }

        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&sk_done[blockIdx.x], 1u);
            sh_is_last = (prev == 1u) ? 1 : 0;
            if (sh_is_last) sk_done[blockIdx.x] = 0u;
        }
        __syncthreads();
        if (!sh_is_last) return;

        if constexpr (HAS_INJ) {
            if (tid < 128) {
                const int lt = tid >> 2;
                const int r  = tid & 3;
                const int tg = tok_base + lt;
                if (tg < T_cur && Inj_out != nullptr) {
                    const float a = __ldcg(&inj_part[(static_cast<size_t>(0) * T_cur + tg) * 4 + r]);
                    const float b = __ldcg(&inj_part[(static_cast<size_t>(1) * T_cur + tg) * 4 + r]);
                    Inj_out[static_cast<size_t>(tg) * 4 + r] = a + b;
                }
            }
        }

        const int c0 = lane * 8;
        #pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const int lt  = warp * 4 + j;
            const int tok = tok_base + lt;
            if (tok >= T_cur) break;

            const size_t base_off = static_cast<size_t>(tok) * R + c0;
            const uint4 raw_own = *reinterpret_cast<const uint4*>(&sh_out[lt][c0]);
            uint4 raw_peer;
            const void* ptr = partial_bf16 + static_cast<size_t>(sk ^ 1) * sk_stride + base_off;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(raw_peer.x), "=r"(raw_peer.y), "=r"(raw_peer.z), "=r"(raw_peer.w)
                         : "l"(ptr));
            const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&raw_own);
            const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&raw_peer);
            float acc[8];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f0 = __bfloat1622float2(b0[q]);
                const float2 f1 = __bfloat1622float2(b1[q]);
                acc[q * 2 + 0] = f0.x + f1.x;
                acc[q * 2 + 1] = f0.y + f1.y;
            }
            float amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = acc[k] / (1.0f + __expf(-acc[k]));
                amax = fmaxf(amax, fabsf(acc[k]));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if (lane == 0) M_sc[tok] = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            auto pack4 = [&](float x0, float x1, float x2, float x3) -> uint32_t {
                const int q0 = max(-127, min(127, __float2int_rn(x0 * inv)));
                const int q1 = max(-127, min(127, __float2int_rn(x1 * inv)));
                const int q2 = max(-127, min(127, __float2int_rn(x2 * inv)));
                const int q3 = max(-127, min(127, __float2int_rn(x3 * inv)));
                return static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                     | (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
            };
            uint2 p2;
            p2.x = pack4(acc[0], acc[1], acc[2], acc[3]);
            p2.y = pack4(acc[4], acc[5], acc[6], acc[7]);
            *reinterpret_cast<uint2*>(M_q8 + base_off) = p2;
        }
    }
}

template <bool EMIT_FP16_ROT, bool EMIT_MXF4_1T>
__global__ __launch_bounds__(256, 2)
void hc_dyn_fused_up_mix_prefill_kernel(
    const int8_t*        __restrict__ M_q8,       // [T_cur, R]   INT8
    const float*         __restrict__ M_sc,       // [T_cur]      FP32
    const int8_t*        __restrict__ W_up_q8,    // [4*H, R]     INT8
    const float*         __restrict__ W_up_sc,    // [4*H]        FP32
    const __nv_bfloat16* __restrict__ X,          // [T_cur, 4*H] BF16 (L2-hot!)
    const float*         __restrict__ inv_rms,    // [T_cur, 4]   FP32
    const float*         __restrict__ gamma,      // [4*H]        FP32
    __nv_bfloat16*       __restrict__ Y_out,      // [T_cur, H]   BF16
    __half*              __restrict__ Y_rot,      // [T_cur, H]   FP16 (used if EMIT_FP16_ROT)
    uint32_t*            __restrict__ Y_mxf4_q4,  // [T_cur, H/8] E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             __restrict__ Y_mxf4_s1,  // [T_cur, H/16] UE4M3 (used if EMIT_MXF4_1T)
    int T_cur, int H, int R
) {
    // L2 Cache-Wave CTA Swizzle: group kGroupT=4 consecutive token-tiles over the same i_base W_up slice!
    int bx_ch = blockIdx.x;
    int by_tk = blockIdx.y;
    if (gridDim.x > 1 && gridDim.y > 1) {
        constexpr int kGroupT = 4;
        const int linear = by_tk * gridDim.x + bx_ch;
        const int ctas_per_grp = kGroupT * gridDim.x;
        const int grp = linear / ctas_per_grp;
        const int rem = linear - grp * ctas_per_grp;
        const int t_base_blk = grp * kGroupT;
        const int t_in_grp = min(kGroupT, static_cast<int>(gridDim.y) - t_base_blk);
        bx_ch = rem / t_in_grp;
        by_tk = t_base_blk + (rem - bx_ch * t_in_grp);
    }

    const int i_base   = bx_ch * 64;
    const int tok_base = by_tk * 64;
    if (i_base >= H || tok_base >= T_cur) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 2;   // 0..1 -> 32 tokens
    const int s    = warp & 3;    // 0..3 -> stream
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    // 42.25 KB static SMEM -> 2 CTAs/SM on sm_120a!
    // Padded g_h[4][64][66] (33,792 B < 41,216 B) eliminates 4-way epilogue bank conflicts!
    union ShMem {
        struct {
            int8_t m[2][64][64];     //  8,192 B (XOR-swizzled)
            int8_t w[2][4][64][64];  // 32,768 B (XOR-swizzled)
            float  msc[64];          //    256 B
        } k;
        __half g_h[4][64][66];       // 33,792 B (padded +2 halfs = 4B -> 0 bank conflicts!)
    };
    __shared__ alignas(16) ShMem sh;
    __shared__ alignas(16) float sh_ir[64][4]; // 1,024 B

    if (tid < 64) {
        const int tg = tok_base + tid;
        sh.k.msc[tid] = (tg < T_cur) ? __ldg(M_sc + tg) : 0.0f;
        if (tg < T_cur) {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) = *reinterpret_cast<const float4*>(inv_rms + static_cast<size_t>(tg) * 4);
        } else {
            *reinterpret_cast<float4*>(&sh_ir[tid][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    int32_t d[4][4][4];
    #pragma unroll
    for (int cn = 0; cn < 4; ++cn)
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt)
            d[cn][qt][0] = d[cn][qt][1] = d[cn][qt][2] = d[cn][qt][3] = 0;

    const int w_r       = tid >> 2;
    const int w_c16     = tid & 3;
    const int sc16_w    = w_c16 ^ (w_r & 3);
    const int tg_m      = tok_base + w_r;
    const int tg_m_safe = (tg_m < T_cur) ? tg_m : (T_cur - 1);
    const int sb_m      = (tg_m < T_cur) ? 16 : 0;

    auto issue_stage = [&](int stage, int k0) {
        const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.m[stage][w_r][sc16_w << 4]));
        const void* gm_ptr = M_q8 + static_cast<size_t>(tg_m_safe) * R + k0 + (w_c16 << 4);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sm), "l"(gm_ptr), "r"(sb_m));
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            const uint32_t sw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[stage][st_i][w_r][sc16_w << 4]));
            const void* gw_ptr = W_up_q8 + static_cast<size_t>(st_i * H + i_base + w_r) * R + k0 + (w_c16 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw), "l"(gw_ptr));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int n_steps = R >> 6;
    issue_stage(0, 0);
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            issue_stage(nxt, (step + 1) << 6);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            const int c16_a = (k32 << 1) + (lane >> 4);
            const int c16_b = (k32 << 1) + ((lane >> 3) & 1);
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int qt = 0; qt < 4; ++qt) {
                const int mr = wt * 32 + qt * 8 + (lane & 7);
                const uint32_t am = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.m[cur][mr][(c16_b ^ (mr & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[qt]), "=r"(b1[qt]) : "r"(am));
            }
            #pragma unroll
            for (int cn = 0; cn < 4; ++cn) {
                const int wr = cn * 16 + (lane & 15);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][s][wr][(c16_a ^ (wr & 3)) << 4]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int qt = 0; qt < 4; ++qt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(d[cn][qt][0]), "+r"(d[cn][qt][1]), "+r"(d[cn][qt][2]), "+r"(d[cn][qt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[qt]), "r"(b1[qt]));
                }
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    float msc0[4], msc1[4];
    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        const int tk0 = wt * 32 + qt * 8 + tl * 2;
        msc0[qt] = sh.k.msc[tk0 + 0] * 0.5f;
        msc1[qt] = sh.k.msc[tk0 + 1] * 0.5f;
    }
    __syncthreads();

    const int H4 = 4 * H;
    const int row_base = s * H + i_base;
    float sc0[4], sc1[4];
    #pragma unroll
    for (int cn = 0; cn < 4; ++cn) {
        sc0[cn] = __ldg(W_up_sc + row_base + cn * 16 + g);
        sc1[cn] = __ldg(W_up_sc + row_base + cn * 16 + g + 8);
    }

    const __half2 h_half = __float2half2_rn(0.5f);
    auto fast_sig2 = [&](float hx0, float hx1) -> __half2 {
        const __half2 in2 = __floats2half2_rn(hx0, hx1);
        uint32_t out_u;
        asm("tanh.approx.f16x2 %0, %1;" : "=r"(out_u) : "r"(*reinterpret_cast<const uint32_t*>(&in2)));
        return __hfma2(*reinterpret_cast<const __half2*>(&out_u), h_half, h_half);
    };

    #pragma unroll
    for (int cn = 0; cn < 4; ++cn) {
        const int ch0 = cn * 16 + g, ch1 = ch0 + 8;
        #pragma unroll
        for (int qt = 0; qt < 4; ++qt) {
            const int tk0 = wt * 32 + qt * 8 + tl * 2, tk1 = tk0 + 1;
            const __half2 s01 = fast_sig2(static_cast<float>(d[cn][qt][0]) * sc0[cn] * msc0[qt],
                                          static_cast<float>(d[cn][qt][1]) * sc0[cn] * msc1[qt]);
            const __half2 s23 = fast_sig2(static_cast<float>(d[cn][qt][2]) * sc1[cn] * msc0[qt],
                                          static_cast<float>(d[cn][qt][3]) * sc1[cn] * msc1[qt]);
            sh.g_h[s][tk0][ch0] = __low2half(s01);
            sh.g_h[s][tk1][ch0] = __high2half(s01);
            sh.g_h[s][tk0][ch1] = __low2half(s23);
            sh.g_h[s][tk1][ch1] = __high2half(s23);
        }
    }
    __syncthreads();

    const int ch_l = lane * 2;
    float2 gm[4];
    #pragma unroll
    for (int st_i = 0; st_i < 4; ++st_i) {
        gm[st_i] = __ldg(reinterpret_cast<const float2*>(gamma + static_cast<size_t>(st_i) * H + i_base + ch_l));
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int tk_loc = warp * 8 + j;
        const int tg = tok_base + tk_loc;
        if (tg < T_cur) {
            float a = 0.0f, b = 0.0f;
            const size_t xrow = static_cast<size_t>(tg) * H4 + i_base + ch_l;
            #pragma unroll
            for (int st_i = 0; st_i < 4; ++st_i) {
                const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(X + xrow + static_cast<size_t>(st_i) * H);
                const __half2 gv = *reinterpret_cast<const __half2*>(&sh.g_h[st_i][tk_loc][ch_l]);
                const float2 xf = __bfloat1622float2(xv);
                const float2 gf = __half22float2(gv);
                const float ir  = sh_ir[tk_loc][st_i];
                a = fmaf(xf.x * ir * gm[st_i].x, gf.x, a);
                b = fmaf(xf.y * ir * gm[st_i].y, gf.y, b);
            }
            a *= 0.25f;
            b *= 0.25f;
            const size_t yoff = static_cast<size_t>(tg) * H + i_base + ch_l;
            const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
            if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + yoff) = y2;
            if constexpr (EMIT_FP16_ROT) {
                if (Y_rot != nullptr) {
                    float ra = a, rb = b;
                    hc_dyn_wht64_warp(ra, rb, lane);
                    *reinterpret_cast<__half2*>(Y_rot + yoff) = __floats2half2_rn(ra, rb);
                }
            }
            if constexpr (EMIT_MXF4_1T) {
                if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                    const size_t gid = static_cast<size_t>(tg) * (H >> 4) + static_cast<size_t>(bx_ch) * 4 + (lane >> 3);
                    hc_dyn_emit_mxf4_g16_lane8(y2, lane & 7, gid, Y_mxf4_q4, Y_mxf4_s1);
                }
            }
        }
    }
}

// Required workspace bytes in `workspace_buf` (fits well inside existing `dHcGate` for all T >= 32!)
inline size_t hc_dyn_sram_fused_workspace_bytes(int T, int H, int R, int prefill_t_chunk = 4096) {
    const size_t small_t_s1 =
        (8ULL * static_cast<size_t>(R + 4) * 32ULL + static_cast<size_t>((R / 16) + 1) * 8ULL * 32ULL) * sizeof(float)
        + 32ULL * static_cast<size_t>(R) * sizeof(__nv_bfloat16)
        + 32ULL * 4ULL * sizeof(float) + 4096ULL;
    const size_t small_t_s2 =
        32ULL * static_cast<size_t>(R) * sizeof(__nv_bfloat16)
        + 32ULL * 4ULL * sizeof(float)
        + 4ULL * static_cast<size_t>(H) * 32ULL * sizeof(float) + 4096ULL;
    const size_t small_t_bytes = (small_t_s2 > small_t_s1) ? small_t_s2 : small_t_s1;
    if (T <= 64) return small_t_bytes;
    const int tc = (T < prefill_t_chunk) ? T : prefill_t_chunk;
    const int sk = (((tc + 63) / 64) <= 8) ? 16 : 8;
    const size_t pref_bytes =
        static_cast<size_t>(sk) * tc * R * sizeof(__nv_bfloat16)
        + static_cast<size_t>(sk) * tc * sizeof(float)
        + static_cast<size_t>(sk) * tc * 4ULL * sizeof(float)
        + static_cast<size_t>(tc) * 4ULL * sizeof(float)
        + static_cast<size_t>(tc) * R * sizeof(int8_t)
        + static_cast<size_t>(tc) * sizeof(float)
        + 4096ULL;
    return (pref_bytes > small_t_bytes) ? pref_bytes : small_t_bytes;
}

// Unified Wave 4A Zero-KLD SRAM-Fused Exact Dynamic HC8 Dispatcher!
//   - `workspace_buf`: scratch buffer of at least `hc_dyn_sram_fused_workspace_bytes(T, H, R)` bytes
//   - `sk_done_buf`  : zero-initialized self-resetting `uint32_t` array of at least `max(R/16 + 1, (min(T, prefill_t_chunk) + 31) / 32)`
//   - `prefill_t_chunk`: L2-pinning chunk size for T > 64 (default 4096 -> full T=4096 fits in 96 MB RTX 5090 L2!)
template <bool DO_WRITEBACK, bool EMIT_FP16_ROT = false, bool EMIT_MXF4_1T = false>
inline void launch_hc_dynamic_sram_fused(
    __nv_bfloat16*       X,               // [T, 4*H] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* block_out,       // [T, H]   BF16 (nullable if !DO_WRITEBACK)
    const float*         prev_inj,        // [T, 4]   FP32 (nullable if !DO_WRITEBACK)
    const float*         gamma,           // [4*H]    FP32
    const int8_t*        W_down_q8,       // [R, 4*H] INT8
    const float*         W_down_sc,       // [R]      FP32
    const int8_t*        W_up_q8,         // [4*H, R] INT8
    const float*         W_up_sc,         // [4*H]    FP32
    const __nv_bfloat16* W_inj,           // [4, 4*H] BF16 (nullptr for final mixer)
    float*               Inj_out,         // [T, 4]   FP32 (nullptr for final mixer)
    __nv_bfloat16*       Y_out,           // [T, H]   BF16
    __half*              Y_rot,           // [T, H]   FP16 (used if EMIT_FP16_ROT)
    uint32_t*            Y_mxf4_q4,       // [T, H/8] E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             Y_mxf4_s1,       // [T, H/16] UE4M3 (used if EMIT_MXF4_1T)
    void*                workspace_buf,   // scratch memory (see hc_dyn_sram_fused_workspace_bytes)
    uint32_t*            sk_done_buf,     // zero-init self-resetting turnstile counters
    int T, int H, int R,
    cudaStream_t stream = nullptr,
    int prefill_t_chunk = 4096,
    int prefill_sk_override = 0,          // 0 = auto (4 BM=64 256T for T>=2048; 2/8/16 for smaller); 1/2 = BM=32 256T
    float eps = 1e-6f
) {
    if (T <= 0 || H <= 0 || R <= 0) return;
    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);
    auto align256_ptr = [](uintptr_t p) -> uintptr_t { return (p + 255ULL) & ~255ULL; };

    // Regime 3: T == 1 Single-Token Decode (2 launches, 0 X_norm!)
    if (T == 1) {
        uintptr_t cur = align256_ptr(reinterpret_cast<uintptr_t>(workspace_buf));
        __nv_bfloat16* m_down = reinterpret_cast<__nv_bfloat16*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(R) * sizeof(__nv_bfloat16));
        float* inv_rms_buf = reinterpret_cast<float*>(cur);

        const int n_down = has_inj ? (R + 4) : R;
        if (has_inj) {
            hc_dyn_fused_t1_rms_down_inj_kernel<DO_WRITEBACK, true><<<n_down, 256, 0, stream>>>(
                X, block_out, prev_inj, gamma, W_down_q8, W_down_sc, W_inj, m_down, Inj_out, inv_rms_buf, H, R, eps);
        } else {
            hc_dyn_fused_t1_rms_down_inj_kernel<DO_WRITEBACK, false><<<n_down, 256, 0, stream>>>(
                X, block_out, prev_inj, gamma, W_down_q8, W_down_sc, nullptr, m_down, nullptr, inv_rms_buf, H, R, eps);
        }
        hc_dyn_fused_t1_up_mix_wb_kernel<DO_WRITEBACK, EMIT_FP16_ROT, EMIT_MXF4_1T><<<H >> 6, 512, 0, stream>>>(
            X, block_out, prev_inj, inv_rms_buf, gamma, m_down, W_up_q8, W_up_sc, Y_out, Y_rot, Y_mxf4_q4, Y_mxf4_s1, H, R);
        return;
    }

    // Regime 2: Small-T Batched Decode (2 <= T <= 64, chunked at <= 32)
    if (T <= 64) {
        auto run_small_chunk = [&](int off, int cnt) {
            const int r_tot = has_inj ? (R + 4) : R;
            const int n_bx  = (R >> 4) + (has_inj ? 1 : 0);
            const int t_max = (cnt <= 8) ? 8 : ((cnt <= 16) ? 16 : 32);

            uintptr_t cur = align256_ptr(reinterpret_cast<uintptr_t>(workspace_buf));
            __nv_bfloat16* m_down = reinterpret_cast<__nv_bfloat16*>(cur);
            cur = align256_ptr(cur + static_cast<size_t>(t_max) * R * sizeof(__nv_bfloat16));
            float* inv_rms_buf = reinterpret_cast<float*>(cur);
            cur = align256_ptr(cur + static_cast<size_t>(t_max) * 4ULL * sizeof(float));
            // S1 ephemeral buffers (dead once S1 finishes; reused by S2 128-CTA WHT-64 turnstile!):
            float* partial = reinterpret_cast<float*>(cur);
            uintptr_t cur_s1 = align256_ptr(cur + 8ULL * r_tot * t_max * sizeof(float));
            float* ss_part = reinterpret_cast<float*>(cur_s1);
            float* y_part  = reinterpret_cast<float*>(cur);

            __nv_bfloat16*       Xc  = X + static_cast<size_t>(off) * (4 * H);
            const __nv_bfloat16* bc  = block_out ? (block_out + static_cast<size_t>(off) * H) : nullptr;
            const float*         pic = prev_inj  ? (prev_inj  + static_cast<size_t>(off) * 4) : nullptr;
            float*               ioc = Inj_out   ? (Inj_out   + static_cast<size_t>(off) * 4) : nullptr;
            __nv_bfloat16*       Yc  = Y_out     ? (Y_out     + static_cast<size_t>(off) * H) : nullptr;
            __half*              Yrc = Y_rot     ? (Y_rot     + static_cast<size_t>(off) * H) : nullptr;
            uint32_t*            Yq4 = Y_mxf4_q4 ? (Y_mxf4_q4 + static_cast<size_t>(off) * (H >> 3)) : nullptr;
            uint8_t*             Ys1 = Y_mxf4_s1 ? (Y_mxf4_s1 + static_cast<size_t>(off) * (H >> 4)) : nullptr;

            auto launch_pair = [&]<int TM>() {
                if (has_inj) {
                    hc_dyn_fused_small_t_rms_down_inj_kernel<DO_WRITEBACK, true, TM><<<dim3(n_bx, 8), 256, 0, stream>>>(
                        Xc, bc, pic, gamma, W_down_q8, W_down_sc, W_inj, partial, ss_part, m_down, ioc, inv_rms_buf,
                        sk_done_buf, H, R, r_tot, cnt, eps);
                } else {
                    hc_dyn_fused_small_t_rms_down_inj_kernel<DO_WRITEBACK, false, TM><<<dim3(n_bx, 8), 256, 0, stream>>>(
                        Xc, bc, pic, gamma, W_down_q8, W_down_sc, nullptr, partial, ss_part, m_down, nullptr, inv_rms_buf,
                        sk_done_buf, H, R, r_tot, cnt, eps);
                }
                if constexpr (EMIT_FP16_ROT) {
                    if (sk_done_buf != nullptr && (H >> 6) <= 64) {
                        hc_dyn_fused_small_t_up_mix_wb_h64_128cta_kernel<DO_WRITEBACK, true, EMIT_MXF4_1T, TM><<<dim3(H >> 6, 4), 128, 0, stream>>>(
                            Xc, bc, pic, inv_rms_buf, gamma, m_down, W_up_q8, W_up_sc, Yc, Yrc, Yq4, Ys1, y_part, sk_done_buf, H, R, cnt);
                    } else {
                        hc_dyn_fused_small_t_up_mix_wb_h64_kernel<DO_WRITEBACK, true, EMIT_MXF4_1T, TM><<<H >> 6, 512, 0, stream>>>(
                            Xc, bc, pic, inv_rms_buf, gamma, m_down, W_up_q8, W_up_sc, Yc, Yrc, Yq4, Ys1, H, R, cnt);
                    }
                } else {
                    hc_dyn_fused_small_t_up_mix_wb_128cta_kernel<DO_WRITEBACK, EMIT_MXF4_1T, TM><<<H >> 4, 128, 0, stream>>>(
                        Xc, bc, pic, inv_rms_buf, gamma, m_down, W_up_q8, W_up_sc, Yc, Yq4, Ys1, H, R, cnt);
                }
            };

            if (cnt <= 8)       launch_pair.template operator()<8>();
            else if (cnt <= 16) launch_pair.template operator()<16>();
            else                launch_pair.template operator()<32>();
        };

        for (int off = 0; off < T; off += 32) {
            const int cnt = ((T - off) > 32) ? 32 : (T - off);
            run_small_chunk(off, cnt);
        }
        return;
    }

    // Regime 1: Prefill / Large-T (`T > 64`, 2-CTA/SM 256T INT8 IMMA `m16n8k32`, R == 256)
    const int chunk_sz = (prefill_t_chunk >= 64) ? ((prefill_t_chunk + 63) & ~63) : 4096;
    for (int off = 0; off < T; off += chunk_sz) {
        const int T_cur = ((T - off) > chunk_sz) ? chunk_sz : (T - off);
        const int n_t64 = (T_cur + 63) / 64;
        const int n_t32 = (T_cur + 31) / 32;
        int sk = prefill_sk_override;
        if (sk <= 0) {
            if (n_t64 <= 8 && ((H % 256) == 0)) sk = 16;
            else                                sk = 4;
        }
        if ((sk == 16 && (H % 256) != 0) || (sk == 8 && (H % 128) != 0)) sk = 4;

        uintptr_t cur = align256_ptr(reinterpret_cast<uintptr_t>(workspace_buf));
        __nv_bfloat16* part_bf16 = reinterpret_cast<__nv_bfloat16*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(sk) * T_cur * R * sizeof(__nv_bfloat16));
        float* ss_part = reinterpret_cast<float*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(sk) * T_cur * sizeof(float));
        float* inj_part = reinterpret_cast<float*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(sk) * T_cur * 4ULL * sizeof(float));
        float* inv_rms_buf = reinterpret_cast<float*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(T_cur) * 4ULL * sizeof(float));
        int8_t* m_q8 = reinterpret_cast<int8_t*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(T_cur) * R * sizeof(int8_t));
        float* m_sc = reinterpret_cast<float*>(cur);

        __nv_bfloat16*       Xc  = X + static_cast<size_t>(off) * (4 * H);
        const __nv_bfloat16* bc  = block_out ? (block_out + static_cast<size_t>(off) * H) : nullptr;
        const float*         pic = prev_inj  ? (prev_inj  + static_cast<size_t>(off) * 4) : nullptr;
        float*               ioc = Inj_out   ? (Inj_out   + static_cast<size_t>(off) * 4) : nullptr;
        __nv_bfloat16*       Yc  = Y_out     ? (Y_out     + static_cast<size_t>(off) * H) : nullptr;
        __half*              Yrc = Y_rot     ? (Y_rot     + static_cast<size_t>(off) * H) : nullptr;
        uint32_t*            Yq4 = Y_mxf4_q4 ? (Y_mxf4_q4 + static_cast<size_t>(off) * (H >> 3)) : nullptr;
        uint8_t*             Ys1 = Y_mxf4_s1 ? (Y_mxf4_s1 + static_cast<size_t>(off) * (H >> 4)) : nullptr;

        if (sk == 1) {
            if (has_inj) {
                hc_dyn_fused_wb_rms_down_inj_prefill_bm32_kernel<DO_WRITEBACK, true, 1><<<dim3(n_t32, 1), 256, 0, stream>>>(
                    Xc, bc, pic, gamma, W_down_q8, W_down_sc, W_inj, nullptr, nullptr,
                    inv_rms_buf, m_q8, m_sc, ioc, nullptr, T_cur, H, eps);
            } else {
                hc_dyn_fused_wb_rms_down_inj_prefill_bm32_kernel<DO_WRITEBACK, false, 1><<<dim3(n_t32, 1), 256, 0, stream>>>(
                    Xc, bc, pic, gamma, W_down_q8, W_down_sc, nullptr, nullptr, nullptr,
                    inv_rms_buf, m_q8, m_sc, nullptr, nullptr, T_cur, H, eps);
            }
        } else if (sk == 2) {
            if (has_inj) {
                hc_dyn_fused_wb_rms_down_inj_prefill_bm32_kernel<DO_WRITEBACK, true, 2><<<dim3(n_t32, 2), 256, 0, stream>>>(
                    Xc, bc, pic, gamma, W_down_q8, W_down_sc, W_inj, part_bf16, inj_part,
                    inv_rms_buf, m_q8, m_sc, ioc, sk_done_buf, T_cur, H, eps);
            } else {
                hc_dyn_fused_wb_rms_down_inj_prefill_bm32_kernel<DO_WRITEBACK, false, 2><<<dim3(n_t32, 2), 256, 0, stream>>>(
                    Xc, bc, pic, gamma, W_down_q8, W_down_sc, nullptr, part_bf16, nullptr,
                    inv_rms_buf, m_q8, m_sc, nullptr, sk_done_buf, T_cur, H, eps);
            }
        } else if (sk == 4) {
            if (has_inj) {
                hc_dyn_fused_wb_rms_down_inj_prefill_bm32_sk4_kernel<DO_WRITEBACK, true><<<dim3(n_t32, 4), 256, 0, stream>>>(
                    Xc, bc, pic, gamma, W_down_q8, W_down_sc, W_inj, part_bf16, inj_part,
                    inv_rms_buf, m_q8, m_sc, ioc, sk_done_buf, T_cur, H, eps);
            } else {
                hc_dyn_fused_wb_rms_down_inj_prefill_bm32_sk4_kernel<DO_WRITEBACK, false><<<dim3(n_t32, 4), 256, 0, stream>>>(
                    Xc, bc, pic, gamma, W_down_q8, W_down_sc, nullptr, part_bf16, nullptr,
                    inv_rms_buf, m_q8, m_sc, nullptr, sk_done_buf, T_cur, H, eps);
            }
        } else {
            auto launch_p1 = [&]<int SK_T>() {
                if (has_inj) {
                    hc_dyn_fused_wb_rms_down_inj_prefill_kernel<DO_WRITEBACK, true, SK_T><<<dim3(n_t64, SK_T), 512, 0, stream>>>(
                        Xc, bc, pic, gamma, W_down_q8, W_down_sc, W_inj, part_bf16, ss_part, inj_part,
                        inv_rms_buf, m_q8, m_sc, ioc, sk_done_buf, T_cur, H, eps);
                } else {
                    hc_dyn_fused_wb_rms_down_inj_prefill_kernel<DO_WRITEBACK, false, SK_T><<<dim3(n_t64, SK_T), 512, 0, stream>>>(
                        Xc, bc, pic, gamma, W_down_q8, W_down_sc, nullptr, part_bf16, ss_part, nullptr,
                        inv_rms_buf, m_q8, m_sc, nullptr, sk_done_buf, T_cur, H, eps);
                }
            };
            if (sk == 16) launch_p1.template operator()<16>();
            else          launch_p1.template operator()<8>();
        }
        hc_dyn_fused_up_mix_prefill_kernel<EMIT_FP16_ROT, EMIT_MXF4_1T><<<dim3(H >> 6, n_t64), 256, 0, stream>>>(
            m_q8, m_sc, W_up_q8, W_up_sc, Xc, inv_rms_buf, gamma, Yc, Yrc, Yq4, Ys1, T_cur, H, R);
    }
}

// Stage-2-only prefill helper (`T > 64`): pairs Base Stage 0+1 (`hc_wb_invrms_inj` + `hc_down_turnstile`)
// with Wave 4A L2-swizzled, bank-conflict-free `hc_dyn_fused_up_mix_prefill_kernel` (inline WHT-64 or MXF4)!
template <bool EMIT_FP16_ROT = false, bool EMIT_MXF4_1T = false>
inline void launch_hc_dyn_fused_up_mix_prefill(
    const int8_t* M_q8, const float* M_sc,
    const int8_t* W_up_q8, const float* W_up_sc,
    const __nv_bfloat16* X, const float* inv_rms, const float* gamma,
    __nv_bfloat16* Y_out, __half* Y_rot, uint32_t* Y_mxf4_q4, uint8_t* Y_mxf4_s1,
    int T, int H, int R, cudaStream_t stream = nullptr
) {
    if (T <= 0 || H <= 0 || R <= 0) return;
    const int n_t64 = (T + 63) / 64;
    hc_dyn_fused_up_mix_prefill_kernel<EMIT_FP16_ROT, EMIT_MXF4_1T><<<dim3(H >> 6, n_t64), 256, 0, stream>>>(
        M_q8, M_sc, W_up_q8, W_up_sc, X, inv_rms, gamma, Y_out, Y_rot, Y_mxf4_q4, Y_mxf4_s1, T, H, R);
}

// ============================================================================
// Wave 5A2 — Blackwell Native `mxf4nvf4` (`m16n8k64`, 2x TOPS, 1.78x Smaller!)
// Exact Dynamic HC (`80/80` Modules, `R = 256` 100% Intact!)
//
// Cuts Dynamic HC weights from 345 MB (INT8_ROW) -> 197 MB (NVFP4 E2M1 + UE4M3 g16 + FP32 s2)
// and doubles Tensor Core throughput (`mxf4nvf4.m16n8k64` vs `INT8 IMMA m16n8k32`).
//
// Three specialized regimes (ALL 0 register spills verified via `-Xptxas -v` on sm_120a,
// explicit 2-stage unrolled K-loops to guard against CUDA 13.2 `LDGSTS desc[UR1]` bug!):
//   - T == 1       : 2-launch high-MLP streaming NVFP4 GEMV (`260 CTAs x 128T` ->
//                    `128 CTAs x 128T` [MXF4/BF16] or `32 CTAs x 512T` [WHT-64]),
//                    native 1-cycle `cvt.rn.f16x2.e2m1x2`, 100% 128B coalesced `ldg_stream_u4`!
//   - 2 <= T <= 64 : 2-launch Blackwell native `mxf4nvf4.m16n8k64` TC decode (`136 CTAs x 128T` ->
//                    `128 CTAs x 128T` or `32 CTAs x 512T`), 4x upfront `ldg_stream_u4`,
//                    0-way bank-conflict `[36]`/`[20]` SMEM, `TWO_TERM` exact parity (`cos >= 0.99999`)!
//   - T > 64       : Prefill `mxf4nvf4.m16n8k64` (`BM=64, BN=256, BK=128, 2 CTAs/SM, <=47.6 KB SMEM`):
//                    - Fused Stage 0+1 (`hc_nvfp4_wb_rms_down_inj_prefill_kernel`)
//                    - Split Stage 1   (`hc_nvfp4_down_prefill_kernel`, pairs with `hc_wb_invrms_inj`)
//                    - Stage 2         (`hc_nvfp4_up_mix_prefill_kernel`, 0-way `g_h[4][64][72]`,
//                                       L2 CTA swizzle, inline WHT-64 + inline MXF4_1T)
//                    Supports BOTH `TWO_TERM = true` (`cos >= 0.99999` vs dequantized NVFP4, 0 extra accum regs!)
//                    and `TWO_TERM = false` (1-Term peak prefill throughput).
// ============================================================================

__device__ __forceinline__ uint32_t hc_nvfp4_quant_e2m1_nib_sw(float v, float& out_deq) {
    const uint32_t sign = signbit(v) ? 8u : 0u;
    const float av = fabsf(v);
    uint32_t mag;
    float dm;
    if (av <= 0.25f)      { mag = 0u; dm = 0.0f; }
    else if (av < 0.75f)  { mag = 1u; dm = 0.5f; }
    else if (av <= 1.25f) { mag = 2u; dm = 1.0f; }
    else if (av < 1.75f)  { mag = 3u; dm = 1.5f; }
    else if (av <= 2.50f) { mag = 4u; dm = 2.0f; }
    else if (av < 3.50f)  { mag = 5u; dm = 3.0f; }
    else if (av <= 5.00f) { mag = 6u; dm = 4.0f; }
    else                  { mag = 7u; dm = 6.0f; }
    out_deq = sign ? -dm : dm;
    return sign | mag;
}

__device__ __forceinline__ uint32_t hc_nvfp4_quant_e2m1x2_hw(
    float v0, float v1, float& out_deq0, float& out_deq1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    unsigned short packed_u16;
    unsigned int h2_bits;
    asm("{ .reg .b8 __hc5_e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __hc5_e2m1_b, %3, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __hc5_e2m1_b;            \n"
        "  mov.b16 %0, {__hc5_e2m1_b, 0};                  }\n"
        : "=h"(packed_u16), "=r"(h2_bits)
        : "f"(v0), "f"(v1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    out_deq0 = f2.x;
    out_deq1 = f2.y;
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    const uint32_t n0 = hc_nvfp4_quant_e2m1_nib_sw(v0, out_deq0);
    const uint32_t n1 = hc_nvfp4_quant_e2m1_nib_sw(v1, out_deq1);
    return n0 | (n1 << 4);
#endif
}

__device__ __forceinline__ uint32_t hc_nvfp4_quant_e2m1x2_nodeq(float v0, float v1) {
    return hc_static_quant_e2m1x2_nodeq(v0, v1);
}

__device__ __forceinline__ __half2 hc_nvfp4_decode_e2m1x2_h2(uint32_t byte8) {
    return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte8 & 0xFFu), __NV_E2M1));
}

__device__ __forceinline__ float hc_nvfp4_decode_ue4m3(uint8_t bits) {
    __nv_fp8_e4m3 f;
    f.__x = bits;
    return static_cast<float>(f);
}

__device__ __forceinline__ void hc_nvfp4_decode_e2m1x16_u32pair_to_h2(
    uint32_t lo, uint32_t hi, __half2 (&w)[8]
) {
    w[0] = hc_nvfp4_decode_e2m1x2_h2(lo);
    w[1] = hc_nvfp4_decode_e2m1x2_h2(lo >> 8);
    w[2] = hc_nvfp4_decode_e2m1x2_h2(lo >> 16);
    w[3] = hc_nvfp4_decode_e2m1x2_h2(lo >> 24);
    w[4] = hc_nvfp4_decode_e2m1x2_h2(hi);
    w[5] = hc_nvfp4_decode_e2m1x2_h2(hi >> 8);
    w[6] = hc_nvfp4_decode_e2m1x2_h2(hi >> 16);
    w[7] = hc_nvfp4_decode_e2m1x2_h2(hi >> 24);
}

__device__ __forceinline__ float hc_nvfp4_dot8_h2(const __half2 (&w)[8], const __half2 (&x)[8]) {
    __half2 acc = __hmul2(x[0], w[0]);
    acc = __hfma2(x[1], w[1], acc);
    acc = __hfma2(x[2], w[2], acc);
    acc = __hfma2(x[3], w[3], acc);
    acc = __hfma2(x[4], w[4], acc);
    acc = __hfma2(x[5], w[5], acc);
    acc = __hfma2(x[6], w[6], acc);
    acc = __hfma2(x[7], w[7], acc);
    const float2 hf = __half22float2(acc);
    return hf.x + hf.y;
}

__device__ __forceinline__ void hc_nvfp4_mma_m16n8k64(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sa,
    uint32_t sb
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(sa), "r"(sb)
    );
#else
    (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ void hc_nvfp4_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void hc_nvfp4_cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (pred) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else      *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void hc_nvfp4_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void hc_nvfp4_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Quantize 8 FP32 values (half of a g16 group; paired with lane ^ 1) to 1-Term or 2-Term NVFP4!
// Zero cross-thread shuffles for q4; only 1 shuffle for amax!
template <bool TWO_TERM>
__device__ __forceinline__ void hc_nvfp4_quant8_pair(
    const float (&v)[8],
    uint32_t& out_q4_hi, uint8_t& out_s1_hi,
    uint32_t& out_q4_lo, uint8_t& out_s1_lo
) {
    float ax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                     fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 2));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_hi(sc_raw);
    const float sc_hi  = static_cast<float>(fp8_hi);
    const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;
    out_s1_hi = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);

    if constexpr (TWO_TERM) {
        float d0, d1, d2, d3, d4, d5, d6, d7;
        const uint32_t b0 = hc_nvfp4_quant_e2m1x2_hw(v[0] * inv_hi, v[1] * inv_hi, d0, d1);
        const uint32_t b1 = hc_nvfp4_quant_e2m1x2_hw(v[2] * inv_hi, v[3] * inv_hi, d2, d3);
        const uint32_t b2 = hc_nvfp4_quant_e2m1x2_hw(v[4] * inv_hi, v[5] * inv_hi, d4, d5);
        const uint32_t b3 = hc_nvfp4_quant_e2m1x2_hw(v[6] * inv_hi, v[7] * inv_hi, d6, d7);
        out_q4_hi = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

        constexpr float kResScale = 16.0f;
        const float r0 = (v[0] - d0 * sc_hi) * kResScale;
        const float r1 = (v[1] - d1 * sc_hi) * kResScale;
        const float r2 = (v[2] - d2 * sc_hi) * kResScale;
        const float r3 = (v[3] - d3 * sc_hi) * kResScale;
        const float r4 = (v[4] - d4 * sc_hi) * kResScale;
        const float r5 = (v[5] - d5 * sc_hi) * kResScale;
        const float r6 = (v[6] - d6 * sc_hi) * kResScale;
        const float r7 = (v[7] - d7 * sc_hi) * kResScale;
        float ar = fmaxf(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))),
                         fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7))));
        ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 1, 2));

        const float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        const __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
        const float inv_lo = (ar > 0.0f) ? (1.0f / static_cast<float>(fp8_lo)) : 0.0f;
        out_s1_lo = (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);

        const uint32_t l0 = hc_nvfp4_quant_e2m1x2_nodeq(r0 * inv_lo, r1 * inv_lo);
        const uint32_t l1 = hc_nvfp4_quant_e2m1x2_nodeq(r2 * inv_lo, r3 * inv_lo);
        const uint32_t l2 = hc_nvfp4_quant_e2m1x2_nodeq(r4 * inv_lo, r5 * inv_lo);
        const uint32_t l3 = hc_nvfp4_quant_e2m1x2_nodeq(r6 * inv_lo, r7 * inv_lo);
        out_q4_lo = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);
    } else {
        const uint32_t b0 = hc_nvfp4_quant_e2m1x2_nodeq(v[0] * inv_hi, v[1] * inv_hi);
        const uint32_t b1 = hc_nvfp4_quant_e2m1x2_nodeq(v[2] * inv_hi, v[3] * inv_hi);
        const uint32_t b2 = hc_nvfp4_quant_e2m1x2_nodeq(v[4] * inv_hi, v[5] * inv_hi);
        const uint32_t b3 = hc_nvfp4_quant_e2m1x2_nodeq(v[6] * inv_hi, v[7] * inv_hi);
        out_q4_hi = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        out_q4_lo = 0u;
        out_s1_lo = 0u;
    }
}

// Pack 4 scale bytes held by even lanes (half==0) in an 8-lane span into one uint32_t at (lane & 7) == 0.
__device__ __forceinline__ uint32_t hc_nvfp4_pack4_scales_even(uint8_t sc_byte, int lane8) {
    uint32_t p = ((lane8 & 1) == 0) ? (static_cast<uint32_t>(sc_byte) << ((lane8 >> 1) * 8)) : 0u;
    p |= __shfl_xor_sync(0xffffffffu, p, 2, 8);
    p |= __shfl_xor_sync(0xffffffffu, p, 4, 8);
    return p;
}

// Mask-safe inline MXF4_1T g16 emitter (safe for partial-warp T=1 tid<8 AND non-mult-of-4 small-T!).
__device__ __forceinline__ void hc_nvfp4_emit_mxf4_g16_masked(
    __nv_bfloat162 y2,
    int lane8,
    size_t gid,
    uint32_t active_mask,
    bool do_write,
    uint32_t* __restrict__ X_mxf4_q4,
    uint8_t*  __restrict__ X_mxf4_s1
) {
    const float2 yf = __bfloat1622float2(y2);
    float ax = fmaxf(fabsf(yf.x), fabsf(yf.y));
    ax = fmaxf(ax, __shfl_xor_sync(active_mask, ax, 4, 8));
    ax = fmaxf(ax, __shfl_xor_sync(active_mask, ax, 2, 8));
    ax = fmaxf(ax, __shfl_xor_sync(active_mask, ax, 1, 8));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8(sc_raw);
    const float inv_sc = (ax > 0.0f) ? (1.0f / static_cast<float>(fp8)) : 0.0f;

    const uint32_t b_hi = hc_static_quant_e2m1x2_nodeq(yf.x * inv_sc, yf.y * inv_sc);
    uint32_t pack_hi = b_hi << ((lane8 & 3) * 8);
    pack_hi |= __shfl_xor_sync(active_mask, pack_hi, 2, 4);
    pack_hi |= __shfl_xor_sync(active_mask, pack_hi, 1, 4);
    const uint32_t pack_hi_other = __shfl_xor_sync(active_mask, pack_hi, 4, 8);
    if (lane8 == 0 && do_write) {
        *reinterpret_cast<uint2*>(X_mxf4_q4 + gid * 2) = make_uint2(pack_hi, pack_hi_other);
        X_mxf4_s1[gid] = (ax > 0.0f) ? fp8.__x : static_cast<uint8_t>(0);
    }
}

// ============================================================================
// REGIME 3 (NVFP4): T == 1 Single-Token Decode (2 Launches, 0 X_norm HBM, 0 Spills!)
//   Kernel D1: `hc_nvfp4_t1_rms_down_inj_kernel` (260 CTAs x 256T)
//     - 8 warps = 2 warps/stream -> ONLY 1 `ldg_stream_u4` + 1 `ldg_stream_u16` per thread!
//     - Zero ptxas load serialization, ~64 regs, 4+ CTAs/SM, 1 DRAM RTT!
//   Kernel D2B (`!EMIT_FP16_ROT`): `hc_nvfp4_t1_up_mix_wb_128cta_kernel` (128 CTAs x 256T)
//     - M_down staged in 512 B SMEM (`sh_m[128]`), ONLY 2 `ldg_stream_u4` per thread -> 2x MLP!
//     - Coalesced 32B `X` load/writeback + inline MXF4_1T!
//   Kernel D2A (`EMIT_FP16_ROT`) : `hc_nvfp4_t1_up_mix_wb_h64_kernel` (32 CTAs x 512T)
//     - M_down staged in 512 B SMEM (`sh_m[128]`) + coalesced 128B `X` writeback + WHT-64!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_INJ>
__global__ __launch_bounds__(256, 4)
void hc_nvfp4_t1_rms_down_inj_kernel(
    const __nv_bfloat16* __restrict__ X,           // [1, 4*H] BF16 (READ-ONLY)
    const __nv_bfloat16* __restrict__ block_out,   // [1, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,    // [1, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,       // [4*H]    FP32
    const uint32_t*      __restrict__ W_down_q4,   // [R, 4*H/8] E2M1
    const uint8_t*       __restrict__ W_down_s1,   // [R, 4*H/16] UE4M3
    const float*         __restrict__ W_down_s2,   // [1]      FP32 (nullable -> 1.0f)
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 4*H] BF16 (unused if !HAS_INJ)
    __nv_bfloat16*       __restrict__ M_down,      // [1, R]   BF16
    float*               __restrict__ Inj_out,     // [1, 4]   FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out, // [1, 4]   FP32 (written by row == 0)
    int H, int R, float eps = 1e-6f
) {
    const int row    = static_cast<int>(blockIdx.x);
    const bool is_inj = (row >= R);
    if (is_inj && !HAS_INJ) return;
    const int r    = is_inj ? (row - R) : row;
    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 warps/stream -> 64 threads/stream!)
    const int warp = tid >> 5;    // 0..7
    const int s    = warp >> 1;   // 0..3 -> stream
    const int wh   = warp & 1;    // 0..1 -> half of stream
    const int lane = tid & 31;
    const int lt64 = (wh << 5) | lane; // 0..63 within stream
    const int H4   = 4 * H;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float ws = 0.0f;
    if constexpr (DO_WRITEBACK) {
        ws = 2.0f / (1.0f + __expf(-__ldg(prev_inj + s)));
    }

    float ss = 0.0f;
    float dot = 0.0f;

    if (H == 2048) {
        const int base_s = s * 2048;
        const int ch0    = lt64 * 32; // 0, 32, ..., 2016 (64 threads x 32 elems = 2048!)
        if (is_inj) {
            const __nv_bfloat16* wr = W_inj + static_cast<size_t>(r) * 8192 + base_s + ch0;
            const uint4 w0 = ldg_stream_u4(reinterpret_cast<const uint4*>(wr),      l2_pol);
            const uint4 w1 = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + 8),  l2_pol);
            const uint4 w2 = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + 16), l2_pol);
            const uint4 w3 = ldg_stream_u4(reinterpret_cast<const uint4*>(wr + 24), l2_pol);
            auto proc8 = [&](int off, const uint4& wr8) {
                const uint4 xr = __ldg(reinterpret_cast<const uint4*>(X + base_s + ch0 + off));
                uint4 br = make_uint4(0, 0, 0, 0);
                if constexpr (DO_WRITEBACK) {
                    br = __ldg(reinterpret_cast<const uint4*>(block_out + ch0 + off));
                }
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xr);
                const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&br);
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wr8);
                const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + ch0 + off));
                const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + ch0 + off + 4));
                const float ga[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 xf = __bfloat1622float2(xv[p]);
                    if constexpr (DO_WRITEBACK) {
                        const float2 bf = __bfloat1622float2(bv[p]);
                        xf = __bfloat1622float2(__floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y)));
                    }
                    ss = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss));
                    const float2 wf = __bfloat1622float2(wv[p]);
                    dot = fmaf(xf.x * ga[p * 2 + 0], wf.x, fmaf(xf.y * ga[p * 2 + 1], wf.y, dot));
                }
            };
            proc8(0,  w0);
            proc8(8,  w1);
            proc8(16, w2);
            proc8(24, w3);
        } else {
            // ONLY 1 uint4 W_down_q4 + 1 uint16 W_down_s1 per thread -> 100% 1 DRAM RTT, 0 serialization!
            const size_t row_q4 = static_cast<size_t>(r) * 1024 + static_cast<size_t>(s) * 256;
            const size_t row_s1 = static_cast<size_t>(r) * 512  + static_cast<size_t>(s) * 128;
            const uint4    wq  = ldg_stream_u4(reinterpret_cast<const uint4*>(W_down_q4 + row_q4 + lt64 * 4),       l2_pol);
            const uint16_t wsc = ldg_stream_u16(reinterpret_cast<const uint16_t*>(W_down_s1 + row_s1 + lt64 * 2),   l2_pol);

            auto proc_g16 = [&](int c_off, uint32_t q_lo, uint32_t q_hi, uint8_t s_byte) {
                const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X + base_s + c_off));
                const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(X + base_s + c_off + 8));
                uint4 b0 = make_uint4(0, 0, 0, 0), b1 = make_uint4(0, 0, 0, 0);
                if constexpr (DO_WRITEBACK) {
                    b0 = __ldg(reinterpret_cast<const uint4*>(block_out + c_off));
                    b1 = __ldg(reinterpret_cast<const uint4*>(block_out + c_off + 8));
                }
                const auto* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const auto* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                const auto* bv0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
                const auto* bv1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
                const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + c_off));
                const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + c_off + 4));
                const float4 g2 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + c_off + 8));
                const float4 g3 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + c_off + 12));
                __half2 xh[8], wh[8];
                auto cvt_pair = [&](__nv_bfloat162 xv_i, __nv_bfloat162 bv_i, float gx, float gy) -> __half2 {
                    float2 xf = __bfloat1622float2(xv_i);
                    if constexpr (DO_WRITEBACK) {
                        const float2 bf = __bfloat1622float2(bv_i);
                        xf = __bfloat1622float2(__floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y)));
                    }
                    ss = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss));
                    return __floats2half2_rn(xf.x * gx, xf.y * gy);
                };
                xh[0] = cvt_pair(xv0[0], bv0[0], g0.x, g0.y);
                xh[1] = cvt_pair(xv0[1], bv0[1], g0.z, g0.w);
                xh[2] = cvt_pair(xv0[2], bv0[2], g1.x, g1.y);
                xh[3] = cvt_pair(xv0[3], bv0[3], g1.z, g1.w);
                xh[4] = cvt_pair(xv1[0], bv1[0], g2.x, g2.y);
                xh[5] = cvt_pair(xv1[1], bv1[1], g2.z, g2.w);
                xh[6] = cvt_pair(xv1[2], bv1[2], g3.x, g3.y);
                xh[7] = cvt_pair(xv1[3], bv1[3], g3.z, g3.w);
                hc_nvfp4_decode_e2m1x16_u32pair_to_h2(q_lo, q_hi, wh);
                dot = fmaf(hc_nvfp4_dot8_h2(wh, xh), hc_nvfp4_decode_ue4m3(s_byte), dot);
            };
            proc_g16(ch0,      wq.x, wq.y, static_cast<uint8_t>(wsc & 0xFFu));
            proc_g16(ch0 + 16, wq.z, wq.w, static_cast<uint8_t>(wsc >> 8));
        }
    } else {
        const int base_s    = s * H;
        const int n_g16_s   = H >> 4;
        const int n_g16_tot = H4 >> 4;
        for (int g = lt64; g < n_g16_s; g += 64) {
            const int ch0 = g * 16;
            const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X + base_s + ch0));
            const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(X + base_s + ch0 + 8));
            uint4 b0 = make_uint4(0, 0, 0, 0), b1 = make_uint4(0, 0, 0, 0);
            if constexpr (DO_WRITEBACK) {
                b0 = __ldg(reinterpret_cast<const uint4*>(block_out + ch0));
                b1 = __ldg(reinterpret_cast<const uint4*>(block_out + ch0 + 8));
            }
            const auto* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const auto* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            const auto* bv0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
            const auto* bv1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + ch0));
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + ch0 + 4));
            const float4 g2 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + ch0 + 8));
            const float4 g3 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + ch0 + 12));
            const float ga[16] = {
                g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w,
                g2.x, g2.y, g2.z, g2.w, g3.x, g3.y, g3.z, g3.w
            };
            float xu[16];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv0[p]);
                if constexpr (DO_WRITEBACK) {
                    const float2 bf = __bfloat1622float2(bv0[p]);
                    xf = __bfloat1622float2(__floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y)));
                }
                ss = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss));
                xu[p * 2 + 0] = xf.x * ga[p * 2 + 0];
                xu[p * 2 + 1] = xf.y * ga[p * 2 + 1];
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv1[p]);
                if constexpr (DO_WRITEBACK) {
                    const float2 bf = __bfloat1622float2(bv1[p]);
                    xf = __bfloat1622float2(__floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y)));
                }
                ss = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss));
                xu[8 + p * 2 + 0] = xf.x * ga[8 + p * 2 + 0];
                xu[8 + p * 2 + 1] = xf.y * ga[8 + p * 2 + 1];
            }
            if (is_inj) {
                const uint4 w0 = ldg_stream_u4(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(r) * H4 + base_s + ch0),     l2_pol);
                const uint4 w1 = ldg_stream_u4(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(r) * H4 + base_s + ch0 + 8), l2_pol);
                const auto* wv0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
                const auto* wv1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 wf = __bfloat1622float2(wv0[p]);
                    dot = fmaf(xu[p * 2 + 0], wf.x, fmaf(xu[p * 2 + 1], wf.y, dot));
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 wf = __bfloat1622float2(wv1[p]);
                    dot = fmaf(xu[8 + p * 2 + 0], wf.x, fmaf(xu[8 + p * 2 + 1], wf.y, dot));
                }
            } else {
                const size_t gid = static_cast<size_t>(r) * n_g16_tot + static_cast<size_t>(s) * n_g16_s + g;
                const uint2 q2 = ldg_stream_u2(reinterpret_cast<const uint2*>(W_down_q4 + gid * 2), l2_pol);
                const uint8_t sb = ldg_stream_u8(W_down_s1 + gid, l2_pol);
                __half2 xh[8], wh[8];
                #pragma unroll
                for (int p = 0; p < 8; ++p) xh[p] = __floats2half2_rn(xu[p * 2 + 0], xu[p * 2 + 1]);
                hc_nvfp4_decode_e2m1x16_u32pair_to_h2(q2.x, q2.y, wh);
                dot = fmaf(hc_nvfp4_dot8_h2(wh, xh), hc_nvfp4_decode_ue4m3(sb), dot);
            }
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss  += __shfl_down_sync(0xffffffffu, ss,  o);
        dot += __shfl_down_sync(0xffffffffu, dot, o);
    }

    __shared__ float sh_ss[8];
    __shared__ float sh_dot[8];
    if (lane == 0) {
        sh_ss[warp]  = ss;
        sh_dot[warp] = dot;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float ir = rsqrtf((sh_ss[st * 2] + sh_ss[st * 2 + 1]) / static_cast<float>(H) + eps);
            if (row == 0 && inv_rms_out != nullptr) inv_rms_out[st] = ir;
            total = fmaf(sh_dot[st * 2] + sh_dot[st * 2 + 1], ir, total);
        }
        if (is_inj) {
            Inj_out[r] = total * 0.25f;
        } else {
            const float s2 = (W_down_s2 != nullptr) ? __ldg(W_down_s2) : 1.0f;
            const float scaled = total * s2 * 0.25f;
            M_down[r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
        }
    }
}

// Kernel D2B (128-CTA x 256T High-Occupancy T=1 Up+Mix+WB+MXF4 when !EMIT_FP16_ROT):
//   - 8 warps = 4 streams x 2 row-halves (only 2 `ldg_stream_u4` + 2 `ldg_stream_u16` per thread!)
//   - M_down staged in 512B SMEM (`sh_m[128]`), coalesced 32B `X` WB, ~52 regs, 1 DRAM RTT!
template <bool DO_WRITEBACK, bool EMIT_MXF4_1T>
__global__ __launch_bounds__(256, 4)
void hc_nvfp4_t1_up_mix_wb_128cta_kernel(
    __nv_bfloat16*       __restrict__ X,          // [1, 4*H] BF16 (updated in-place if DO_WRITEBACK!)
    const __nv_bfloat16* __restrict__ block_out,  // [1, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,   // [1, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ inv_rms,    // [1, 4]   FP32
    const float*         __restrict__ gamma,      // [4*H]    FP32
    const __nv_bfloat16* __restrict__ M_down,     // [1, R]   BF16
    const uint32_t*      __restrict__ W_up_q4,    // [4*H, R/8] E2M1
    const uint8_t*       __restrict__ W_up_s1,    // [4*H, R/16] UE4M3
    const float*         __restrict__ W_up_s2,    // [1]      FP32 (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_out,      // [1, H]   BF16
    uint32_t*            __restrict__ Y_mxf4_q4,  // [1, H/8] E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             __restrict__ Y_mxf4_s1,  // [1, H/16] UE4M3 (used if EMIT_MXF4_1T)
    int H, int R
) {
    const int i_base = static_cast<int>(blockIdx.x) * 16;
    if (i_base >= H) return;

    const int tid   = threadIdx.x; // 256 threads = 8 warps = 4 streams x 2 row-halves
    const int warp  = tid >> 5;    // 0..7
    const int s     = warp >> 1;   // 0..3 -> stream
    const int rh    = warp & 1;    // 0..1 -> 8 rows each (0..7 or 8..15)
    const int lane  = tid & 31;
    const int r_sub = lane >> 3;   // 0..3 -> 4 rows/pass x 2 passes = 8 rows
    const int hl    = lane & 7;    // 0..7 -> 2 g16 groups = 32 elems = 16B q4 + 2B s1!
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ __half2 sh_m[128];  // 512 B (R==256)
    __shared__ float   sh_g[4][16]; // 256 B (raw logits -> coalesced X WB!)
    __shared__ float   sh_y[4][16]; // 256 B

    const int row_base = s * H + i_base + rh * 8;
    if (R == 256) {
        // Issue BOTH uint4 W_up_q4 + BOTH uint16 W_up_s1 upfront BEFORE loading sh_m -> 2x MLP, 1 DRAM RTT!
        const int r0 = row_base + r_sub;
        const int r1 = row_base + 4 + r_sub;
        const uint4    wq0  = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(r0) * 32 + hl * 4), l2_pol);
        const uint4    wq1  = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(r1) * 32 + hl * 4), l2_pol);
        const uint16_t wsc0 = ldg_stream_u16(reinterpret_cast<const uint16_t*>(W_up_s1 + static_cast<size_t>(r0) * 16 + hl * 2), l2_pol);
        const uint16_t wsc1 = ldg_stream_u16(reinterpret_cast<const uint16_t*>(W_up_s1 + static_cast<size_t>(r1) * 16 + hl * 2), l2_pol);

        if (tid < 128) {
            const __nv_bfloat162 mb = __ldg(reinterpret_cast<const __nv_bfloat162*>(M_down + tid * 2));
            sh_m[tid] = __float22half2_rn(__bfloat1622float2(mb));
        }
        __syncthreads();

        __half2 mh0[8], mh1[8];
        const int m_off = hl * 16;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            mh0[q] = sh_m[m_off + q];
            mh1[q] = sh_m[m_off + 8 + q];
        }

        auto eval_row = [&](int ch, const uint4& wq, uint16_t wsc) {
            __half2 wh[8];
            hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq.x, wq.y, wh);
            float acc = hc_nvfp4_dot8_h2(wh, mh0) * hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc & 0xFFu));
            hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq.z, wq.w, wh);
            acc = fmaf(hc_nvfp4_dot8_h2(wh, mh1), hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc >> 8)), acc);
            acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
            acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
            acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);
            if (hl == 0) sh_g[s][ch] = acc;
        };
        eval_row(rh * 8 + r_sub,     wq0, wsc0);
        eval_row(rh * 8 + 4 + r_sub, wq1, wsc1);
    } else {
        const int r_u32 = R >> 3;
        const int r_g16 = R >> 4;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int ch = rh * 8 + p * 4 + r_sub;
            const int r  = s * H + i_base + ch;
            float acc = 0.0f;
            for (int k0 = hl * 32; k0 < R; k0 += 256) {
                const uint4 wq = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(r) * r_u32 + (k0 >> 3)), l2_pol);
                const uint16_t wsc = ldg_stream_u16(reinterpret_cast<const uint16_t*>(W_up_s1 + static_cast<size_t>(r) * r_g16 + (k0 >> 4)), l2_pol);
                __half2 mh[8], wh[8];
                auto load_m = [&](int ko) {
                    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(M_down + ko));
                    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(M_down + ko + 8));
                    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
                    mh[0] = __float22half2_rn(__bfloat1622float2(b0[0])); mh[1] = __float22half2_rn(__bfloat1622float2(b0[1]));
                    mh[2] = __float22half2_rn(__bfloat1622float2(b0[2])); mh[3] = __float22half2_rn(__bfloat1622float2(b0[3]));
                    mh[4] = __float22half2_rn(__bfloat1622float2(b1[0])); mh[5] = __float22half2_rn(__bfloat1622float2(b1[1]));
                    mh[6] = __float22half2_rn(__bfloat1622float2(b1[2])); mh[7] = __float22half2_rn(__bfloat1622float2(b1[3]));
                };
                load_m(k0);
                hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq.x, wq.y, wh);
                acc = fmaf(hc_nvfp4_dot8_h2(wh, mh), hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc & 0xFFu)), acc);
                load_m(k0 + 16);
                hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq.z, wq.w, wh);
                acc = fmaf(hc_nvfp4_dot8_h2(wh, mh), hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc >> 8)), acc);
            }
            acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
            acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
            acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);
            if (hl == 0) sh_g[s][ch] = acc;
        }
    }
    __syncthreads();

    // Coalesced 32B X load + optional WB + coalesced 32B X store (64 threads = 4 streams x 16 ch!)
    if (tid < 64) {
        const int st = tid >> 4;
        const int ch = tid & 15;
        const int r  = st * H + i_base + ch;
        const float ir = __ldg(inv_rms + st);
        const float s2 = (W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f;
        float xv = __bfloat162float(X[r]);
        if constexpr (DO_WRITEBACK) {
            const float ws = 2.0f / (1.0f + __expf(-__ldg(prev_inj + st)));
            const float bv = __bfloat162float(__ldg(block_out + i_base + ch));
            const __nv_bfloat16 nx = __float2bfloat16(fmaf(bv, ws, xv));
            X[r] = nx;
            xv = __bfloat162float(nx);
        }
        sh_y[st][ch] = (xv * ir * __ldg(gamma + r)) / (1.0f + __expf(-(sh_g[st][ch] * s2)));
    }
    __syncthreads();

    if (tid < 8) {
        const int c0 = tid * 2;
        const float a = (sh_y[0][c0]     + sh_y[1][c0]     + sh_y[2][c0]     + sh_y[3][c0])     * 0.25f;
        const float b = (sh_y[0][c0 + 1] + sh_y[1][c0 + 1] + sh_y[2][c0 + 1] + sh_y[3][c0 + 1]) * 0.25f;
        const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
        if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + i_base + c0) = y2;
        if constexpr (EMIT_MXF4_1T) {
            if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                hc_nvfp4_emit_mxf4_g16_masked(y2, tid, static_cast<size_t>(blockIdx.x), 0x000000FFu, true, Y_mxf4_q4, Y_mxf4_s1);
            }
        }
    }
}

// Kernel D2A (H64 WHT-64 T=1 Up+Mix+WB): `H / 64 = 32` CTAs x `512` threads (16 warps = 4 ch-tiles x 4 streams)
template <bool DO_WRITEBACK, bool EMIT_FP16_ROT, bool EMIT_MXF4_1T>
__global__ __launch_bounds__(512, 2)
void hc_nvfp4_t1_up_mix_wb_h64_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float*         __restrict__ prev_inj,
    const float*         __restrict__ inv_rms,
    const float*         __restrict__ gamma,
    const __nv_bfloat16* __restrict__ M_down,
    const uint32_t*      __restrict__ W_up_q4,
    const uint8_t*       __restrict__ W_up_s1,
    const float*         __restrict__ W_up_s2,
    __nv_bfloat16*       __restrict__ Y_out,
    __half*              __restrict__ Y_rot,
    uint32_t*            __restrict__ Y_mxf4_q4,
    uint8_t*             __restrict__ Y_mxf4_s1,
    int H, int R
) {
    const int i_base = static_cast<int>(blockIdx.x) * 64;
    if (i_base >= H) return;

    const int tid   = threadIdx.x; // 512 threads = 16 warps
    const int warp  = tid >> 5;
    const int cn    = warp >> 2;   // 0..3 -> 16-ch block
    const int s     = warp & 3;    // 0..3 -> stream
    const int lane  = tid & 31;
    const int r_sub = lane >> 3;   // 0..3
    const int hl    = lane & 7;    // 0..7
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ __half2 sh_m[128];   // 512 B
    __shared__ float   sh_g[4][64]; // 1024 B
    __shared__ float   sh_y[4][64]; // 1024 B

    const int row_base = s * H + i_base + cn * 16;

    if (R == 256) {
        uint4    wq[4];
        uint16_t wsc[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = row_base + p * 4 + r_sub;
            wq[p]  = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(r) * 32 + hl * 4), l2_pol);
            wsc[p] = ldg_stream_u16(reinterpret_cast<const uint16_t*>(W_up_s1 + static_cast<size_t>(r) * 16 + hl * 2), l2_pol);
        }
        if (tid < 128) {
            const __nv_bfloat162 mb = __ldg(reinterpret_cast<const __nv_bfloat162*>(M_down + tid * 2));
            sh_m[tid] = __float22half2_rn(__bfloat1622float2(mb));
        }
        __syncthreads();

        __half2 mh0[8], mh1[8];
        const int m_off = hl * 16;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            mh0[q] = sh_m[m_off + q];
            mh1[q] = sh_m[m_off + 8 + q];
        }

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __half2 wh[8];
            hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq[p].x, wq[p].y, wh);
            float acc = hc_nvfp4_dot8_h2(wh, mh0) * hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc[p] & 0xFFu));
            hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq[p].z, wq[p].w, wh);
            acc = fmaf(hc_nvfp4_dot8_h2(wh, mh1), hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc[p] >> 8)), acc);

            acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
            acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
            acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);

            if (hl == 0) sh_g[s][cn * 16 + p * 4 + r_sub] = acc;
        }
    } else {
        const int r_u32 = R >> 3;
        const int r_g16 = R >> 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int ch = cn * 16 + p * 4 + r_sub;
            const int r  = s * H + i_base + ch;
            float acc = 0.0f;
            for (int k0 = hl * 32; k0 < R; k0 += 256) {
                const uint4 wq = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(r) * r_u32 + (k0 >> 3)), l2_pol);
                const uint16_t wsc = ldg_stream_u16(reinterpret_cast<const uint16_t*>(W_up_s1 + static_cast<size_t>(r) * r_g16 + (k0 >> 4)), l2_pol);
                __half2 mh[8], wh[8];
                auto load_m = [&](int ko) {
                    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(M_down + ko));
                    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(M_down + ko + 8));
                    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
                    mh[0] = __float22half2_rn(__bfloat1622float2(b0[0])); mh[1] = __float22half2_rn(__bfloat1622float2(b0[1]));
                    mh[2] = __float22half2_rn(__bfloat1622float2(b0[2])); mh[3] = __float22half2_rn(__bfloat1622float2(b0[3]));
                    mh[4] = __float22half2_rn(__bfloat1622float2(b1[0])); mh[5] = __float22half2_rn(__bfloat1622float2(b1[1]));
                    mh[6] = __float22half2_rn(__bfloat1622float2(b1[2])); mh[7] = __float22half2_rn(__bfloat1622float2(b1[3]));
                };
                load_m(k0);
                hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq.x, wq.y, wh);
                acc = fmaf(hc_nvfp4_dot8_h2(wh, mh), hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc & 0xFFu)), acc);
                load_m(k0 + 16);
                hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq.z, wq.w, wh);
                acc = fmaf(hc_nvfp4_dot8_h2(wh, mh), hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc >> 8)), acc);
            }
            acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
            acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
            acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);
            if (hl == 0) sh_g[s][ch] = acc;
        }
    }
    __syncthreads();

    // Coalesced 128B X load + optional WB + coalesced 128B X store (256 threads = 4 streams x 64 ch!)
    if (tid < 256) {
        const int st = tid >> 6;
        const int ch = tid & 63;
        const int r  = st * H + i_base + ch;
        const float ir = __ldg(inv_rms + st);
        const float s2 = (W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f;
        float xv = __bfloat162float(X[r]);
        if constexpr (DO_WRITEBACK) {
            const float ws = 2.0f / (1.0f + __expf(-__ldg(prev_inj + st)));
            const float bv = __bfloat162float(__ldg(block_out + i_base + ch));
            const __nv_bfloat16 nx = __float2bfloat16(fmaf(bv, ws, xv));
            X[r] = nx;
            xv = __bfloat162float(nx);
        }
        sh_y[st][ch] = (xv * ir * __ldg(gamma + r)) / (1.0f + __expf(-(sh_g[st][ch] * s2)));
    }
    __syncthreads();

    if (tid < 32) {
        const int c0 = tid * 2;
        const float a = (sh_y[0][c0]     + sh_y[1][c0]     + sh_y[2][c0]     + sh_y[3][c0])     * 0.25f;
        const float b = (sh_y[0][c0 + 1] + sh_y[1][c0 + 1] + sh_y[2][c0 + 1] + sh_y[3][c0 + 1]) * 0.25f;
        const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
        if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + i_base + c0) = y2;
        if constexpr (EMIT_FP16_ROT) {
            if (Y_rot != nullptr) {
                float ra = a, rb = b;
                hc_dyn_wht64_warp(ra, rb, tid);
                *reinterpret_cast<__half2*>(Y_rot + i_base + c0) = __floats2half2_rn(ra, rb);
            }
        }
        if constexpr (EMIT_MXF4_1T) {
            if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                const size_t gid = static_cast<size_t>(blockIdx.x) * 4 + (tid >> 3);
                hc_dyn_emit_mxf4_g16_lane8(y2, tid & 7, gid, Y_mxf4_q4, Y_mxf4_s1);
            }
        }
    }
}

// ============================================================================
// REGIME 2 (NVFP4): Small-T Batched Decode (`T = 2..32`; `T = 33..64` runs 2x <=32 chunks)
//   Kernel S1: `hc_nvfp4_small_t_rms_down_inj_kernel<DO_WB, HAS_INJ, T_MAX, TWO_TERM>`
//     - Grid: `dim3(R/16 + (HAS_INJ ? 1 : 0), 8)` = 136 CTAs x 128T (4 warps, 4 CTAs/SM, 0 spills!)
//     - 4x upfront `ldg_stream_u4` for W_down (1 DRAM RTT for full K=1024, ZERO cp.async!)
//     - Native `mxf4nvf4.m16n8k64` TC + 0-way bank-conflict `[36]` SMEM + BF16 TC `W_inj`!
//     - Self-resetting SK=8 turnstile -> exact `inv_rms[T, 4]`, `M_down[T, R]`, `Inj_out[T, 4]`!
// ============================================================================
template <bool DO_WRITEBACK, bool HAS_INJ, int T_MAX, bool TWO_TERM = true>
__global__ __launch_bounds__(128, (T_MAX <= 16 ? 4 : 2))
void hc_nvfp4_small_t_rms_down_inj_kernel(
    const __nv_bfloat16* __restrict__ X,           // [T, 4*H] BF16 (READ-ONLY!)
    const __nv_bfloat16* __restrict__ block_out,   // [T, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,    // [T, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,       // [4*H]    FP32
    const uint32_t*      __restrict__ W_down_q4,   // [R, 4*H/8] E2M1
    const uint8_t*       __restrict__ W_down_s1,   // [R, 4*H/16] UE4M3
    const float*         __restrict__ W_down_s2,   // [1]      FP32 (nullable -> 1.0f)
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 4*H] BF16 (unused if !HAS_INJ)
    float*               __restrict__ partial,     // [8, R_tot, T_MAX] FP32
    float*               __restrict__ ss_part,     // [R/16 + 1, 8, T_MAX] FP32
    __nv_bfloat16*       __restrict__ M_down,      // [T, R]   BF16
    float*               __restrict__ Inj_out,     // [T, 4]   FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out, // [T, 4]   FP32 (written by bx == 0)
    uint32_t*            __restrict__ sk_done,     // [R/16 + 1] self-resetting turnstile
    int H, int R, int R_tot, int T, float eps = 1e-6f
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int SK        = 8;
    constexpr int N_TILES   = T_MAX / 8;  // 1, 2, or 4
    constexpr int PASSES_4W = T_MAX / 4;  // 2, 4, or 8 (4 warps = 4 tokens/pass)
    constexpr int TK_MASK   = T_MAX - 1;
    constexpr int RR_SH     = (T_MAX == 32) ? 5 : ((T_MAX == 16) ? 4 : 3);

    const int bx   = static_cast<int>(blockIdx.x);
    const int sk   = static_cast<int>(blockIdx.y); // 0..7 -> stream st_s = sk >> 1
    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int tl   = lane & 3;    // 0..3

    const int H4        = 4 * H;
    const int st_s      = sk >> 1;
    const int k_per_cta = H4 / SK; // 1024 for H=2048
    const int k_beg     = sk * k_per_cta;
    const int k_end     = k_beg + k_per_cta;
    const int stream_k0 = st_s * H;

    float ws_tok[PASSES_4W];
    #pragma unroll
    for (int pt = 0; pt < PASSES_4W; ++pt) {
        const int tk = warp + pt * 4;
        if constexpr (DO_WRITEBACK) {
            ws_tok[pt] = (tk < T)
                ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st_s))))
                : 0.0f;
        } else {
            ws_tok[pt] = 0.0f;
        }
    }

    constexpr int M_TILES_INJ = (T_MAX == 32) ? 2 : 1;
    constexpr int XB_ROWS_INJ = M_TILES_INJ * 16;
    union ShSmallTNvfp4Down {
        struct {
            alignas(16) __nv_bfloat16 xb[XB_ROWS_INJ][256]; // 8 KB (T<=16) or 16 KB (T=32)
            alignas(16) __nv_bfloat16 wi[8][256];           // 4 KB
        } inj_k;
        alignas(16) float inj_sm[4][T_MAX][4];              // <= 2 KB
        struct {
            alignas(16) uint32_t w[16][36];                 //  2,304 B (0-way bank conflict!)
            alignas(16) uint32_t sw[16][4];                 //    256 B
            alignas(16) uint32_t x_hi[T_MAX][36];           //  <= 4,608 B
            alignas(16) uint32_t sx_hi[T_MAX][4];           //  <=   512 B
            alignas(16) uint32_t x_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 36 : 1];
            alignas(16) uint32_t sx_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 4 : 1];
        } k;
        alignas(16) float sm[4][16][T_MAX];                 // <= 8,192 B
    };
    __shared__ alignas(16) ShSmallTNvfp4Down sh;
    __shared__ float sh_ir[T_MAX][4];
    __shared__ int sh_is_last;

    // ---- Optional final bx == R/16: Native BF16 TC `W_inj` (4 warps split K=256 into 64 each!) ----
    if (bx * 16 >= R) {
        if constexpr (!HAS_INJ) {
            return;
        } else {
        float acc[M_TILES_INJ][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES_INJ; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
        float ss_tok[PASSES_4W];
        #pragma unroll
        for (int pt = 0; pt < PASSES_4W; ++pt) ss_tok[pt] = 0.0f;

        for (int k0 = k_beg; k0 < k_end; k0 += 256) {
            const int wr = tid >> 5;       // 0..3
            const int wc = (tid & 31) * 8; // 0..248
            *reinterpret_cast<uint4*>(&sh.inj_k.wi[wr][wc]) =
                __ldg(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(wr) * H4 + k0 + wc));
            *reinterpret_cast<uint4*>(&sh.inj_k.wi[wr + 4][wc]) = make_uint4(0u, 0u, 0u, 0u);

            const int x_col  = lane * 8;
            const int bo_col = (k0 - stream_k0) + x_col;
            const float4 g0  = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_col));
            const float4 g1  = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_col + 4));

            #pragma unroll
            for (int pt = 0; pt < PASSES_4W; ++pt) {
                const int tk = warp + pt * 4;
                if (tk < T) {
                    const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * H4 + k0 + x_col));
                    const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                    uint4 braw = make_uint4(0, 0, 0, 0);
                    if constexpr (DO_WRITEBACK) {
                        braw = __ldg(reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(tk) * H + bo_col));
                    }
                    const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw);
                    float f[8];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 xf = __bfloat1622float2(xv[p]);
                        if constexpr (DO_WRITEBACK) {
                            const float2 bf = __bfloat1622float2(bv[p]);
                            xf = __bfloat1622float2(__floats2bfloat162_rn(
                                fmaf(bf.x, ws_tok[pt], xf.x), fmaf(bf.y, ws_tok[pt], xf.y)));
                        }
                        ss_tok[pt] = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss_tok[pt]));
                        f[p * 2 + 0] = xf.x;
                        f[p * 2 + 1] = xf.y;
                    }
                    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh.inj_k.xb[tk][x_col]);
                    dst[0] = __floats2bfloat162_rn(f[0] * g0.x, f[1] * g0.y);
                    dst[1] = __floats2bfloat162_rn(f[2] * g0.z, f[3] * g0.w);
                    dst[2] = __floats2bfloat162_rn(f[4] * g1.x, f[5] * g1.y);
                    dst[3] = __floats2bfloat162_rn(f[6] * g1.z, f[7] * g1.w);
                } else {
                    *reinterpret_cast<uint4*>(&sh.inj_k.xb[tk][x_col]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if constexpr (T_MAX == 8) {
                *reinterpret_cast<uint4*>(&sh.inj_k.xb[8 + warp][x_col]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh.inj_k.xb[12 + warp][x_col]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const int wk = warp * 64;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const int kc = wk + ks;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.wi[g][kc + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.wi[g][kc + 8 + tl * 2]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES_INJ; ++mt) {
                    const int mr0 = mt * 16 + g;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xb[mr0][kc + tl * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xb[mr0 + 8][kc + tl * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xb[mr0][kc + 8 + tl * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.inj_k.xb[mr0 + 8][kc + 8 + tl * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int pt = 0; pt < PASSES_4W; ++pt) {
            float ss = ss_tok[pt];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            const int tk = warp + pt * 4;
            if (lane == 0 && tk < T) {
                ss_part[(static_cast<size_t>(bx) * SK + sk) * T_MAX + tk] = ss;
            }
        }

        if (tl < 2) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES_INJ; ++mt) {
                const int tk0 = mt * 16 + g;
                const int tk1 = tk0 + 8;
                if (tk0 < T_MAX) {
                    sh.inj_sm[warp][tk0][tl * 2 + 0] = acc[mt][0];
                    sh.inj_sm[warp][tk0][tl * 2 + 1] = acc[mt][1];
                }
                if (tk1 < T_MAX) {
                    sh.inj_sm[warp][tk1][tl * 2 + 0] = acc[mt][2];
                    sh.inj_sm[warp][tk1][tl * 2 + 1] = acc[mt][3];
                }
            }
        }
        __syncthreads();

        if (tid < 4 * T_MAX) {
            const int rr = tid >> RR_SH;
            const int tk = tid & TK_MASK;
            const float sum = sh.inj_sm[0][tk][rr] + sh.inj_sm[1][tk][rr]
                            + sh.inj_sm[2][tk][rr] + sh.inj_sm[3][tk][rr];
            partial[(static_cast<size_t>(sk) * R_tot + (R + rr)) * T_MAX + tk] = sum;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
            sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
            if (sh_is_last) sk_done[bx] = 0u;
        }
        __syncthreads();
        if (sh_is_last) {
            if (tid < 4 * T_MAX) {
                const int s  = tid >> RR_SH;
                const int tk = tid & TK_MASK;
                if (tk < T) {
                    const float s0 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 0)) * T_MAX + tk]);
                    const float s1 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 1)) * T_MAX + tk]);
                    sh_ir[tk][s] = rsqrtf((s0 + s1) / static_cast<float>(H) + eps);
                } else {
                    sh_ir[tk][s] = 0.0f;
                }
            }
            __syncthreads();
            if (tid < 4 * T_MAX) {
                const int rr = tid >> RR_SH;
                const int tk = tid & TK_MASK;
                if (tk < T && Inj_out != nullptr) {
                    float v = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float p0 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 0) * R_tot + (R + rr)) * T_MAX + tk]);
                        const float p1 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 1) * R_tot + (R + rr)) * T_MAX + tk]);
                        v = fmaf(p0 + p1, sh_ir[tk][s], v);
                    }
                    Inj_out[static_cast<size_t>(tk) * 4 + rr] = v * 0.25f;
                }
            }
        }
        return;
        }
    }

    // ---- Main bx < R/16: Blackwell Native `mxf4nvf4.m16n8k64` TC `W_down` ----
    const int r_base = bx * 16;
    const int k_u32  = H4 >> 3;
    const int k_s4   = H4 >> 6;
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_down_s1);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    const int w_row = tid >> 3;      // 0..15
    const int w_c4  = (tid & 7) * 4; // 0, 4, ..., 28 (128B contiguous across 8 lanes!)
    const int sw_r  = tid >> 2;      // 0..15 (for tid < 64)
    const int sw_c  = tid & 3;       // 0..3

    float d_hi[N_TILES][4];
    float d_lo[TWO_TERM ? N_TILES : 1][4];
    float ss_tok[PASSES_4W];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_hi[nt_i][0] = d_hi[nt_i][1] = d_hi[nt_i][2] = d_hi[nt_i][3] = 0.0f;
        if constexpr (TWO_TERM) {
            d_lo[nt_i][0] = d_lo[nt_i][1] = d_lo[nt_i][2] = d_lo[nt_i][3] = 0.0f;
        }
    }
    #pragma unroll
    for (int pt = 0; pt < PASSES_4W; ++pt) ss_tok[pt] = 0.0f;

    auto step_k256 = [&](int k0, const uint4& w_val, uint32_t sw_val) {
        *reinterpret_cast<uint4*>(&sh.k.w[w_row][w_c4]) = w_val;
        if (tid < 64) sh.k.sw[sw_r][sw_c] = sw_val;

        const int x_col  = lane * 8;
        const int bo_col = (k0 - stream_k0) + x_col;
        const float4 g0  = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_col));
        const float4 g1  = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_col + 4));

        #pragma unroll
        for (int pt = 0; pt < PASSES_4W; ++pt) {
            const int tk = warp + pt * 4;
            if (tk < T) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * H4 + k0 + x_col));
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                uint4 braw = make_uint4(0, 0, 0, 0);
                if constexpr (DO_WRITEBACK) {
                    braw = __ldg(reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(tk) * H + bo_col));
                }
                const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&braw);
                float v[8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 xf = __bfloat1622float2(xv[p]);
                    if constexpr (DO_WRITEBACK) {
                        const float2 bf = __bfloat1622float2(bv[p]);
                        xf = __bfloat1622float2(__floats2bfloat162_rn(
                            fmaf(bf.x, ws_tok[pt], xf.x), fmaf(bf.y, ws_tok[pt], xf.y)));
                    }
                    ss_tok[pt] = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss_tok[pt]));
                    v[p * 2 + 0] = xf.x;
                    v[p * 2 + 1] = xf.y;
                }
                v[0] *= g0.x; v[1] *= g0.y; v[2] *= g0.z; v[3] *= g0.w;
                v[4] *= g1.x; v[5] *= g1.y; v[6] *= g1.z; v[7] *= g1.w;

                uint32_t q_hi, q_lo;
                uint8_t  s_hi, s_lo;
                hc_nvfp4_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);
                sh.k.x_hi[tk][lane] = q_hi;
                const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane & 7);
                if ((lane & 7) == 0) sh.k.sx_hi[tk][lane >> 3] = sp_hi;
                if constexpr (TWO_TERM) {
                    sh.k.x_lo[tk][lane] = q_lo;
                    const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane & 7);
                    if ((lane & 7) == 0) sh.k.sx_lo[tk][lane >> 3] = sp_lo;
                }
            } else {
                sh.k.x_hi[tk][lane] = 0u;
                if ((lane & 7) == 0) sh.k.sx_hi[tk][lane >> 3] = 0u;
                if constexpr (TWO_TERM) {
                    sh.k.x_lo[tk][lane] = 0u;
                    if ((lane & 7) == 0) sh.k.sx_lo[tk][lane >> 3] = 0u;
                }
            }
        }
        __syncthreads();

        // 4 warps split K=256 into 64 each (1 k64 per warp, 0-way bank-conflict [36] stride!)
        const int ko = warp * 8;
        const uint32_t a[4] = {
            sh.k.w[g][ko + tl],     sh.k.w[g + 8][ko + tl],
            sh.k.w[g][ko + 4 + tl], sh.k.w[g + 8][ko + 4 + tl]
        };
        const uint32_t sa = (tl == 0) ? sh.k.sw[g][warp] : ((tl == 1) ? sh.k.sw[g + 8][warp] : 0u);

        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const int tok = nt_i * 8 + g;
            const uint32_t b_hi[2] = { sh.k.x_hi[tok][ko + tl], sh.k.x_hi[tok][ko + 4 + tl] };
            const uint32_t sb_hi   = (tl == 0) ? sh.k.sx_hi[tok][warp] : 0u;
            hc_nvfp4_mma_m16n8k64(d_hi[nt_i], a, b_hi, sa, sb_hi);
            if constexpr (TWO_TERM) {
                const uint32_t b_lo[2] = { sh.k.x_lo[tok][ko + tl], sh.k.x_lo[tok][ko + 4 + tl] };
                const uint32_t sb_lo   = (tl == 0) ? sh.k.sx_lo[tok][warp] : 0u;
                hc_nvfp4_mma_m16n8k64(d_lo[nt_i], a, b_lo, sa, sb_lo);
            }
        }
        __syncthreads();
    };

    if (k_per_cta == 1024) {
        // Issue ALL 4 BK=256 steps upfront -> 4x MLP, 1 DRAM RTT for entire kernel!
        const uint32_t* wptr = W_down_q4 + static_cast<size_t>(r_base + w_row) * k_u32 + (k_beg >> 3) + w_c4;
        const uint32_t* sptr = W_s32 + static_cast<size_t>(r_base + sw_r) * k_s4 + (k_beg >> 6) + sw_c;
        uint4    w_all[4];
        uint32_t sw_all[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            w_all[p] = ldg_stream_u4(reinterpret_cast<const uint4*>(wptr + p * 32), l2_pol);
            if (tid < 64) sw_all[p] = ldg_stream_u32(sptr + p * 4, l2_pol);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            step_k256(k_beg + p * 256, w_all[p], sw_all[p]);
        }
    } else {
        for (int k0 = k_beg; k0 < k_end; k0 += 256) {
            const uint4 w_val = ldg_stream_u4(
                reinterpret_cast<const uint4*>(W_down_q4 + static_cast<size_t>(r_base + w_row) * k_u32 + (k0 >> 3) + w_c4),
                l2_pol);
            const uint32_t sw_val = (tid < 64)
                ? ldg_stream_u32(W_s32 + static_cast<size_t>(r_base + sw_r) * k_s4 + (k0 >> 6) + sw_c, l2_pol)
                : 0u;
            step_k256(k0, w_val, sw_val);
        }
    }

    #pragma unroll
    for (int pt = 0; pt < PASSES_4W; ++pt) {
        float ss = ss_tok[pt];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        const int tk = warp + pt * 4;
        if (lane == 0 && tk < T) {
            ss_part[(static_cast<size_t>(bx) * SK + sk) * T_MAX + tk] = ss;
        }
    }

    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        sh.sm[warp][g][nt_i * 8 + tl * 2 + 0]     = comb(d_hi[nt_i][0], d_lo[TWO_TERM ? nt_i : 0][0]);
        sh.sm[warp][g][nt_i * 8 + tl * 2 + 1]     = comb(d_hi[nt_i][1], d_lo[TWO_TERM ? nt_i : 0][1]);
        sh.sm[warp][g + 8][nt_i * 8 + tl * 2 + 0] = comb(d_hi[nt_i][2], d_lo[TWO_TERM ? nt_i : 0][2]);
        sh.sm[warp][g + 8][nt_i * 8 + tl * 2 + 1] = comb(d_hi[nt_i][3], d_lo[TWO_TERM ? nt_i : 0][3]);
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * T_MAX; idx += 128) {
        const int rr = idx >> RR_SH;
        const int tk = idx & TK_MASK;
        const float sum = sh.sm[0][rr][tk] + sh.sm[1][rr][tk] + sh.sm[2][rr][tk] + sh.sm[3][rr][tk];
        partial[(static_cast<size_t>(sk) * R_tot + (r_base + rr)) * T_MAX + tk] = sum;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[bx] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if (tid < 4 * T_MAX) {
        const int s  = tid >> RR_SH;
        const int tk = tid & TK_MASK;
        if (tk < T) {
            const float s0 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 0)) * T_MAX + tk]);
            const float s1 = __ldcg(&ss_part[(static_cast<size_t>(bx) * SK + (s * 2 + 1)) * T_MAX + tk]);
            const float ir = rsqrtf((s0 + s1) / static_cast<float>(H) + eps);
            sh_ir[tk][s] = ir;
            if (bx == 0 && inv_rms_out != nullptr) inv_rms_out[static_cast<size_t>(tk) * 4 + s] = ir;
        } else {
            sh_ir[tk][s] = 0.0f;
        }
    }
    __syncthreads();

    const float s2_quarter = ((W_down_s2 != nullptr) ? __ldg(W_down_s2) : 1.0f) * 0.25f;
    for (int idx = tid; idx < 16 * T_MAX; idx += 128) {
        const int rr = idx >> RR_SH;
        const int tk = idx & TK_MASK;
        if (tk < T) {
            const int r = r_base + rr;
            float v = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float p0 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 0) * R_tot + r) * T_MAX + tk]);
                const float p1 = __ldcg(&partial[(static_cast<size_t>(s * 2 + 1) * R_tot + r) * T_MAX + tk]);
                v = fmaf(p0 + p1, sh_ir[tk][s], v);
            }
            const float scaled = v * s2_quarter;
            M_down[static_cast<size_t>(tk) * R + r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
        }
    }
}

// Kernel S2B (`!EMIT_FP16_ROT`, 128 CTAs x 128T): Blackwell `mxf4nvf4.m16n8k64` TC `W_up` + WB + Mix + MXF4!
//   - 4x upfront `ldg_stream_u4` for ENTIRE `W_up` (128B coalesced, 1 DRAM RTT!), overlapped with inline M_down quant!
//   - Only 4 k64 MMAs, ZERO in-loop `__syncthreads()`, 20.5 KB SMEM -> 4 CTAs/SM, 0 spills!
template <bool DO_WRITEBACK, bool EMIT_MXF4_1T, int T_MAX, bool TWO_TERM = true>
__global__ __launch_bounds__(128, (T_MAX <= 16 ? 4 : 2))
void hc_nvfp4_small_t_up_mix_wb_128cta_kernel(
    __nv_bfloat16*       __restrict__ X,          // [T, 4*H] BF16 (updated in-place if DO_WRITEBACK!)
    const __nv_bfloat16* __restrict__ block_out,  // [T, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,   // [T, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ inv_rms,    // [T, 4]   FP32
    const float*         __restrict__ gamma,      // [4*H]    FP32
    const __nv_bfloat16* __restrict__ M_down,     // [T, R]   BF16
    const uint32_t*      __restrict__ W_up_q4,    // [4*H, R/8] E2M1
    const uint8_t*       __restrict__ W_up_s1,    // [4*H, R/16] UE4M3
    const float*         __restrict__ W_up_s2,    // [1]      FP32 (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_out,      // [T, H]   BF16
    uint32_t*            __restrict__ Y_mxf4_q4,  // [T, H/8] E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             __restrict__ Y_mxf4_s1,  // [T, H/16] UE4M3 (used if EMIT_MXF4_1T)
    int H, int R, int T
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES   = T_MAX / 8;
    constexpr int PASSES_4W = T_MAX / 4;

    const int i_base = static_cast<int>(blockIdx.x) * 16;
    if (i_base >= H) return;
    const int tid  = threadIdx.x; // 128 threads = 4 warps (warp s = stream 0..3)
    const int s    = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    union ShMem {
        struct {
            alignas(16) uint32_t w[4][16][36];
            alignas(16) uint32_t sw[4][16][4];
            alignas(16) uint32_t m_hi[T_MAX][36];
            alignas(16) uint32_t sm_hi[T_MAX][4];
            alignas(16) uint32_t m_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 36 : 1];
            alignas(16) uint32_t sm_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 4 : 1];
        } k;
        alignas(16) float y[4][T_MAX][17];
    };
    __shared__ alignas(16) ShMem sh;
    __shared__ float sh_ir[T_MAX][4];
    __shared__ float sh_ws[T_MAX][4];

    if (tid < T_MAX * 4) {
        const int tk = tid >> 2;
        const int st = tid & 3;
        sh_ir[tk][st] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + st) : 0.0f;
        if constexpr (DO_WRITEBACK) {
            sh_ws[tk][st] = (tk < T) ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st)))) : 0.0f;
        }
    }

    const int row_base = s * H + i_base;
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_up_s1);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float d_hi[N_TILES][4];
    float d_lo[TWO_TERM ? N_TILES : 1][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_hi[nt_i][0] = d_hi[nt_i][1] = d_hi[nt_i][2] = d_hi[nt_i][3] = 0.0f;
        if constexpr (TWO_TERM) {
            d_lo[nt_i][0] = d_lo[nt_i][1] = d_lo[nt_i][2] = d_lo[nt_i][3] = 0.0f;
        }
    }

    // Issue ALL W_up loads upfront (4x MLP!) BEFORE quantizing L2-hot M_down so DRAM fetch hides M quant!
    const int ld_r0 = lane >> 3;      // 0..3 -> 4 rows/pass x 4 passes = 16 rows
    const int ld_c4 = (lane & 7) * 4; // 0, 4, ..., 28 (128B coalesced!)
    const int s_r   = lane >> 1;      // 0..15 (16 rows x 2 u32-pairs = 32 lanes -> uint2!)
    const int s_c2  = (lane & 1) * 2; // 0 or 2

    if (R == 256) {
        uint4 w_reg[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = row_base + p * 4 + ld_r0;
            w_reg[p] = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(r) * 32 + ld_c4), l2_pol);
        }
        const uint2 ws_reg = ldg_stream_u2(reinterpret_cast<const uint2*>(W_s32 + static_cast<size_t>(row_base + s_r) * 4 + s_c2), l2_pol);

        // Overlapped inline M_down [T, 256] BF16 -> 1T/2T NVFP4 quant into sh.k.m_hi/lo!
        #pragma unroll
        for (int pt = 0; pt < PASSES_4W; ++pt) {
            const int tk = s + pt * 4;
            if (tk < T) {
                const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * 256 + lane * 8));
                const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                float v[8];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 f = __bfloat1622float2(mv[q]);
                    v[q * 2 + 0] = f.x;
                    v[q * 2 + 1] = f.y;
                }
                uint32_t q_hi, q_lo;
                uint8_t  s_hi, s_lo;
                hc_nvfp4_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);
                sh.k.m_hi[tk][lane] = q_hi;
                const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane & 7);
                if ((lane & 7) == 0) sh.k.sm_hi[tk][lane >> 3] = sp_hi;
                if constexpr (TWO_TERM) {
                    sh.k.m_lo[tk][lane] = q_lo;
                    const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane & 7);
                    if ((lane & 7) == 0) sh.k.sm_lo[tk][lane >> 3] = sp_lo;
                }
            } else {
                sh.k.m_hi[tk][lane] = 0u;
                if ((lane & 7) == 0) sh.k.sm_hi[tk][lane >> 3] = 0u;
                if constexpr (TWO_TERM) {
                    sh.k.m_lo[tk][lane] = 0u;
                    if ((lane & 7) == 0) sh.k.sm_lo[tk][lane >> 3] = 0u;
                }
            }
        }

        // Stage W_up registers into warp-private sh.k.w[s] & sh.k.sw[s]
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            *reinterpret_cast<uint4*>(&sh.k.w[s][p * 4 + ld_r0][ld_c4]) = w_reg[p];
        }
        *reinterpret_cast<uint2*>(&sh.k.sw[s][s_r][s_c2]) = ws_reg;
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            const int ko = kh * 8;
            const uint32_t a[4] = {
                sh.k.w[s][g][ko + tl],     sh.k.w[s][g + 8][ko + tl],
                sh.k.w[s][g][ko + 4 + tl], sh.k.w[s][g + 8][ko + 4 + tl]
            };
            const uint32_t sa = (tl == 0) ? sh.k.sw[s][g][kh] : ((tl == 1) ? sh.k.sw[s][g + 8][kh] : 0u);
            #pragma unroll
            for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                const int tok = nt_i * 8 + g;
                const uint32_t b_hi[2] = { sh.k.m_hi[tok][ko + tl], sh.k.m_hi[tok][ko + 4 + tl] };
                const uint32_t sb_hi   = (tl == 0) ? sh.k.sm_hi[tok][kh] : 0u;
                hc_nvfp4_mma_m16n8k64(d_hi[nt_i], a, b_hi, sa, sb_hi);
                if constexpr (TWO_TERM) {
                    const uint32_t b_lo[2] = { sh.k.m_lo[tok][ko + tl], sh.k.m_lo[tok][ko + 4 + tl] };
                    const uint32_t sb_lo   = (tl == 0) ? sh.k.sm_lo[tok][kh] : 0u;
                    hc_nvfp4_mma_m16n8k64(d_lo[nt_i], a, b_lo, sa, sb_lo);
                }
            }
        }
    } else {
        // General R (any multiple of 256)
        const int r_u32 = R >> 3;
        const int r_s4  = R >> 6;
        for (int k0 = 0; k0 < R; k0 += 256) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = row_base + p * 4 + ld_r0;
                *reinterpret_cast<uint4*>(&sh.k.w[s][p * 4 + ld_r0][ld_c4]) =
                    ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(r) * r_u32 + (k0 >> 3) + ld_c4), l2_pol);
            }
            *reinterpret_cast<uint2*>(&sh.k.sw[s][s_r][s_c2]) =
                ldg_stream_u2(reinterpret_cast<const uint2*>(W_s32 + static_cast<size_t>(row_base + s_r) * r_s4 + (k0 >> 6) + s_c2), l2_pol);

            #pragma unroll
            for (int pt = 0; pt < PASSES_4W; ++pt) {
                const int tk = s + pt * 4;
                if (tk < T) {
                    const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * R + k0 + lane * 8));
                    const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                    float v[8];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f = __bfloat1622float2(mv[q]);
                        v[q * 2 + 0] = f.x;
                        v[q * 2 + 1] = f.y;
                    }
                    uint32_t q_hi, q_lo;
                    uint8_t  s_hi, s_lo;
                    hc_nvfp4_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);
                    sh.k.m_hi[tk][lane] = q_hi;
                    const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane & 7);
                    if ((lane & 7) == 0) sh.k.sm_hi[tk][lane >> 3] = sp_hi;
                    if constexpr (TWO_TERM) {
                        sh.k.m_lo[tk][lane] = q_lo;
                        const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane & 7);
                        if ((lane & 7) == 0) sh.k.sm_lo[tk][lane >> 3] = sp_lo;
                    }
                } else {
                    sh.k.m_hi[tk][lane] = 0u;
                    if ((lane & 7) == 0) sh.k.sm_hi[tk][lane >> 3] = 0u;
                    if constexpr (TWO_TERM) {
                        sh.k.m_lo[tk][lane] = 0u;
                        if ((lane & 7) == 0) sh.k.sm_lo[tk][lane >> 3] = 0u;
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                const int ko = kh * 8;
                const uint32_t a[4] = {
                    sh.k.w[s][g][ko + tl],     sh.k.w[s][g + 8][ko + tl],
                    sh.k.w[s][g][ko + 4 + tl], sh.k.w[s][g + 8][ko + 4 + tl]
                };
                const uint32_t sa = (tl == 0) ? sh.k.sw[s][g][kh] : ((tl == 1) ? sh.k.sw[s][g + 8][kh] : 0u);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const int tok = nt_i * 8 + g;
                    const uint32_t b_hi[2] = { sh.k.m_hi[tok][ko + tl], sh.k.m_hi[tok][ko + 4 + tl] };
                    const uint32_t sb_hi   = (tl == 0) ? sh.k.sm_hi[tok][kh] : 0u;
                    hc_nvfp4_mma_m16n8k64(d_hi[nt_i], a, b_hi, sa, sb_hi);
                    if constexpr (TWO_TERM) {
                        const uint32_t b_lo[2] = { sh.k.m_lo[tok][ko + tl], sh.k.m_lo[tok][ko + 4 + tl] };
                        const uint32_t sb_lo   = (tl == 0) ? sh.k.sm_lo[tok][kh] : 0u;
                        hc_nvfp4_mma_m16n8k64(d_lo[nt_i], a, b_lo, sa, sb_lo);
                    }
                }
            }
            __syncthreads();
        }
    }
    __syncthreads();

    const int H4 = 4 * H;
    const int r0 = row_base + g, r1 = row_base + g + 8;
    const float s2  = (W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f;
    const float gm0 = __ldg(gamma + r0), gm1 = __ldg(gamma + r1);

    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    auto eval_e = [&](int tk, int row_ch, int ch_loc, float gm_w, float logit) -> float {
        if (tk >= T) return 0.0f;
        const size_t x_idx = static_cast<size_t>(tk) * H4 + row_ch;
        float xv = __bfloat162float(X[x_idx]);
        if constexpr (DO_WRITEBACK) {
            const float bv = __bfloat162float(__ldg(block_out + static_cast<size_t>(tk) * H + i_base + ch_loc));
            const __nv_bfloat16 nx = __float2bfloat16(fmaf(bv, sh_ws[tk][s], xv));
            X[x_idx] = nx;
            xv = __bfloat162float(nx);
        }
        return (xv * sh_ir[tk][s] * gm_w) / (1.0f + __expf(-(logit * s2)));
    };

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + tl * 2, tk1 = tk0 + 1;
        sh.y[s][tk0][g]     = eval_e(tk0, r0, g,     gm0, comb(d_hi[nt_i][0], d_lo[TWO_TERM ? nt_i : 0][0]));
        sh.y[s][tk1][g]     = eval_e(tk1, r0, g,     gm0, comb(d_hi[nt_i][1], d_lo[TWO_TERM ? nt_i : 0][1]));
        sh.y[s][tk0][g + 8] = eval_e(tk0, r1, g + 8, gm1, comb(d_hi[nt_i][2], d_lo[TWO_TERM ? nt_i : 0][2]));
        sh.y[s][tk1][g + 8] = eval_e(tk1, r1, g + 8, gm1, comb(d_hi[nt_i][3], d_lo[TWO_TERM ? nt_i : 0][3]));
    }
    __syncthreads();

    const int grp8  = tid >> 3; // 0..15
    const int lane8 = tid & 7;  // 0..7
    const int c0    = lane8 * 2;
    #pragma unroll
    for (int p = 0; p < (T_MAX + 15) / 16; ++p) {
        const int tk = p * 16 + grp8;
        const bool valid_tk = (tk < T);
        const int tk_s = valid_tk ? tk : 0;
        const float a = valid_tk ? ((sh.y[0][tk_s][c0]     + sh.y[1][tk_s][c0]     + sh.y[2][tk_s][c0]     + sh.y[3][tk_s][c0])     * 0.25f) : 0.0f;
        const float b = valid_tk ? ((sh.y[0][tk_s][c0 + 1] + sh.y[1][tk_s][c0 + 1] + sh.y[2][tk_s][c0 + 1] + sh.y[3][tk_s][c0 + 1]) * 0.25f) : 0.0f;
        const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
        if (valid_tk && Y_out != nullptr) {
            *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<size_t>(tk) * H + i_base + c0) = y2;
        }
        if constexpr (EMIT_MXF4_1T) {
            if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                const size_t gid = static_cast<size_t>(tk_s) * (H >> 4) + static_cast<size_t>(blockIdx.x);
                hc_nvfp4_emit_mxf4_g16_masked(y2, lane8, gid, 0xffffffffu, valid_tk, Y_mxf4_q4, Y_mxf4_s1);
            }
        }
    }
}

// Kernel S2A (`EMIT_FP16_ROT`, 32 CTAs x 512T): Blackwell `mxf4nvf4.m16n8k64` TC `W_up` + WB + WHT-64 + MXF4!
//   - 4x upfront `ldg_stream_u4` in registers, staged in 2 halves of k128 into 0-way `[20]` SMEM -> 32.8 KB SMEM (2 CTAs/SM!)
template <bool DO_WRITEBACK, bool EMIT_FP16_ROT, bool EMIT_MXF4_1T, int T_MAX, bool TWO_TERM = true>
__global__ __launch_bounds__(512, 1)
void hc_nvfp4_small_t_up_mix_wb_h64_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float*         __restrict__ prev_inj,
    const float*         __restrict__ inv_rms,
    const float*         __restrict__ gamma,
    const __nv_bfloat16* __restrict__ M_down,
    const uint32_t*      __restrict__ W_up_q4,
    const uint8_t*       __restrict__ W_up_s1,
    const float*         __restrict__ W_up_s2,
    __nv_bfloat16*       __restrict__ Y_out,
    __half*              __restrict__ Y_rot,
    uint32_t*            __restrict__ Y_mxf4_q4,
    uint8_t*             __restrict__ Y_mxf4_s1,
    int H, int R, int T
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES  = T_MAX / 8;
    constexpr int EPI_TOKS = (T_MAX == 32) ? 16 : T_MAX;
    constexpr int N_HALVES = (T_MAX == 32) ? 2 : 1;

    const int i_base = static_cast<int>(blockIdx.x) * 64;
    if (i_base >= H) return;

    const int tid  = threadIdx.x; // 512 threads = 16 warps
    const int warp = tid >> 5;
    const int cn   = warp >> 2;   // 0..3 -> 16-ch tile
    const int s    = warp & 3;    // 0..3 -> stream
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    __shared__ alignas(16) uint32_t sh_m_hi[T_MAX][36];
    __shared__ alignas(16) uint32_t sh_sm_hi[T_MAX][4];
    __shared__ alignas(16) uint32_t sh_m_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 36 : 1];
    __shared__ alignas(16) uint32_t sh_sm_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 4 : 1];
    union ShUp {
        struct {
            alignas(16) uint32_t w[16][16][20]; // 20,480 B (0-way bank conflict!)
            alignas(16) uint32_t sw[16][16][2]; //  2,048 B
        } k;
        alignas(16) float y[4][EPI_TOKS][65];   // 16,640 B (T=16/32) or 8,320 B (T=8)
    };
    __shared__ alignas(16) ShUp sh;
    __shared__ float sh_ir[T_MAX][4];
    __shared__ float sh_ws[T_MAX][4];

    if (tid < T_MAX * 4) {
        const int tk = tid >> 2;
        const int st = tid & 3;
        sh_ir[tk][st] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + st) : 0.0f;
        if constexpr (DO_WRITEBACK) {
            sh_ws[tk][st] = (tk < T) ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st)))) : 0.0f;
        }
    }

    const int row_base = s * H + i_base + cn * 16;
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_up_s1);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float d_hi[N_TILES][4];
    float d_lo[TWO_TERM ? N_TILES : 1][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_hi[nt_i][0] = d_hi[nt_i][1] = d_hi[nt_i][2] = d_hi[nt_i][3] = 0.0f;
        if constexpr (TWO_TERM) {
            d_lo[nt_i][0] = d_lo[nt_i][1] = d_lo[nt_i][2] = d_lo[nt_i][3] = 0.0f;
        }
    }

    // 16 rows x 128 elems/half = 16 x 16 u32 = 64 uint4 -> 2 passes of 32 lanes (r_h = lane>>2 in 0..7, c_h = (lane&3)*4)!
    const int r_h = lane >> 2;       // 0..7
    const int c_h = (lane & 3) * 4;  // 0, 4, 8, 12
    const int sr  = lane >> 1;       // 0..15
    const int sc  = lane & 1;        // 0..1

    auto quant_m_256 = [&](int k0) {
        // 16 warps x (T_MAX/16 or 1) -> each warp quantizes 1 or 2 tokens!
        constexpr int PASSES = (T_MAX + 15) / 16;
        #pragma unroll
        for (int pt = 0; pt < PASSES; ++pt) {
            const int tk = warp + pt * 16;
            if (tk < T_MAX) {
                if (tk < T) {
                    const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * R + k0 + lane * 8));
                    const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                    float v[8];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f = __bfloat1622float2(mv[q]);
                        v[q * 2 + 0] = f.x;
                        v[q * 2 + 1] = f.y;
                    }
                    uint32_t q_hi, q_lo;
                    uint8_t  s_hi, s_lo;
                    hc_nvfp4_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);
                    sh_m_hi[tk][lane] = q_hi;
                    const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane & 7);
                    if ((lane & 7) == 0) sh_sm_hi[tk][lane >> 3] = sp_hi;
                    if constexpr (TWO_TERM) {
                        sh_m_lo[tk][lane] = q_lo;
                        const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane & 7);
                        if ((lane & 7) == 0) sh_sm_lo[tk][lane >> 3] = sp_lo;
                    }
                } else {
                    sh_m_hi[tk][lane] = 0u;
                    if ((lane & 7) == 0) sh_sm_hi[tk][lane >> 3] = 0u;
                    if constexpr (TWO_TERM) {
                        sh_m_lo[tk][lane] = 0u;
                        if ((lane & 7) == 0) sh_sm_lo[tk][lane >> 3] = 0u;
                    }
                }
            }
        }
    };

    const int r_u32 = R >> 3;
    const int r_s4  = R >> 6;
    for (int k0 = 0; k0 < R; k0 += 256) {
        // Issue ALL 4 uint4 W_up loads upfront (both k128 halves -> 4x MLP, 1 DRAM RTT!)
        const uint4 w0a = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(row_base + r_h)     * r_u32 + (k0 >> 3) + c_h),      l2_pol);
        const uint4 w0b = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(row_base + r_h + 8) * r_u32 + (k0 >> 3) + c_h),      l2_pol);
        const uint4 w1a = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(row_base + r_h)     * r_u32 + (k0 >> 3) + 16 + c_h), l2_pol);
        const uint4 w1b = ldg_stream_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(row_base + r_h + 8) * r_u32 + (k0 >> 3) + 16 + c_h), l2_pol);
        const uint32_t ws0 = ldg_stream_u32(W_s32 + static_cast<size_t>(row_base + sr) * r_s4 + (k0 >> 6) + sc,     l2_pol);
        const uint32_t ws1 = ldg_stream_u32(W_s32 + static_cast<size_t>(row_base + sr) * r_s4 + (k0 >> 6) + 2 + sc, l2_pol);

        quant_m_256(k0);
        __syncthreads();

        auto run_half = [&](int half_id, const uint4& wa, const uint4& wb, uint32_t ws_h) {
            *reinterpret_cast<uint4*>(&sh.k.w[warp][r_h][c_h])     = wa;
            *reinterpret_cast<uint4*>(&sh.k.w[warp][r_h + 8][c_h]) = wb;
            sh.k.sw[warp][sr][sc] = ws_h;
            __syncwarp();
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko_w = kh * 8;
                const int ko_m = (half_id * 2 + kh) * 8;
                const int sm_k = half_id * 2 + kh;
                const uint32_t a[4] = {
                    sh.k.w[warp][g][ko_w + tl],     sh.k.w[warp][g + 8][ko_w + tl],
                    sh.k.w[warp][g][ko_w + 4 + tl], sh.k.w[warp][g + 8][ko_w + 4 + tl]
                };
                const uint32_t sa = (tl == 0) ? sh.k.sw[warp][g][kh] : ((tl == 1) ? sh.k.sw[warp][g + 8][kh] : 0u);
                #pragma unroll
                for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
                    const int tok = nt_i * 8 + g;
                    const uint32_t b_hi[2] = { sh_m_hi[tok][ko_m + tl], sh_m_hi[tok][ko_m + 4 + tl] };
                    const uint32_t sb_hi   = (tl == 0) ? sh_sm_hi[tok][sm_k] : 0u;
                    hc_nvfp4_mma_m16n8k64(d_hi[nt_i], a, b_hi, sa, sb_hi);
                    if constexpr (TWO_TERM) {
                        const uint32_t b_lo[2] = { sh_m_lo[tok][ko_m + tl], sh_m_lo[tok][ko_m + 4 + tl] };
                        const uint32_t sb_lo   = (tl == 0) ? sh_sm_lo[tok][sm_k] : 0u;
                        hc_nvfp4_mma_m16n8k64(d_lo[nt_i], a, b_lo, sa, sb_lo);
                    }
                }
            }
            __syncwarp();
        };

        run_half(0, w0a, w0b, ws0);
        run_half(1, w1a, w1b, ws1);
        if (k0 + 256 < R) __syncthreads();
    }
    __syncthreads();

    const int H4  = 4 * H;
    const int r0  = row_base + g;
    const int r1  = row_base + g + 8;
    const int ch0 = cn * 16 + g;
    const int ch1 = ch0 + 8;
    const float s2  = (W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f;
    const float gm0 = __ldg(gamma + r0);
    const float gm1 = __ldg(gamma + r1);

    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    constexpr int NT_PER_HALF = N_TILES / N_HALVES;
    #pragma unroll
    for (int half = 0; half < N_HALVES; ++half) {
        #pragma unroll
        for (int nt_loc = 0; nt_loc < NT_PER_HALF; ++nt_loc) {
            const int nt_i  = half * NT_PER_HALF + nt_loc;
            const int tk_l0 = nt_loc * 8 + tl * 2;
            const int tk_l1 = tk_l0 + 1;
            const int tk0   = half * EPI_TOKS + tk_l0;
            const int tk1   = tk0 + 1;

            auto eval_elem = [&](int tk, int row_ch, int ch_off, float gm_w, float logit) -> float {
                if (tk >= T) return 0.0f;
                const size_t x_idx = static_cast<size_t>(tk) * H4 + row_ch;
                float xv = __bfloat162float(X[x_idx]);
                if constexpr (DO_WRITEBACK) {
                    const float bv = __bfloat162float(__ldg(block_out + static_cast<size_t>(tk) * H + i_base + ch_off));
                    const __nv_bfloat16 nx = __float2bfloat16(fmaf(bv, sh_ws[tk][s], xv));
                    X[x_idx] = nx;
                    xv = __bfloat162float(nx);
                }
                return (xv * sh_ir[tk][s] * gm_w) / (1.0f + __expf(-(logit * s2)));
            };

            sh.y[s][tk_l0][ch0] = eval_elem(tk0, r0, ch0, gm0, comb(d_hi[nt_i][0], d_lo[TWO_TERM ? nt_i : 0][0]));
            sh.y[s][tk_l1][ch0] = eval_elem(tk1, r0, ch0, gm0, comb(d_hi[nt_i][1], d_lo[TWO_TERM ? nt_i : 0][1]));
            sh.y[s][tk_l0][ch1] = eval_elem(tk0, r1, ch1, gm1, comb(d_hi[nt_i][2], d_lo[TWO_TERM ? nt_i : 0][2]));
            sh.y[s][tk_l1][ch1] = eval_elem(tk1, r1, ch1, gm1, comb(d_hi[nt_i][3], d_lo[TWO_TERM ? nt_i : 0][3]));
        }
        __syncthreads();

        if (warp < EPI_TOKS) {
            const int tk = half * EPI_TOKS + warp;
            if (tk < T) {
                const int c0 = lane * 2;
                const float a = (sh.y[0][warp][c0]     + sh.y[1][warp][c0]     + sh.y[2][warp][c0]     + sh.y[3][warp][c0])     * 0.25f;
                const float b = (sh.y[0][warp][c0 + 1] + sh.y[1][warp][c0 + 1] + sh.y[2][warp][c0 + 1] + sh.y[3][warp][c0 + 1]) * 0.25f;
                const size_t yoff = static_cast<size_t>(tk) * H + i_base + c0;
                const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + yoff) = y2;
                if constexpr (EMIT_FP16_ROT) {
                    if (Y_rot != nullptr) {
                        float ra = a, rb = b;
                        hc_dyn_wht64_warp(ra, rb, lane);
                        *reinterpret_cast<__half2*>(Y_rot + yoff) = __floats2half2_rn(ra, rb);
                    }
                }
                if constexpr (EMIT_MXF4_1T) {
                    if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                        const size_t gid = static_cast<size_t>(tk) * (H >> 4) + static_cast<size_t>(blockIdx.x) * 4 + (lane >> 3);
                        hc_dyn_emit_mxf4_g16_lane8(y2, lane & 7, gid, Y_mxf4_q4, Y_mxf4_s1);
                    }
                }
            }
        }
        if constexpr (N_HALVES > 1) {
            if (half + 1 < N_HALVES) __syncthreads();
        }
    }
}

// ============================================================================
// REGIME 1 (NVFP4): Prefill / Large-T (`T > 64`, tuned for `T = 512..4096`, `R == 256`)
//   Blackwell `mxf4nvf4.m16n8k64` (`BM=64, BN=256, BK=128, 256T, 2 CTAs/SM, <=47.6 KB SMEM, 0 spills!`)
//   Explicit 2-stage unrolled K-loop (`STAGE = 0` & `STAGE = 1` compile-time) + plain `cp.async.cg`!
//
//   Kernel P1-Fused (`hc_nvfp4_wb_rms_down_inj_prefill_kernel`):
//     - Fuses Writeback + RMSNorm + W_inj + W_down + Turnstile + SiLU + direct (M_q4, M_s1)!
//   Kernel P1-Split (`hc_nvfp4_down_prefill_kernel`):
//     - Pairs with existing `hc_wb_invrms_inj_prefill_kernel` for A/B comparison (Fused vs Split)!
//   Kernel P2 (`hc_nvfp4_up_mix_prefill_kernel`):
//     - Only 2 k128 stages (4 k64 steps!) for R=256, 0-way `g_h[4][64][72]`, L2 swizzle, inline ROT/MXF4!
// ============================================================================

// Shared helper: Last-CTA turnstile reduction for Prefill Stage 1 (`BM = 64, R = 256, SK = 4`)
// Sums 4 streams -> SiLU -> writes coalesced (M_q4_hi, M_s1_hi) [+ (M_q4_lo, M_s1_lo) if TWO_TERM]!
template <bool TWO_TERM>
__device__ __forceinline__ void hc_nvfp4_prefill_stage1_emit_m(
    const __nv_bfloat16 (*sh_out)[256],
    const __nv_bfloat16* __restrict__ partial_bf16,
    uint32_t* __restrict__ M_q4_hi,
    uint8_t*  __restrict__ M_s1_hi,
    uint32_t* __restrict__ M_q4_lo,
    uint8_t*  __restrict__ M_s1_lo,
    int tok_base, int T_cur, int sk, int warp, int lane
) {
    constexpr int R = 256;
    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const int c0 = lane * 8; // 0..248 (32 lanes x 8 elems = 256 elems = 16 g16 groups!)
    uint32_t* M_s1_hi_u32 = reinterpret_cast<uint32_t*>(M_s1_hi);
    uint32_t* M_s1_lo_u32 = reinterpret_cast<uint32_t*>(M_s1_lo);

    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        const int lt  = warp * 8 + j;
        const int tok = tok_base + lt;
        if (tok >= T_cur) break;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t base_off = static_cast<size_t>(tok) * R + c0;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 raw;
            if (s == sk) {
                raw = *reinterpret_cast<const uint4*>(&sh_out[lt][c0]);
            } else {
                const void* ptr = partial_bf16 + static_cast<size_t>(s) * sk_stride + base_off;
                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                             : "l"(ptr));
            }
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
            acc[0] += f0.x; acc[1] += f0.y; acc[2] += f1.x; acc[3] += f1.y;
            acc[4] += f2.x; acc[5] += f2.y; acc[6] += f3.x; acc[7] += f3.y;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc[k] = acc[k] / (1.0f + __expf(-acc[k]));
        }

        uint32_t q_hi, q_lo;
        uint8_t  s_hi, s_lo;
        hc_nvfp4_quant8_pair<TWO_TERM>(acc, q_hi, s_hi, q_lo, s_lo);
        M_q4_hi[static_cast<size_t>(tok) * 32 + lane] = q_hi;
        const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane & 7);
        if ((lane & 7) == 0) M_s1_hi_u32[static_cast<size_t>(tok) * 4 + (lane >> 3)] = sp_hi;

        if constexpr (TWO_TERM) {
            M_q4_lo[static_cast<size_t>(tok) * 32 + lane] = q_lo;
            const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane & 7);
            if ((lane & 7) == 0) M_s1_lo_u32[static_cast<size_t>(tok) * 4 + (lane >> 3)] = sp_lo;
        }
    }
}

template <bool DO_WRITEBACK, bool HAS_INJ, bool TWO_TERM = true>
__global__ __launch_bounds__(256, 2)
void hc_nvfp4_wb_rms_down_inj_prefill_kernel(
    __nv_bfloat16*       __restrict__ X,              // [T_cur, 4*H] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out,      // [T_cur, H]   BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,       // [T_cur, 4]   FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,          // [4*H]        FP32
    const uint32_t*      __restrict__ W_down_q4,      // [256, 4*H/8] E2M1
    const uint8_t*       __restrict__ W_down_s1,      // [256, 4*H/16] UE4M3
    const float*         __restrict__ W_down_s2,      // [1]          FP32 (nullable -> 1.0f)
    const __nv_bfloat16* __restrict__ W_inj,          // [4, 4*H]     BF16 (unused if !HAS_INJ)
    __nv_bfloat16*       __restrict__ partial_bf16,   // [4, T_cur, 256] BF16 (L2-pinned)
    float*               __restrict__ inj_part,       // [4, T_cur, 4] FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out,    // [T_cur, 4]   FP32
    uint32_t*            __restrict__ M_q4_hi,        // [T_cur, 32]  E2M1
    uint8_t*             __restrict__ M_s1_hi,        // [T_cur, 16]  UE4M3
    uint32_t*            __restrict__ M_q4_lo,        // [T_cur, 32]  E2M1 (unused if !TWO_TERM)
    uint8_t*             __restrict__ M_s1_lo,        // [T_cur, 16]  UE4M3 (unused if !TWO_TERM)
    float*               __restrict__ Inj_out,        // [T_cur, 4]   FP32 (unused if !HAS_INJ)
    uint32_t*            __restrict__ sk_done,        // [(T_cur+63)/64] self-resetting turnstile
    int T_cur, int H, float eps = 1e-6f
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int tok_base = static_cast<int>(blockIdx.x) * 64;
    const int sk       = static_cast<int>(blockIdx.y); // 0..3 == stream index!
    if (tok_base >= T_cur || sk >= SK) return;

    // <= 45.3 KB static SMEM -> GUARANTEED 2 CTAs/SM on RTX 5090 (100 KB/SM)!
    // HBM-cold X[64][128] (`cp.async.cg.16`) overlaps 100% with `run_mma`!
    // L2-hot W_down[256][16] (`cp.async.cg.16`) overlaps 100% with `quant_x_from_smem`!
    // W_inj uses BF16 TC `m16n8k16` (4 regs/thread, 0 in-loop shuffles, 0 SMEM RMWs)!
    union ShMain {
        struct {
            alignas(16) uint32_t      w[256][16];      // 16,384 B (XOR-swizzled)
            alignas(16) __nv_bfloat16 x_bf16[64][128]; // 16,384 B (HBM-prefetched via cp.async!)
        } k;
        alignas(16) __nv_bfloat16 out[64][256];        // 32,768 B (epilogue exact reuse!)
    };
    __shared__ alignas(16) ShMain        sh_main;
    __shared__ alignas(16) uint32_t      sh_sw[256][2]; // 2,048 B (reused as sh_inj_w[2][64][4] in epilogue!)
    __shared__ alignas(16) uint32_t      sh_x_hi[64][16];
    __shared__ alignas(16) uint32_t      sh_sx_hi[64][2];
    __shared__ alignas(16) uint32_t      sh_x_lo[TWO_TERM ? 64 : 1][TWO_TERM ? 16 : 1];
    __shared__ alignas(16) uint32_t      sh_sx_lo[TWO_TERM ? 64 : 1][TWO_TERM ? 2 : 1];
    __shared__ alignas(16) __nv_bfloat16 sh_w_inj[HAS_INJ ? 8 : 1][HAS_INJ ? 128 : 8];
    __shared__ alignas(16) float         sh_tok_s[64];  // ws during k-loop, inv_rms in epilogue!
    __shared__ int sh_is_last;

    if (threadIdx.x < 64) {
        if constexpr (DO_WRITEBACK) {
            const int tg = tok_base + static_cast<int>(threadIdx.x);
            sh_tok_s[threadIdx.x] = (tg < T_cur)
                ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tg) * 4 + sk))))
                : 0.0f;
        }
        if constexpr (HAS_INJ) {
            // Zero rows 4..7 of sh_w_inj once for m16n8k16 (rows 0..3 loaded via cp.async each step)
            *reinterpret_cast<uint4*>(&sh_w_inj[4 + (threadIdx.x >> 4)][(threadIdx.x & 15) * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float dd[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            dd[mi][ni][0] = dd[mi][ni][1] = dd[mi][ni][2] = dd[mi][ni][3] = 0.0f;

    float ss_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float inj_c[4]  = {0.0f, 0.0f, 0.0f, 0.0f};

    auto issue_x_winj = [&](int k_loc) {
        const int tid_l   = static_cast<int>(threadIdx.x);
        const int h4      = H << 2;
        const int k0      = static_cast<int>(blockIdx.y) * H + k_loc;
        const int xr_base = tid_l >> 4;
        const int x_c     = (tid_l & 15) * 8;
        const int tb_l    = static_cast<int>(blockIdx.x) * 64;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int xr = xr_base + p * 16;
            const int tg = tb_l + xr;
            const int tg_safe = (tg < T_cur) ? tg : (T_cur - 1);
            hc_nvfp4_cp_async_cg_16_pred(
                &sh_main.k.x_bf16[xr][x_c],
                X + static_cast<size_t>(tg_safe) * h4 + k0 + x_c,
                tg < T_cur);
        }
        if constexpr (HAS_INJ) {
            if (tid_l < 64) {
                const int wr = tid_l >> 4;
                hc_nvfp4_cp_async_cg_16(
                    &sh_w_inj[wr][x_c],
                    W_inj + static_cast<size_t>(wr) * h4 + k0 + x_c);
            }
        }
        hc_nvfp4_cp_async_commit();
    };

    auto issue_w = [&](int k_loc) {
        const int tid_l  = static_cast<int>(threadIdx.x);
        const int h4     = H << 2;
        const int k_beg  = static_cast<int>(blockIdx.y) * H;
        const int w_r0   = tid_l >> 2;
        const int w_c4   = (tid_l & 3) * 4;
        const int sw_c4  = w_c4 ^ ((w_r0 & 3) << 2);
        const int ws_r0  = tid_l >> 1;
        const int ws_k   = tid_l & 1;
        const int k_u32  = h4 >> 3;
        const int k_s4   = h4 >> 6;
        const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_down_s1);
        const int k0_u32 = ((k_beg + k_loc) >> 3) + w_c4;
        const int k0_s4  = ((k_beg + k_loc) >> 6) + ws_k;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr = w_r0 + p * 64;
            hc_nvfp4_cp_async_cg_16(&sh_main.k.w[wr][sw_c4], W_down_q4 + static_cast<size_t>(wr) * k_u32 + k0_u32);
        }
        sh_sw[ws_r0][ws_k]       = __ldg(W_s32 + static_cast<size_t>(ws_r0) * k_s4 + k0_s4);
        sh_sw[ws_r0 + 128][ws_k] = __ldg(W_s32 + static_cast<size_t>(ws_r0 + 128) * k_s4 + k0_s4);
        hc_nvfp4_cp_async_commit();
    };

    auto quant_x_from_smem = [&](int k_loc) {
        const int tid_l   = static_cast<int>(threadIdx.x);
        const int h4      = H << 2;
        const int k0      = static_cast<int>(blockIdx.y) * H + k_loc;
        const int xr_base = tid_l >> 4;
        const int lane16  = tid_l & 15;
        const int x_c     = lane16 * 8;
        const int g8      = lane16 >> 1;
        const int half    = lane16 & 1;
        const int x_c4    = (g8 >> 1) * 4;
        const int x_sub   = (g8 & 1) * 2 + half;
        const float4 g0   = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1   = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int xr = xr_base + p * 16;
            const int tg = static_cast<int>(blockIdx.x) * 64 + xr;
            const int sw_col = (x_c4 ^ ((xr & 3) << 2)) + x_sub;
            uint4 raw = *reinterpret_cast<const uint4*>(&sh_main.k.x_bf16[xr][x_c]);
            auto* bv = reinterpret_cast<__nv_bfloat162*>(&raw);
            if constexpr (DO_WRITEBACK) {
                if (tg < T_cur) {
                    const uint4 braw = __ldg(reinterpret_cast<const uint4*>(
                        block_out + static_cast<size_t>(tg) * H + k_loc + x_c));
                    const auto* bb = reinterpret_cast<const __nv_bfloat162*>(&braw);
                    const float ws_x = sh_tok_s[xr];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(bv[q]);
                        const float2 bf = __bfloat1622float2(bb[q]);
                        bv[q] = __floats2bfloat162_rn(fmaf(bf.x, ws_x, xf.x), fmaf(bf.y, ws_x, xf.y));
                    }
                    *reinterpret_cast<uint4*>(X + static_cast<size_t>(tg) * h4 + k0 + x_c) = raw;
                }
            }
            const float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
            ss_acc[p] = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                        fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss_acc[p]))))))));

            float v[8] = {
                f0.x * g0.x, f0.y * g0.y, f1.x * g0.z, f1.y * g0.w,
                f2.x * g1.x, f2.y * g1.y, f3.x * g1.z, f3.y * g1.w
            };

            if constexpr (HAS_INJ) {
                uint4 xg_raw;
                auto* xgv = reinterpret_cast<__nv_bfloat162*>(&xg_raw);
                xgv[0] = __floats2bfloat162_rn(v[0], v[1]);
                xgv[1] = __floats2bfloat162_rn(v[2], v[3]);
                xgv[2] = __floats2bfloat162_rn(v[4], v[5]);
                xgv[3] = __floats2bfloat162_rn(v[6], v[7]);
                *reinterpret_cast<uint4*>(&sh_main.k.x_bf16[xr][x_c]) = xg_raw;
            }

            uint32_t q_hi, q_lo;
            uint8_t  s_hi, s_lo;
            hc_nvfp4_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);
            sh_x_hi[xr][sw_col] = q_hi;
            const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane16 & 7);
            if ((lane16 & 7) == 0) sh_sx_hi[xr][lane16 >> 3] = sp_hi;
            if constexpr (TWO_TERM) {
                sh_x_lo[xr][sw_col] = q_lo;
                const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane16 & 7);
                if ((lane16 & 7) == 0) sh_sx_lo[xr][lane16 >> 3] = sp_lo;
            }
        }
    };

    auto run_inj_mma = [&]() {
        if constexpr (HAS_INJ) {
            const int tid_l  = static_cast<int>(threadIdx.x);
            const int warp_l = tid_l >> 5;
            const int lane_l = tid_l & 31;
            const int wm_i   = warp_l >> 1; // 0..3 -> 16 tokens each = 64 tokens
            const int wk_i   = warp_l & 1;  // 0..1 -> 64 K elems each = 128 K elems
            const int g_l    = lane_l >> 2;
            const int tl_l   = lane_l & 3;
            const int mr0    = wm_i * 16 + g_l;
            const int wk_off = wk_i * 64;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const int kc = wk_off + ks;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_w_inj[g_l][kc + tl_l * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_w_inj[g_l][kc + 8 + tl_l * 2]);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_main.k.x_bf16[mr0][kc + tl_l * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_main.k.x_bf16[mr0 + 8][kc + tl_l * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_main.k.x_bf16[mr0][kc + 8 + tl_l * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_main.k.x_bf16[mr0 + 8][kc + 8 + tl_l * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(inj_c[0]), "+f"(inj_c[1]), "+f"(inj_c[2]), "+f"(inj_c[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    };

    auto run_mma = [&]() {
        const int warp_l = static_cast<int>(threadIdx.x) >> 5;
        const int lane_l = static_cast<int>(threadIdx.x) & 31;
        const int wm_l   = warp_l >> 2;
        const int wn_l   = warp_l & 3;
        const int g_l    = lane_l >> 2;
        const int tl_l   = lane_l & 3;
        const int a_sub  = (lane_l >> 4) * 4;
        const int b_sub  = ((lane_l >> 3) & 1) * 4;
        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh * 8;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m_base = wm_l * 32 + mi * 16;
                const int a_lr   = m_base + (lane_l & 15);
                const int a_lc   = (ko + a_sub) ^ ((a_lr & 3) << 2);
                uint32_t a_hi[4];
                const uint32_t aa_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x_hi[a_lr][a_lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(aa_hi));
                const uint32_t sa_hi = (tl_l == 0) ? sh_sx_hi[m_base + g_l][kh] : ((tl_l == 1) ? sh_sx_hi[m_base + g_l + 8][kh] : 0u);
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int nr   = wn_l * 64 + ni * 8 + g_l;
                    const int b_lr = wn_l * 64 + ni * 8 + (lane_l & 7);
                    const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                    uint32_t b[2];
                    const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_main.k.w[b_lr][b_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b[0]), "=r"(b[1]) : "r"(ab));
                    const uint32_t sb = (tl_l == 0) ? sh_sw[nr][kh] : 0u;
                    hc_nvfp4_mma_m16n8k64(dd[mi][ni], a_hi, b, sa_hi, sb);
                }
                __syncwarp();
            }
            if constexpr (TWO_TERM) {
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int m_base = wm_l * 32 + mi * 16;
                    const int a_lr   = m_base + (lane_l & 15);
                    const int a_lc   = (ko + a_sub) ^ ((a_lr & 3) << 2);
                    uint32_t a_lo[4];
                    const uint32_t aa_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x_lo[a_lr][a_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(aa_lo));
                    const uint32_t sa_lo = (tl_l == 0) ? sh_sx_lo[m_base + g_l][kh] : ((tl_l == 1) ? sh_sx_lo[m_base + g_l + 8][kh] : 0u);
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int nr   = wn_l * 64 + ni * 8 + g_l;
                        const int b_lr = wn_l * 64 + ni * 8 + (lane_l & 7);
                        const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                        uint32_t b[2];
                        const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_main.k.w[b_lr][b_lc]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b[0]), "=r"(b[1]) : "r"(ab));
                        const uint32_t sb = (tl_l == 0) ? sh_sw[nr][kh] : 0u;
                        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        hc_nvfp4_mma_m16n8k64(tmp, a_lo, b, sa_lo, sb);
                        dd[mi][ni][0] = fmaf(tmp[0], 0.0625f, dd[mi][ni][0]);
                        dd[mi][ni][1] = fmaf(tmp[1], 0.0625f, dd[mi][ni][1]);
                        dd[mi][ni][2] = fmaf(tmp[2], 0.0625f, dd[mi][ni][2]);
                        dd[mi][ni][3] = fmaf(tmp[3], 0.0625f, dd[mi][ni][3]);
                        __syncwarp();
                    }
                }
            }
        }
    };

    const int n_k128 = H >> 7;
    issue_x_winj(0);
    issue_w(0);
    hc_nvfp4_cp_async_wait<1>();
    __syncthreads();
    quant_x_from_smem(0);
    hc_nvfp4_cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int step = 0; step < n_k128; ++step) {
        if constexpr (HAS_INJ) {
            run_inj_mma();
            if (step + 1 < n_k128) __syncthreads();
        }
        if (step + 1 < n_k128) issue_x_winj((step + 1) << 7);
        run_mma();
        if (step + 1 < n_k128) {
            __syncthreads();
            issue_w((step + 1) << 7);
            hc_nvfp4_cp_async_wait<1>();
            quant_x_from_smem((step + 1) << 7);
            hc_nvfp4_cp_async_wait<0>();
            __syncthreads();
        }
    }

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 2;
    const int wn     = warp & 3;
    const int g      = lane >> 2;
    const int tl     = lane & 3;
    const int xr_b   = tid >> 4;
    const int lane16 = tid & 15;

    // Single end-of-K-loop ss reduction (16 shuffles total, ZERO in-loop shuffles!)
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float s_val = ss_acc[p];
        s_val += __shfl_xor_sync(0xffffffffu, s_val, 1, 16);
        s_val += __shfl_xor_sync(0xffffffffu, s_val, 2, 16);
        s_val += __shfl_xor_sync(0xffffffffu, s_val, 4, 16);
        s_val += __shfl_xor_sync(0xffffffffu, s_val, 8, 16);
        if (lane16 == 0) {
            const int xr = xr_b + p * 16;
            const int tg = tok_base + xr;
            float ir_v = 0.0f;
            if (tg < T_cur) {
                ir_v = rsqrtf(s_val / static_cast<float>(H) + eps);
                inv_rms_out[static_cast<size_t>(tg) * 4 + sk] = ir_v;
            }
            sh_tok_s[xr] = ir_v;
        }
    }
    __syncthreads();

    if constexpr (HAS_INJ) {
        auto* sh_inj_w = reinterpret_cast<float(*)[64][4]>(sh_sw);
        if (tl < 2) {
            const int wm_i = warp >> 1;
            const int wk_i = warp & 1;
            const int r0   = wm_i * 16 + g;
            sh_inj_w[wk_i][r0][tl * 2 + 0]     = inj_c[0];
            sh_inj_w[wk_i][r0][tl * 2 + 1]     = inj_c[1];
            sh_inj_w[wk_i][r0 + 8][tl * 2 + 0] = inj_c[2];
            sh_inj_w[wk_i][r0 + 8][tl * 2 + 1] = inj_c[3];
        }
        __syncthreads();
        if (tid < 64) {
            const int tg = tok_base + tid;
            if (tg < T_cur) {
                const float sc = sh_tok_s[tid] * 0.25f;
                *reinterpret_cast<float4*>(inj_part + (static_cast<size_t>(sk) * T_cur + tg) * 4) = make_float4(
                    (sh_inj_w[0][tid][0] + sh_inj_w[1][tid][0]) * sc,
                    (sh_inj_w[0][tid][1] + sh_inj_w[1][tid][1]) * sc,
                    (sh_inj_w[0][tid][2] + sh_inj_w[1][tid][2]) * sc,
                    (sh_inj_w[0][tid][3] + sh_inj_w[1][tid][3]) * sc);
            }
        }
    }

    // Stage BF16 partials into dead sh_main.out (32 KB = 64 x 256 BF16 exact!)
    const float s2_q = ((W_down_s2 != nullptr) ? __ldg(W_down_s2) : 1.0f) * 0.25f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int lt0 = wm * 32 + mi * 16 + g;
        const int lt1 = lt0 + 8;
        const float sc0 = sh_tok_s[lt0] * s2_q;
        const float sc1 = sh_tok_s[lt1] * s2_q;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = wn * 64 + ni * 8 + tl * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh_main.out[lt0][c0]) =
                __floats2bfloat162_rn(dd[mi][ni][0] * sc0, dd[mi][ni][1] * sc0);
            *reinterpret_cast<__nv_bfloat162*>(&sh_main.out[lt1][c0]) =
                __floats2bfloat162_rn(dd[mi][ni][2] * sc1, dd[mi][ni][3] * sc1);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = tid + p * 256;
        const int lt  = idx >> 5;
        const int c   = (idx & 31) * 8;
        const int tg  = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + c) =
                *reinterpret_cast<const uint4*>(&sh_main.out[lt][c]);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[blockIdx.x], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[blockIdx.x] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    if constexpr (HAS_INJ) {
        if (tid < 256) {
            const int lt = tid >> 2;
            const int r  = tid & 3;
            const int tg = tok_base + lt;
            if (tg < T_cur && Inj_out != nullptr) {
                float iv = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    iv += __ldcg(&inj_part[(static_cast<size_t>(s) * T_cur + tg) * 4 + r]);
                }
                Inj_out[static_cast<size_t>(tg) * 4 + r] = iv;
            }
        }
    }

    hc_nvfp4_prefill_stage1_emit_m<TWO_TERM>(
        sh_main.out, partial_bf16, M_q4_hi, M_s1_hi, M_q4_lo, M_s1_lo, tok_base, T_cur, sk, warp, lane);
}

// Split Stage 1 ONLY (`hc_nvfp4_down_prefill_kernel`, pairs with `hc_wb_invrms_inj_prefill_kernel`!)
//   - HBM-cold X[64][128] (`cp.async.cg.16`) overlapped 100% with `run_mma`!
//   - L2-hot W_down[256][16] (`cp.async.cg.16`) overlapped 100% with `quant_x_from_smem`!
template <bool TWO_TERM = true>
__global__ __launch_bounds__(256, 2)
void hc_nvfp4_down_prefill_kernel(
    const __nv_bfloat16* __restrict__ X,              // [T_cur, 4*H] BF16 (L2-hot!)
    const float*         __restrict__ inv_rms,        // [T_cur, 4]   FP32
    const float*         __restrict__ gamma,          // [4*H]        FP32
    const uint32_t*      __restrict__ W_down_q4,      // [256, 4*H/8] E2M1
    const uint8_t*       __restrict__ W_down_s1,      // [256, 4*H/16] UE4M3
    const float*         __restrict__ W_down_s2,      // [1]          FP32 (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ partial_bf16,   // [4, T_cur, 256] BF16
    uint32_t*            __restrict__ M_q4_hi,        // [T_cur, 32]  E2M1
    uint8_t*             __restrict__ M_s1_hi,        // [T_cur, 16]  UE4M3
    uint32_t*            __restrict__ M_q4_lo,        // [T_cur, 32]  E2M1 (unused if !TWO_TERM)
    uint8_t*             __restrict__ M_s1_lo,        // [T_cur, 16]  UE4M3 (unused if !TWO_TERM)
    uint32_t*            __restrict__ sk_done,        // [(T_cur+63)/64] self-resetting turnstile
    int T_cur, int H
) {
    constexpr int R  = 256;
    constexpr int SK = 4;

    const int tok_base = static_cast<int>(blockIdx.x) * 64;
    const int sk       = static_cast<int>(blockIdx.y); // 0..3 == stream index!
    if (tok_base >= T_cur || sk >= SK) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int g    = lane >> 2;
    const int tl   = lane & 3;
    const int H4   = H << 2;
    const int k_beg = sk * H;

    union ShMain {
        struct {
            alignas(16) uint32_t      w[256][16];
            alignas(16) __nv_bfloat16 x_bf16[64][128];
        } k;
        alignas(16) __nv_bfloat16 out[64][256];
    };
    __shared__ alignas(16) ShMain   sh_main;
    __shared__ alignas(16) uint32_t sh_sw[256][2];
    __shared__ alignas(16) uint32_t sh_x_hi[64][16];
    __shared__ alignas(16) uint32_t sh_sx_hi[64][2];
    __shared__ alignas(16) uint32_t sh_x_lo[TWO_TERM ? 64 : 1][TWO_TERM ? 16 : 1];
    __shared__ alignas(16) uint32_t sh_sx_lo[TWO_TERM ? 64 : 1][TWO_TERM ? 2 : 1];
    __shared__ alignas(16) float    sh_ir[64];
    __shared__ int sh_is_last;

    if (tid < 64) {
        const int tg = tok_base + tid;
        sh_ir[tid] = (tg < T_cur) ? __ldg(inv_rms + static_cast<size_t>(tg) * 4 + sk) : 0.0f;
    }
    __syncthreads();

    float dd[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            dd[mi][ni][0] = dd[mi][ni][1] = dd[mi][ni][2] = dd[mi][ni][3] = 0.0f;

    const int k_u32 = H4 >> 3;
    const int k_s4  = H4 >> 6;
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_down_s1);

    const int w_r0    = tid >> 2;
    const int w_c4    = (tid & 3) * 4;
    const int sw_c4   = w_c4 ^ ((w_r0 & 3) << 2);
    const int ws_r0   = tid >> 1;
    const int ws_k    = tid & 1;
    const int xr_base = tid >> 4;
    const int lane16  = tid & 15;
    const int x_c     = lane16 * 8;
    const int g8      = lane16 >> 1;
    const int half    = lane16 & 1;
    const int x_c4    = (g8 >> 1) * 4;
    const int x_sub   = (g8 & 1) * 2 + half;

    auto issue_x = [&](int k_loc) {
        const int k0 = k_beg + k_loc;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int xr = xr_base + p * 16;
            const int tg = tok_base + xr;
            const int tg_safe = (tg < T_cur) ? tg : (T_cur - 1);
            hc_nvfp4_cp_async_cg_16_pred(
                &sh_main.k.x_bf16[xr][x_c],
                X + static_cast<size_t>(tg_safe) * H4 + k0 + x_c,
                tg < T_cur);
        }
        hc_nvfp4_cp_async_commit();
    };

    auto issue_w = [&](int k_loc) {
        const int k0_u32 = ((k_beg + k_loc) >> 3) + w_c4;
        const int k0_s4  = ((k_beg + k_loc) >> 6) + ws_k;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr = w_r0 + p * 64;
            hc_nvfp4_cp_async_cg_16(&sh_main.k.w[wr][sw_c4], W_down_q4 + static_cast<size_t>(wr) * k_u32 + k0_u32);
        }
        sh_sw[ws_r0][ws_k]       = __ldg(W_s32 + static_cast<size_t>(ws_r0) * k_s4 + k0_s4);
        sh_sw[ws_r0 + 128][ws_k] = __ldg(W_s32 + static_cast<size_t>(ws_r0 + 128) * k_s4 + k0_s4);
        hc_nvfp4_cp_async_commit();
    };

    auto quant_x_from_smem = [&](int k_loc) {
        const int k0 = k_beg + k_loc;
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + k0 + x_c + 4));

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int xr = xr_base + p * 16;
            const int sw_col = (x_c4 ^ ((xr & 3) << 2)) + x_sub;
            const uint4 raw = *reinterpret_cast<const uint4*>(&sh_main.k.x_bf16[xr][x_c]);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float ir = sh_ir[xr];
            const float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
            const float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
            float v[8] = {
                f0.x * ir * g0.x, f0.y * ir * g0.y, f1.x * ir * g0.z, f1.y * ir * g0.w,
                f2.x * ir * g1.x, f2.y * ir * g1.y, f3.x * ir * g1.z, f3.y * ir * g1.w
            };
            uint32_t q_hi, q_lo;
            uint8_t  s_hi, s_lo;
            hc_nvfp4_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);
            sh_x_hi[xr][sw_col] = q_hi;
            const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane16 & 7);
            if ((lane16 & 7) == 0) sh_sx_hi[xr][lane16 >> 3] = sp_hi;
            if constexpr (TWO_TERM) {
                sh_x_lo[xr][sw_col] = q_lo;
                const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane16 & 7);
                if ((lane16 & 7) == 0) sh_sx_lo[xr][lane16 >> 3] = sp_lo;
            }
        }
    };

    const int a_sub   = (lane >> 4) * 4;
    const int b_sub   = ((lane >> 3) & 1) * 4;
    const int m0_base = wm * 32;
    const int m1_base = wm * 32 + 16;
    const int a0_lr   = m0_base + (lane & 15);
    const int a1_lr   = m1_base + (lane & 15);

    auto run_mma = [&]() {
        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh * 8;
            const int a0_lc = (ko + a_sub) ^ ((a0_lr & 3) << 2);
            const int a1_lc = (ko + a_sub) ^ ((a1_lr & 3) << 2);
            {
                uint32_t a0_hi[4], a1_hi[4];
                const uint32_t aa0_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x_hi[a0_lr][a0_lc]));
                const uint32_t aa1_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x_hi[a1_lr][a1_lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0_hi[0]), "=r"(a0_hi[1]), "=r"(a0_hi[2]), "=r"(a0_hi[3]) : "r"(aa0_hi));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a1_hi[0]), "=r"(a1_hi[1]), "=r"(a1_hi[2]), "=r"(a1_hi[3]) : "r"(aa1_hi));
                const uint32_t sa0_hi = (tl == 0) ? sh_sx_hi[m0_base + g][kh] : ((tl == 1) ? sh_sx_hi[m0_base + g + 8][kh] : 0u);
                const uint32_t sa1_hi = (tl == 0) ? sh_sx_hi[m1_base + g][kh] : ((tl == 1) ? sh_sx_hi[m1_base + g + 8][kh] : 0u);
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int nr   = wn * 64 + ni * 8 + g;
                    const int b_lr = wn * 64 + ni * 8 + (lane & 7);
                    const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                    uint32_t b[2];
                    const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_main.k.w[b_lr][b_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b[0]), "=r"(b[1]) : "r"(ab));
                    const uint32_t sb = (tl == 0) ? sh_sw[nr][kh] : 0u;
                    hc_nvfp4_mma_m16n8k64(dd[0][ni], a0_hi, b, sa0_hi, sb);
                    hc_nvfp4_mma_m16n8k64(dd[1][ni], a1_hi, b, sa1_hi, sb);
                }
            }
            if constexpr (TWO_TERM) {
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int m_base = wm * 32 + mi * 16;
                    const int a_lr   = m_base + (lane & 15);
                    const int a_lc   = (ko + a_sub) ^ ((a_lr & 3) << 2);
                    uint32_t a_lo[4];
                    const uint32_t aa_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x_lo[a_lr][a_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(aa_lo));
                    const uint32_t sa_lo = (tl == 0) ? sh_sx_lo[m_base + g][kh] : ((tl == 1) ? sh_sx_lo[m_base + g + 8][kh] : 0u);
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int nr   = wn * 64 + ni * 8 + g;
                        const int b_lr = wn * 64 + ni * 8 + (lane & 7);
                        const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                        uint32_t b[2];
                        const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_main.k.w[b_lr][b_lc]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b[0]), "=r"(b[1]) : "r"(ab));
                        const uint32_t sb = (tl == 0) ? sh_sw[nr][kh] : 0u;
                        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        hc_nvfp4_mma_m16n8k64(tmp, a_lo, b, sa_lo, sb);
                        dd[mi][ni][0] = fmaf(tmp[0], 0.0625f, dd[mi][ni][0]);
                        dd[mi][ni][1] = fmaf(tmp[1], 0.0625f, dd[mi][ni][1]);
                        dd[mi][ni][2] = fmaf(tmp[2], 0.0625f, dd[mi][ni][2]);
                        dd[mi][ni][3] = fmaf(tmp[3], 0.0625f, dd[mi][ni][3]);
                    }
                }
            }
        }
    };

    const int n_k128 = H >> 7;
    issue_x(0);
    issue_w(0);
    hc_nvfp4_cp_async_wait<1>();
    __syncthreads();
    quant_x_from_smem(0);
    hc_nvfp4_cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int step = 0; step < n_k128; ++step) {
        if (step + 1 < n_k128) issue_x((step + 1) << 7);
        run_mma();
        if (step + 1 < n_k128) {
            __syncthreads();
            issue_w((step + 1) << 7);
            hc_nvfp4_cp_async_wait<1>();
            quant_x_from_smem((step + 1) << 7);
            hc_nvfp4_cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    const float s2_q = ((W_down_s2 != nullptr) ? __ldg(W_down_s2) : 1.0f) * 0.25f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int lt0 = wm * 32 + mi * 16 + g;
        const int lt1 = lt0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = wn * 64 + ni * 8 + tl * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sh_main.out[lt0][c0]) =
                __floats2bfloat162_rn(dd[mi][ni][0] * s2_q, dd[mi][ni][1] * s2_q);
            *reinterpret_cast<__nv_bfloat162*>(&sh_main.out[lt1][c0]) =
                __floats2bfloat162_rn(dd[mi][ni][2] * s2_q, dd[mi][ni][3] * s2_q);
        }
    }
    __syncthreads();

    const size_t sk_stride = static_cast<size_t>(T_cur) * R;
    const size_t sk_off    = static_cast<size_t>(sk) * sk_stride;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = tid + p * 256;
        const int lt  = idx >> 5;
        const int c   = (idx & 31) * 8;
        const int tg  = tok_base + lt;
        if (tg < T_cur) {
            *reinterpret_cast<uint4*>(partial_bf16 + sk_off + static_cast<size_t>(tg) * R + c) =
                *reinterpret_cast<const uint4*>(&sh_main.out[lt][c]);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[blockIdx.x], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[blockIdx.x] = 0u;
    }
    __syncthreads();
    if (!sh_is_last) return;

    hc_nvfp4_prefill_stage1_emit_m<TWO_TERM>(
        sh_main.out, partial_bf16, M_q4_hi, M_s1_hi, M_q4_lo, M_s1_lo, tok_base, T_cur, sk, warp, lane);
}

// Prefill Stage 2 (`hc_nvfp4_up_mix_prefill_kernel`):
//   - Only 2 k128 stages (4 k64 steps!) for R=256!
//   - 47.1 KB SMEM -> 2 CTAs/SM, 0-way bank-conflict `g_h[4][64][72]` (contiguity + bf16x2/half2 stores!),
//     L2 cache-wave CTA swizzle, inline WHT-64 + inline MXF4_1T, 0 spills!
template <bool EMIT_FP16_ROT, bool EMIT_MXF4_1T, bool TWO_TERM = true>
__global__ __launch_bounds__(256, 2)
void hc_nvfp4_up_mix_prefill_kernel(
    const uint32_t*      __restrict__ M_q4_hi,    // [T_cur, R/8]  E2M1
    const uint8_t*       __restrict__ M_s1_hi,    // [T_cur, R/16] UE4M3
    const uint32_t*      __restrict__ M_q4_lo,    // [T_cur, R/8]  E2M1 (unused if !TWO_TERM)
    const uint8_t*       __restrict__ M_s1_lo,    // [T_cur, R/16] UE4M3 (unused if !TWO_TERM)
    const uint32_t*      __restrict__ W_up_q4,    // [4*H, R/8]    E2M1
    const uint8_t*       __restrict__ W_up_s1,    // [4*H, R/16]   UE4M3
    const float*         __restrict__ W_up_s2,    // [1]           FP32 (nullable -> 1.0f)
    const __nv_bfloat16* __restrict__ X,          // [T_cur, 4*H]  BF16 (L2-hot!)
    const float*         __restrict__ inv_rms,    // [T_cur, 4]    FP32
    const float*         __restrict__ gamma,      // [4*H]         FP32
    __nv_bfloat16*       __restrict__ Y_out,      // [T_cur, H]    BF16
    __half*              __restrict__ Y_rot,      // [T_cur, H]    FP16 (used if EMIT_FP16_ROT)
    uint32_t*            __restrict__ Y_mxf4_q4,  // [T_cur, H/8]  E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             __restrict__ Y_mxf4_s1,  // [T_cur, H/16] UE4M3 (used if EMIT_MXF4_1T)
    int T_cur, int H, int R
) {
    // L2 Cache-Wave CTA Swizzle: group kGroupT=4 consecutive token-tiles over the same i_base W_up slice!
    // Fast bit-shift path when gridDim.y % 4 == 0 (eliminates 110 SASS division instructions at T=4096!)
    int bx_ch = static_cast<int>(blockIdx.x);
    int by_tk = static_cast<int>(blockIdx.y);
    if (gridDim.x > 1 && gridDim.y > 1) {
        constexpr int kGroupT = 4;
        if ((gridDim.y & 3u) == 0u) {
            const int grp = by_tk >> 2;
            const int rem = (by_tk & 3) * static_cast<int>(gridDim.x) + bx_ch;
            bx_ch = rem >> 2;
            by_tk = (grp << 2) | (rem & 3);
        } else {
            const int linear = by_tk * static_cast<int>(gridDim.x) + bx_ch;
            const int ctas_per_grp = kGroupT * static_cast<int>(gridDim.x);
            const int grp = linear / ctas_per_grp;
            const int rem = linear - grp * ctas_per_grp;
            const int t_base_blk = grp * kGroupT;
            const int t_in_grp = min(kGroupT, static_cast<int>(gridDim.y) - t_base_blk);
            bx_ch = rem / t_in_grp;
            by_tk = t_base_blk + (rem - bx_ch * t_in_grp);
        }
    }

    const int i_base   = bx_ch * 64;
    const int tok_base = by_tk * 64;
    if (i_base >= H || tok_base >= T_cur) return;

    // 47.1 KB static SMEM -> GUARANTEED 2 CTAs/SM on RTX 5090!
    // g_h[4][64][72] (36,864 B <= 46,080 B): 72 half = 36 half2 -> exact 0-way bank conflict on writes & reads!
    constexpr int M_STAGES = TWO_TERM ? 1 : 2;
    union ShMem {
        struct {
            alignas(16) uint32_t w[2][4][64][16];    // 32,768 B (XOR-swizzled)
            alignas(16) uint32_t sw[2][4][64][2];    //  4,096 B
            alignas(16) uint32_t m_hi[M_STAGES][64][16];
            alignas(16) uint32_t sm_hi[M_STAGES][64][2];
            alignas(16) uint32_t m_lo[1][TWO_TERM ? 64 : 1][TWO_TERM ? 16 : 1];
            alignas(16) uint32_t sm_lo[1][TWO_TERM ? 64 : 1][TWO_TERM ? 2 : 1];
        } k;
        alignas(16) __half g_h[4][64][72];           // 36,864 B (exact 0-way bank conflict!)
    };
    __shared__ alignas(16) ShMem sh;
    __shared__ alignas(16) float sh_ir[64][4]; // 1,024 B
    __shared__ int sh_coord[2]; // [0]=i_base, [1]=tok_base -> frees 2 persistent regs across K-loop!

    if (threadIdx.x == 0) {
        sh_coord[0] = i_base;
        sh_coord[1] = tok_base;
    }
    if (threadIdx.x < 64) {
        const int tg = tok_base + static_cast<int>(threadIdx.x);
        if (tg < T_cur) {
            *reinterpret_cast<float4*>(&sh_ir[threadIdx.x][0]) = *reinterpret_cast<const float4*>(inv_rms + static_cast<size_t>(tg) * 4);
        } else {
            *reinterpret_cast<float4*>(&sh_ir[threadIdx.x][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    float dd[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            dd[mi][ni][0] = dd[mi][ni][1] = dd[mi][ni][2] = dd[mi][ni][3] = 0.0f;

    auto issue_m = [&]<int M_ST>(int k0) {
        const int tid_l     = static_cast<int>(threadIdx.x);
        const int tb_l      = sh_coord[1];
        const int r_u32     = R >> 3;
        const int r_s4      = R >> 6;
        const int w_r       = tid_l >> 2;
        const int w_c4      = (tid_l & 3) * 4;
        const int sw_c4     = w_c4 ^ ((w_r & 3) << 2);
        const int s_r       = tid_l >> 1;
        const int s_k       = tid_l & 1;
        const int tg_m      = tb_l + w_r;
        const int tg_m_safe = (tg_m < T_cur) ? tg_m : (T_cur - 1);
        const bool m_pred   = (tg_m < T_cur);
        const int k_u32     = (k0 >> 3) + w_c4;
        const int k_s4      = (k0 >> 6) + s_k;
        const uint32_t* M_s32_hi = reinterpret_cast<const uint32_t*>(M_s1_hi);
        hc_nvfp4_cp_async_cg_16_pred(
            &sh.k.m_hi[M_ST][w_r][sw_c4],
            M_q4_hi + static_cast<size_t>(tg_m_safe) * r_u32 + k_u32, m_pred);
        if (tid_l < 128) {
            const int tg_s = tb_l + s_r;
            sh.k.sm_hi[M_ST][s_r][s_k] = (tg_s < T_cur) ? __ldg(M_s32_hi + static_cast<size_t>(tg_s) * r_s4 + k_s4) : 0u;
        }
        if constexpr (TWO_TERM) {
            const uint32_t* M_s32_lo = reinterpret_cast<const uint32_t*>(M_s1_lo);
            hc_nvfp4_cp_async_cg_16_pred(
                &sh.k.m_lo[0][w_r][sw_c4],
                M_q4_lo + static_cast<size_t>(tg_m_safe) * r_u32 + k_u32, m_pred);
            if (tid_l < 128) {
                const int tg_s = tb_l + s_r;
                sh.k.sm_lo[0][s_r][s_k] = (tg_s < T_cur) ? __ldg(M_s32_lo + static_cast<size_t>(tg_s) * r_s4 + k_s4) : 0u;
            }
        }
        hc_nvfp4_cp_async_commit();
    };

    auto run_mma = [&]<int W_ST, int M_ST>() {
        const int warp_l  = static_cast<int>(threadIdx.x) >> 5;
        const int lane_l  = static_cast<int>(threadIdx.x) & 31;
        const int wt_l    = warp_l >> 2;
        const int s_l     = warp_l & 3;
        const int g_l     = lane_l >> 2;
        const int tl_l    = lane_l & 3;
        const int a_sub   = (lane_l >> 4) * 4;
        const int b_sub   = ((lane_l >> 3) & 1) * 4;
        const int m0_base = wt_l * 32;
        const int m1_base = wt_l * 32 + 16;
        const int a0_lr   = m0_base + (lane_l & 15);
        const int a1_lr   = m1_base + (lane_l & 15);
        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh * 8;
            const int a0_lc = (ko + a_sub) ^ ((a0_lr & 3) << 2);
            const int a1_lc = (ko + a_sub) ^ ((a1_lr & 3) << 2);
            {
                uint32_t a0_hi[4], a1_hi[4];
                const uint32_t aa0_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.m_hi[M_ST][a0_lr][a0_lc]));
                const uint32_t aa1_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.m_hi[M_ST][a1_lr][a1_lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0_hi[0]), "=r"(a0_hi[1]), "=r"(a0_hi[2]), "=r"(a0_hi[3]) : "r"(aa0_hi));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a1_hi[0]), "=r"(a1_hi[1]), "=r"(a1_hi[2]), "=r"(a1_hi[3]) : "r"(aa1_hi));
                const uint32_t sa0_hi = (tl_l == 0) ? sh.k.sm_hi[M_ST][m0_base + g_l][kh] : ((tl_l == 1) ? sh.k.sm_hi[M_ST][m0_base + g_l + 8][kh] : 0u);
                const uint32_t sa1_hi = (tl_l == 0) ? sh.k.sm_hi[M_ST][m1_base + g_l][kh] : ((tl_l == 1) ? sh.k.sm_hi[M_ST][m1_base + g_l + 8][kh] : 0u);
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int nr   = ni * 8 + g_l;
                    const int b_lr = ni * 8 + (lane_l & 7);
                    const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                    uint32_t b[2];
                    const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[W_ST][s_l][b_lr][b_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b[0]), "=r"(b[1]) : "r"(ab));
                    const uint32_t sb = (tl_l == 0) ? sh.k.sw[W_ST][s_l][nr][kh] : 0u;
                    hc_nvfp4_mma_m16n8k64(dd[0][ni], a0_hi, b, sa0_hi, sb);
                    hc_nvfp4_mma_m16n8k64(dd[1][ni], a1_hi, b, sa1_hi, sb);
                }
            }
        }
    };

    const int n_k128 = R >> 7;
    if constexpr (!TWO_TERM) {
        // 2-stage double-buffered W AND M -> ONLY 2 barriers for entire R=256!
        auto issue_both = [&]<int ST>(int k0) {
            const int tid_l     = static_cast<int>(threadIdx.x);
            const int ib_l      = sh_coord[0];
            const int tb_l      = sh_coord[1];
            const int r_u32     = R >> 3;
            const int r_s4      = R >> 6;
            const int w_r       = tid_l >> 2;
            const int w_c4      = (tid_l & 3) * 4;
            const int sw_c4     = w_c4 ^ ((w_r & 3) << 2);
            const int s_r       = tid_l >> 1;
            const int s_k       = tid_l & 1;
            const int tg_m      = tb_l + w_r;
            const int tg_m_safe = (tg_m < T_cur) ? tg_m : (T_cur - 1);
            const bool m_pred   = (tg_m < T_cur);
            const int k_u32     = (k0 >> 3) + w_c4;
            const int k_s4      = (k0 >> 6) + s_k;
            const uint32_t* M_s32_hi = reinterpret_cast<const uint32_t*>(M_s1_hi);
            const uint32_t* W_s32    = reinterpret_cast<const uint32_t*>(W_up_s1);
            hc_nvfp4_cp_async_cg_16_pred(
                &sh.k.m_hi[ST][w_r][sw_c4],
                M_q4_hi + static_cast<size_t>(tg_m_safe) * r_u32 + k_u32, m_pred);
            #pragma unroll
            for (int st_i = 0; st_i < 4; ++st_i) {
                hc_nvfp4_cp_async_cg_16(
                    &sh.k.w[ST][st_i][w_r][sw_c4],
                    W_up_q4 + static_cast<size_t>(st_i * H + ib_l + w_r) * r_u32 + k_u32);
            }
            if (tid_l < 128) {
                const int tg_s = tb_l + s_r;
                sh.k.sm_hi[ST][s_r][s_k] = (tg_s < T_cur) ? __ldg(M_s32_hi + static_cast<size_t>(tg_s) * r_s4 + k_s4) : 0u;
            }
            const int st0 = s_r >> 6;
            const int rr0 = s_r & 63;
            const int st1 = st0 + 2;
            sh.k.sw[ST][st0][rr0][s_k] = __ldg(W_s32 + static_cast<size_t>(st0 * H + ib_l + rr0) * r_s4 + k_s4);
            sh.k.sw[ST][st1][rr0][s_k] = __ldg(W_s32 + static_cast<size_t>(st1 * H + ib_l + rr0) * r_s4 + k_s4);
            hc_nvfp4_cp_async_commit();
        };

        issue_both.template operator()<0>(0);
        #pragma unroll 1
        for (int step = 0; step < n_k128; step += 2) {
            if (step + 1 < n_k128) {
                issue_both.template operator()<1>((step + 1) << 7);
                hc_nvfp4_cp_async_wait<1>();
            } else {
                hc_nvfp4_cp_async_wait<0>();
            }
            __syncthreads();
            run_mma.template operator()<0, 0>();

            if (step + 1 < n_k128) {
                if (step + 2 < n_k128) {
                    __syncthreads();
                    issue_both.template operator()<0>((step + 2) << 7);
                    hc_nvfp4_cp_async_wait<1>();
                } else {
                    hc_nvfp4_cp_async_wait<0>();
                }
                __syncthreads();
                run_mma.template operator()<1, 1>();
                if (step + 2 < n_k128) __syncthreads();
            }
        }
    } else {
        // TWO_TERM=true: 2-stage W (plain cp.async.cg, NO evict_first!) + 1-stage M_hi/lo -> 47.1 KB (2 CTAs/SM, 0 spills!)
        auto issue_w_rt = [&](int w_st, int k0) {
            const int tid_l = static_cast<int>(threadIdx.x);
            const int ib_l  = sh_coord[0];
            const int r_u32 = R >> 3;
            const int r_s4  = R >> 6;
            const int w_r   = tid_l >> 2;
            const int w_c4  = (tid_l & 3) * 4;
            const int sw_c4 = w_c4 ^ ((w_r & 3) << 2);
            const int s_r   = tid_l >> 1;
            const int s_k   = tid_l & 1;
            const int k_u32 = (k0 >> 3) + w_c4;
            const int k_s4  = (k0 >> 6) + s_k;
            const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_up_s1);
            #pragma unroll 1
            for (int st_i = 0; st_i < 4; ++st_i) {
                hc_nvfp4_cp_async_cg_16(
                    &sh.k.w[w_st][st_i][w_r][sw_c4],
                    W_up_q4 + static_cast<size_t>(st_i * H + ib_l + w_r) * r_u32 + k_u32);
            }
            const int st0 = s_r >> 6;
            const int rr0 = s_r & 63;
            const int st1 = st0 + 2;
            sh.k.sw[w_st][st0][rr0][s_k] = __ldg(W_s32 + static_cast<size_t>(st0 * H + ib_l + rr0) * r_s4 + k_s4);
            sh.k.sw[w_st][st1][rr0][s_k] = __ldg(W_s32 + static_cast<size_t>(st1 * H + ib_l + rr0) * r_s4 + k_s4);
            hc_nvfp4_cp_async_commit();
        };

        auto run_mma_2t_rt = [&](int w_st) {
            const int warp_l = static_cast<int>(threadIdx.x) >> 5;
            const int lane_l = static_cast<int>(threadIdx.x) & 31;
            const int wt_l   = warp_l >> 2;
            const int s_l    = warp_l & 3;
            const int g_l    = lane_l >> 2;
            const int tl_l   = lane_l & 3;
            const int a_sub  = (lane_l >> 4) * 4;
            const int b_sub  = ((lane_l >> 3) & 1) * 4;
            #pragma unroll 1
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int m_base = wt_l * 32 + mi * 16;
                    const int a_lr   = m_base + (lane_l & 15);
                    const int a_lc   = (ko + a_sub) ^ ((a_lr & 3) << 2);
                    uint32_t a_hi[4];
                    const uint32_t aa_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.m_hi[0][a_lr][a_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(aa_hi));
                    const uint32_t sa_hi = (tl_l == 0) ? sh.k.sm_hi[0][m_base + g_l][kh] : ((tl_l == 1) ? sh.k.sm_hi[0][m_base + g_l + 8][kh] : 0u);
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int nr   = ni * 8 + g_l;
                        const int b_lr = ni * 8 + (lane_l & 7);
                        const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                        uint32_t b[2];
                        const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[w_st][s_l][b_lr][b_lc]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b[0]), "=r"(b[1]) : "r"(ab));
                        const uint32_t sb = (tl_l == 0) ? sh.k.sw[w_st][s_l][nr][kh] : 0u;
                        hc_nvfp4_mma_m16n8k64(dd[mi][ni], a_hi, b, sa_hi, sb);
                    }
                    __syncwarp();
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int m_base = wt_l * 32 + mi * 16;
                    const int a_lr   = m_base + (lane_l & 15);
                    const int a_lc   = (ko + a_sub) ^ ((a_lr & 3) << 2);
                    uint32_t a_lo[4];
                    const uint32_t aa_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.m_lo[0][a_lr][a_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(aa_lo));
                    const uint32_t sa_lo = (tl_l == 0) ? sh.k.sm_lo[0][m_base + g_l][kh] : ((tl_l == 1) ? sh.k.sm_lo[0][m_base + g_l + 8][kh] : 0u);
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int nr   = ni * 8 + g_l;
                        const int b_lr = ni * 8 + (lane_l & 7);
                        const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                        uint32_t b[2];
                        const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[w_st][s_l][b_lr][b_lc]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b[0]), "=r"(b[1]) : "r"(ab));
                        const uint32_t sb = (tl_l == 0) ? sh.k.sw[w_st][s_l][nr][kh] : 0u;
                        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        hc_nvfp4_mma_m16n8k64(tmp, a_lo, b, sa_lo, sb);
                        dd[mi][ni][0] = fmaf(tmp[0], 0.0625f, dd[mi][ni][0]);
                        dd[mi][ni][1] = fmaf(tmp[1], 0.0625f, dd[mi][ni][1]);
                        dd[mi][ni][2] = fmaf(tmp[2], 0.0625f, dd[mi][ni][2]);
                        dd[mi][ni][3] = fmaf(tmp[3], 0.0625f, dd[mi][ni][3]);
                        __syncwarp();
                    }
                }
            }
        };

        issue_w_rt(0, 0);
        issue_m.template operator()<0>(0);
        hc_nvfp4_cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int step = 0; step < n_k128; ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            if (step + 1 < n_k128) issue_w_rt(nxt, (step + 1) << 7);
            run_mma_2t_rt(cur);
            if (step + 1 < n_k128) {
                __syncthreads();
                issue_m.template operator()<0>((step + 1) << 7);
                hc_nvfp4_cp_async_wait<0>();
                __syncthreads();
            }
        }
    }
    __syncthreads();

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int wt       = warp >> 2;
    const int s        = warp & 3;
    const int g        = lane >> 2;
    const int tl       = lane & 3;
    const int ib_epi   = sh_coord[0];
    const int tb_epi   = sh_coord[1];

    // Epilogue: 0-way bank-conflict contiguous __half2 sigmoid gate write into sh.g_h[4][64][72]!
    const float half_s2 = ((W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f) * 0.5f;
    const __half2 h_half = __float2half2_rn(0.5f);
    auto fast_sig2 = [&](float hx0, float hx1) -> __half2 {
        const __half2 in2 = __floats2half2_rn(hx0, hx1);
        uint32_t out_u;
        asm("tanh.approx.f16x2 %0, %1;" : "=r"(out_u) : "r"(*reinterpret_cast<const uint32_t*>(&in2)));
        return __hfma2(*reinterpret_cast<const __half2*>(&out_u), h_half, h_half);
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int tk0 = wt * 32 + mi * 16 + g;
        const int tk1 = tk0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int ch0 = ni * 8 + tl * 2;
            *reinterpret_cast<__half2*>(&sh.g_h[s][tk0][ch0]) = fast_sig2(dd[mi][ni][0] * half_s2, dd[mi][ni][1] * half_s2);
            *reinterpret_cast<__half2*>(&sh.g_h[s][tk1][ch0]) = fast_sig2(dd[mi][ni][2] * half_s2, dd[mi][ni][3] * half_s2);
        }
    }
    __syncthreads();

    // Readout + 4-stream mix + optional WHT-64 + optional inline MXF4_1T!
    // Uses L2::evict_first on streaming X so W_up (1.18 MB) stays 100% pinned in L2!
    const int H4 = 4 * H;
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    if constexpr (!EMIT_FP16_ROT) {
        // 128-bit Vectorized Epilogue: 8 lanes x 8 BF16 (uint4) = 64 ch = 128B coalesced X load + Y_out store!
        // 1-shuffle MXF4_1T quant + coalesced 32B Y_mxf4_q4 + 4B Y_mxf4_s1 (0 byte-scatter!)
        const int tok_in_w = lane >> 3; // 0..3 -> 4 tokens/pass x 2 passes = 8 tokens/warp
        const int sub      = lane & 7;  // 0..7 -> 8 channels/lane (16B!)
        const int ch8      = sub * 8;
        uint32_t* Y_s1_u32 = reinterpret_cast<uint32_t*>(Y_mxf4_s1);

        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int tk_loc = warp * 8 + pass * 4 + tok_in_w;
            const int tg     = tb_epi + tk_loc;
            const bool valid_tg = (tg < T_cur);
            const size_t xrow = static_cast<size_t>(valid_tg ? tg : 0) * H4 + ib_epi + ch8;

            // Issue ALL 4 streaming uint4 X loads upfront (4x MLP, evict_first!)
            uint4 xr[4];
            #pragma unroll
            for (int st_i = 0; st_i < 4; ++st_i) {
                xr[st_i] = valid_tg
                    ? ldg_stream_u4(reinterpret_cast<const uint4*>(X + xrow + static_cast<size_t>(st_i) * H), l2_pol)
                    : make_uint4(0u, 0u, 0u, 0u);
            }

            float yf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int st_i = 0; st_i < 4; ++st_i) {
                const float* gp = gamma + static_cast<size_t>(st_i) * H + ib_epi + ch8;
                const float4 gm0 = __ldg(reinterpret_cast<const float4*>(gp));
                const float4 gm1 = __ldg(reinterpret_cast<const float4*>(gp + 4));
                const uint4 gr = *reinterpret_cast<const uint4*>(&sh.g_h[st_i][tk_loc][ch8]);
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xr[st_i]);
                const auto* gv = reinterpret_cast<const __half2*>(&gr);
                const float ir = sh_ir[tk_loc][st_i];
                const float2 x0 = __bfloat1622float2(xv[0]), g0 = __half22float2(gv[0]);
                const float2 x1 = __bfloat1622float2(xv[1]), g1 = __half22float2(gv[1]);
                const float2 x2 = __bfloat1622float2(xv[2]), g2 = __half22float2(gv[2]);
                const float2 x3 = __bfloat1622float2(xv[3]), g3 = __half22float2(gv[3]);
                yf[0] = fmaf(x0.x * ir * gm0.x, g0.x, yf[0]);
                yf[1] = fmaf(x0.y * ir * gm0.y, g0.y, yf[1]);
                yf[2] = fmaf(x1.x * ir * gm0.z, g1.x, yf[2]);
                yf[3] = fmaf(x1.y * ir * gm0.w, g1.y, yf[3]);
                yf[4] = fmaf(x2.x * ir * gm1.x, g2.x, yf[4]);
                yf[5] = fmaf(x2.y * ir * gm1.y, g2.y, yf[5]);
                yf[6] = fmaf(x3.x * ir * gm1.z, g3.x, yf[6]);
                yf[7] = fmaf(x3.y * ir * gm1.w, g3.y, yf[7]);
            }

            uint4 y_out_u4;
            auto* yv = reinterpret_cast<__nv_bfloat162*>(&y_out_u4);
            yv[0] = __floats2bfloat162_rn(yf[0] * 0.25f, yf[1] * 0.25f);
            yv[1] = __floats2bfloat162_rn(yf[2] * 0.25f, yf[3] * 0.25f);
            yv[2] = __floats2bfloat162_rn(yf[4] * 0.25f, yf[5] * 0.25f);
            yv[3] = __floats2bfloat162_rn(yf[6] * 0.25f, yf[7] * 0.25f);
            if (valid_tg && Y_out != nullptr) {
                *reinterpret_cast<uint4*>(Y_out + static_cast<size_t>(tg) * H + ib_epi + ch8) = y_out_u4;
            }
            if constexpr (EMIT_MXF4_1T) {
                if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                    const float2 q0 = __bfloat1622float2(yv[0]), q1 = __bfloat1622float2(yv[1]);
                    const float2 q2 = __bfloat1622float2(yv[2]), q3 = __bfloat1622float2(yv[3]);
                    const float vq[8] = {q0.x, q0.y, q1.x, q1.y, q2.x, q2.y, q3.x, q3.y};
                    uint32_t q_hi, q_lo_unused;
                    uint8_t  s_hi, s_lo_unused;
                    hc_nvfp4_quant8_pair<false>(vq, q_hi, s_hi, q_lo_unused, s_lo_unused);
                    const uint32_t sp = hc_nvfp4_pack4_scales_even(s_hi, sub);
                    if (valid_tg) {
                        Y_mxf4_q4[static_cast<size_t>(tg) * (H >> 3) + (ib_epi >> 3) + sub] = q_hi;
                        if (sub == 0) {
                            Y_s1_u32[static_cast<size_t>(tg) * (H >> 6) + (ib_epi >> 6)] = sp;
                        }
                    }
                }
            }
        }
    } else {
        const int ch_l = lane * 2;
        float2 gm[4];
        #pragma unroll
        for (int st_i = 0; st_i < 4; ++st_i) {
            gm[st_i] = __ldg(reinterpret_cast<const float2*>(gamma + static_cast<size_t>(st_i) * H + ib_epi + ch_l));
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int tk_loc = warp * 8 + j;
            const int tg = tb_epi + tk_loc;
            if (tg < T_cur) {
                float a = 0.0f, b = 0.0f;
                const size_t xrow = static_cast<size_t>(tg) * H4 + ib_epi + ch_l;
                #pragma unroll
                for (int st_i = 0; st_i < 4; ++st_i) {
                    const uint32_t x_u32 = ldg_stream_u32(
                        reinterpret_cast<const uint32_t*>(X + xrow + static_cast<size_t>(st_i) * H), l2_pol);
                    const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(&x_u32);
                    const __half2 gv = *reinterpret_cast<const __half2*>(&sh.g_h[st_i][tk_loc][ch_l]);
                    const float2 xf = __bfloat1622float2(xv);
                    const float2 gf = __half22float2(gv);
                    const float ir  = sh_ir[tk_loc][st_i];
                    a = fmaf(xf.x * ir * gm[st_i].x, gf.x, a);
                    b = fmaf(xf.y * ir * gm[st_i].y, gf.y, b);
                }
                a *= 0.25f;
                b *= 0.25f;
                const size_t yoff = static_cast<size_t>(tg) * H + ib_epi + ch_l;
                const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
                if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + yoff) = y2;
                if (Y_rot != nullptr) {
                    float ra = a, rb = b;
                    hc_dyn_wht64_warp(ra, rb, lane);
                    *reinterpret_cast<__half2*>(Y_rot + yoff) = __floats2half2_rn(ra, rb);
                }
                if constexpr (EMIT_MXF4_1T) {
                    if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                        const size_t gid = static_cast<size_t>(tg) * (H >> 4) + static_cast<size_t>(ib_epi >> 4) + (lane >> 3);
                        hc_dyn_emit_mxf4_g16_lane8(y2, lane & 7, gid, Y_mxf4_q4, Y_mxf4_s1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Wave 5B6 — Blackwell `sm_120a` High-Occupancy NVFP4 Dynamic HC Decode Kernels
//   Target: Cut 80x cold-L2 NVFP4-HC (`H=2048, R=256`) decode across T=1,8,16,32:
//     - Streaming `W_down`/`W_up`/`W_inj` via `L1::no_allocate + L2::evict_first`
//       (`LDG.E.NA.128.CONSTANT`) so `X`, `block_out`, `gamma`, `M_down` stay L1-hot!
//     - T==1 Stage 1 (`132/128` CTAs x `256T`): `W_inj` at `bx=0..3` (zero tail!),
//       2 rows/CTA `W_down` (2x X/WB/RMS reuse, 2x MLP upfront, 1 single wave on 170 SMs!).
//     - T==1 Stage 2 (`256` CTAs x `128T` for `!MXF4`, `128` CTAs x `128T` for `MXF4`):
//       vectorized 128-bit `M_down` load, 2 barriers total, coalesced `X` WB + `Y_out`.
//     - Small-T (`2 <= T <= 32`) Stage 1 (`dim3(8/9, 32)` = `256/288` CTAs x `256T`):
//       `BM_W=32, SK=32` -> ZERO K-loop (1 single K=256 step!), 1x `LDG.E.NA.128` per
//       thread, 2x less redundant X-quant, coalesced `float4` `STG.CG.128`/`LDG.CG.128`
//       turnstile + warp-shuffle stream reduction + coalesced `uint2` `M_down` stores!
//     - Small-T (`2 <= T <= 32`) Stage 2 (`256` CTAs x `256T` for `!MXF4`, `128` CTAs
//       x `256T` for `MXF4`): eliminates uncoalesced 16-bit strided `X` WB completely
//       with coalesced `bf16x2` loads/stores + in-register warp-shuffle 4-stream mix
//       and ONLY 2 `__syncthreads()`!
//   Toggle: `OPTC_USE_W5B6_HC_DECODE` (default `true`; `=0` runs exact WT-5A2 baseline).
// ============================================================================
inline bool optc_use_w5b6_hc_decode() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W5B6_HC_DECODE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

#ifndef OPTC_USE_W8A2_T32_HELPER_DEFINED
#define OPTC_USE_W8A2_T32_HELPER_DEFINED
inline bool optc_use_w8a2_t32() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W8A2_T32");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8a2_dense() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8a2_t32()) return false;
        const char* v = std::getenv("OPTC_W8A2_DENSE");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8a2_hc() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8a2_t32()) return false;
        const char* v = std::getenv("OPTC_W8A2_HC");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w8a2_moe() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w8a2_t32()) return false;
        const char* v = std::getenv("OPTC_W8A2_MOE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

#ifndef OPTC_USE_W10C_HELPERS_DEFINED
#define OPTC_USE_W10C_HELPERS_DEFINED
inline bool optc_use_w10c_shared_swiglu() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_SHARED_SWIGLU");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w10c_dense_preq() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_DENSE_PREQ");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w10c_hc_moe_fuse() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_HC_MOE_FUSE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w10c_qsa_s1() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_QSA_S1");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

struct HcDeferredMoeWb {
    const float*         moe_y_f32  = nullptr; // [T, 2048] FP32 L2-hot MoE output (`ws.y_f32`)
    const __nv_bfloat16* moe_y_bf16 = nullptr; // [T, 2048] BF16 prefill MoE output (`moe_out_slots`)
    const __nv_bfloat16* shared_out = nullptr; // [T, 2048] BF16 shared expert output (`dY_sh`)
    const __nv_bfloat16* mlp_x_in   = nullptr; // [T, 2048] BF16 MLP input (`dY_in`) for shared gate dot
    const __nv_bfloat16* w_sh_gate  = nullptr; // [2048]    BF16 shared expert gate weight (nullable)
    const float*         prev_inj   = nullptr; // [T, 4]    FP32 previous layer MLP HC inj
    const float*         precomputed_gsh = nullptr; // [T]  FP32 optional router-fused sigmoid(dot(mlp_x_in, w_sh_gate))
    bool active() const { return (moe_y_f32 != nullptr || moe_y_bf16 != nullptr) && shared_out != nullptr && prev_inj != nullptr; }
};

__device__ __forceinline__ uint4 hc_w5b6_ldg_na_u4(const uint4* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t hc_w5b6_ldg_na_u32(const uint32_t* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint16_t hc_w5b6_ldg_na_u16(const uint16_t* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float4 hc_w5b6_ldg_cg_f4(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ void hc_w5b6_stg_cg_f4(float* ptr, const float4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *reinterpret_cast<float4*>(ptr) = v;
#endif
}

__device__ __forceinline__ void hc_w5b6_stg_cg_f32(float* ptr, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ float2 hc_w5b6_bf162_to_f2(uint32_t raw) {
    return make_float2(__uint_as_float(raw << 16), __uint_as_float(raw & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t hc_w5b6_quant_e2m1x4_nodeq(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    unsigned short packed_u16;
    asm("{ .reg .b8 __b0, __b1;                             \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1;        \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3;        \n"
        "  mov.b16 %0, {__b0, __b1};                       }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return static_cast<uint32_t>(packed_u16);
#else
    return hc_nvfp4_quant_e2m1x2_nodeq(v0, v1) | (hc_nvfp4_quant_e2m1x2_nodeq(v2, v3) << 8);
#endif
}

template <bool TWO_TERM>
__device__ __forceinline__ void hc_w5b6_quant8_pair(
    const float (&v)[8],
    uint32_t& out_q4_hi, uint8_t& out_s1_hi,
    uint32_t& out_q4_lo, uint8_t& out_s1_lo
) {
    float ax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                     fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 2));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_hi(sc_raw);
    const float sc_hi  = static_cast<float>(fp8_hi);
    const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;
    out_s1_hi = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);

    if constexpr (TWO_TERM) {
        float d0, d1, d2, d3, d4, d5, d6, d7;
        const uint32_t b0 = hc_nvfp4_quant_e2m1x2_hw(v[0] * inv_hi, v[1] * inv_hi, d0, d1);
        const uint32_t b1 = hc_nvfp4_quant_e2m1x2_hw(v[2] * inv_hi, v[3] * inv_hi, d2, d3);
        const uint32_t b2 = hc_nvfp4_quant_e2m1x2_hw(v[4] * inv_hi, v[5] * inv_hi, d4, d5);
        const uint32_t b3 = hc_nvfp4_quant_e2m1x2_hw(v[6] * inv_hi, v[7] * inv_hi, d6, d7);
        out_q4_hi = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

        constexpr float kResScale = 16.0f;
        const float r0 = (v[0] - d0 * sc_hi) * kResScale;
        const float r1 = (v[1] - d1 * sc_hi) * kResScale;
        const float r2 = (v[2] - d2 * sc_hi) * kResScale;
        const float r3 = (v[3] - d3 * sc_hi) * kResScale;
        const float r4 = (v[4] - d4 * sc_hi) * kResScale;
        const float r5 = (v[5] - d5 * sc_hi) * kResScale;
        const float r6 = (v[6] - d6 * sc_hi) * kResScale;
        const float r7 = (v[7] - d7 * sc_hi) * kResScale;
        float ar = fmaxf(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))),
                         fmaxf(fmaxf(fabsf(r4), fabsf(r5)), fmaxf(fabsf(r6), fabsf(r7))));
        ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 1, 2));

        const float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        const __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
        const float inv_lo = (ar > 0.0f) ? (1.0f / static_cast<float>(fp8_lo)) : 0.0f;
        out_s1_lo = (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);

        const uint32_t l01 = hc_w5b6_quant_e2m1x4_nodeq(r0 * inv_lo, r1 * inv_lo, r2 * inv_lo, r3 * inv_lo);
        const uint32_t l23 = hc_w5b6_quant_e2m1x4_nodeq(r4 * inv_lo, r5 * inv_lo, r6 * inv_lo, r7 * inv_lo);
        out_q4_lo = l01 | (l23 << 16);
    } else {
        const uint32_t h01 = hc_w5b6_quant_e2m1x4_nodeq(v[0] * inv_hi, v[1] * inv_hi, v[2] * inv_hi, v[3] * inv_hi);
        const uint32_t h23 = hc_w5b6_quant_e2m1x4_nodeq(v[4] * inv_hi, v[5] * inv_hi, v[6] * inv_hi, v[7] * inv_hi);
        out_q4_hi = h01 | (h23 << 16);
        out_q4_lo = 0u;
        out_s1_lo = 0u;
    }
}

// ----------------------------------------------------------------------------
// W5B6 Kernel D1 (T == 1, H == 2048, R == 256):
//   - Grid: `132` CTAs (HAS_INJ) or `128` CTAs (!HAS_INJ) x `256` threads.
//   - Single-wave on 170-SM RTX 5090 (ZERO tail wave!), `W_inj` launched FIRST
//     at `bx=0..3` so 16 KB `W_inj` CTAs start at cycle 0!
//   - 2 rows/CTA for `W_down`: 2x X/block_out/gamma/RMS reuse + 2x upfront
//     `LDG.E.NA.128.CONSTANT` (zero L1 pollution!).
// ----------------------------------------------------------------------------
template <bool DO_WRITEBACK, bool HAS_INJ>
__global__ __launch_bounds__(256, 4)
void hc_w5b6_t1_rms_down_inj_kernel(
    const __nv_bfloat16* __restrict__ X,           // [1, 8192] BF16 (READ-ONLY)
    const __nv_bfloat16* __restrict__ block_out,   // [1, 2048] BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,    // [1, 4]    FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,       // [8192]    FP32
    const uint32_t*      __restrict__ W_down_q4,   // [256, 1024] E2M1
    const uint8_t*       __restrict__ W_down_s1,   // [256, 512]  UE4M3
    const float*         __restrict__ W_down_s2,   // [1]         FP32 (nullable -> 1.0f)
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 8192]   BF16 (unused if !HAS_INJ)
    __nv_bfloat16*       __restrict__ M_down,      // [1, 256]    BF16
    float*               __restrict__ Inj_out,     // [1, 4]      FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out, // [1, 4]      FP32 (written by bx == 0)
    float eps
) {
    const int bx   = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 warps/stream -> 64 threads/stream)
    const int warp = tid >> 5;
    const int s    = warp >> 1;   // 0..3 -> stream
    const int lane = tid & 31;
    const int lt64 = ((warp & 1) << 5) | lane; // 0..63 within stream
    const int base_s = s * 2048;
    const int ch0    = lt64 * 32; // 0, 32, ..., 2016
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float ws = 0.0f;
    if constexpr (DO_WRITEBACK) {
        ws = 2.0f / (1.0f + __expf(-__ldg(prev_inj + s)));
    }

    __shared__ float sh_ss[8];
    __shared__ float sh_dot0[8];
    __shared__ float sh_dot1[8];

    if constexpr (HAS_INJ) {
        if (bx < 4) {
            const int r = bx;
            const __nv_bfloat16* wr = W_inj + static_cast<size_t>(r) * 8192 + base_s + ch0;
            const uint4 w0 = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(wr),      l2_pol);
            const uint4 w1 = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(wr + 8),  l2_pol);
            const uint4 w2 = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(wr + 16), l2_pol);
            const uint4 w3 = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(wr + 24), l2_pol);

            float ss = 0.0f;
            float dot = 0.0f;
            auto proc8 = [&](int off, const uint4& wr8) {
                const uint4 xr = __ldg(reinterpret_cast<const uint4*>(X + base_s + ch0 + off));
                uint4 br = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (DO_WRITEBACK) {
                    br = __ldg(reinterpret_cast<const uint4*>(block_out + ch0 + off));
                }
                const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + ch0 + off));
                const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + ch0 + off + 4));
                const uint32_t xu[4] = {xr.x, xr.y, xr.z, xr.w};
                const uint32_t bu[4] = {br.x, br.y, br.z, br.w};
                const uint32_t wu[4] = {wr8.x, wr8.y, wr8.z, wr8.w};
                const float ga[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 xf = hc_w5b6_bf162_to_f2(xu[p]);
                    if constexpr (DO_WRITEBACK) {
                        const float2 bf = hc_w5b6_bf162_to_f2(bu[p]);
                        const __nv_bfloat162 nx = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
                        xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&nx));
                    }
                    ss = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss));
                    const float2 wf = hc_w5b6_bf162_to_f2(wu[p]);
                    dot = fmaf(xf.x * ga[p * 2 + 0], wf.x, fmaf(xf.y * ga[p * 2 + 1], wf.y, dot));
                }
            };
            proc8(0,  w0);
            proc8(8,  w1);
            proc8(16, w2);
            proc8(24, w3);

            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                ss  += __shfl_down_sync(0xffffffffu, ss,  o);
                dot += __shfl_down_sync(0xffffffffu, dot, o);
            }
            if (lane == 0) {
                sh_ss[warp]   = ss;
                sh_dot0[warp] = dot;
            }
            __syncthreads();
            if (tid == 0) {
                float total = 0.0f;
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const float ir = rsqrtf((sh_ss[st * 2] + sh_ss[st * 2 + 1]) * (1.0f / 2048.0f) + eps);
                    if (bx == 0 && inv_rms_out != nullptr) inv_rms_out[st] = ir;
                    total = fmaf(sh_dot0[st * 2] + sh_dot0[st * 2 + 1], ir, total);
                }
                Inj_out[r] = total * 0.25f;
            }
            return;
        }
    }

    const int pair_idx = HAS_INJ ? (bx - 4) : bx;
    const int r0 = pair_idx * 2;

    // Issue BOTH rows' streaming weight loads upfront -> 2x MLP, L1::no_allocate + L2::evict_first!
    const size_t q_off0 = static_cast<size_t>(r0) * 1024 + static_cast<size_t>(s) * 256 + lt64 * 4;
    const size_t s_off0 = static_cast<size_t>(r0) * 512  + static_cast<size_t>(s) * 128 + lt64 * 2;
    const uint4    wq0  = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_down_q4 + q_off0),        l2_pol);
    const uint4    wq1  = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_down_q4 + q_off0 + 1024), l2_pol);
    const uint16_t wsc0 = hc_w5b6_ldg_na_u16(reinterpret_cast<const uint16_t*>(W_down_s1 + s_off0),       l2_pol);
    const uint16_t wsc1 = hc_w5b6_ldg_na_u16(reinterpret_cast<const uint16_t*>(W_down_s1 + s_off0 + 512), l2_pol);

    float ss   = 0.0f;
    float dot0 = 0.0f;
    float dot1 = 0.0f;

    auto proc_g16_pair = [&](int c_off,
                             uint32_t q0_lo, uint32_t q0_hi, uint8_t s0_b,
                             uint32_t q1_lo, uint32_t q1_hi, uint8_t s1_b) {
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X + base_s + c_off));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(X + base_s + c_off + 8));
        uint4 b0 = make_uint4(0u, 0u, 0u, 0u), b1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (DO_WRITEBACK) {
            b0 = __ldg(reinterpret_cast<const uint4*>(block_out + c_off));
            b1 = __ldg(reinterpret_cast<const uint4*>(block_out + c_off + 8));
        }
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + c_off));
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + c_off + 4));
        const float4 g2 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + c_off + 8));
        const float4 g3 = __ldg(reinterpret_cast<const float4*>(gamma + base_s + c_off + 12));

        __half2 xh[8], wh[8];
        auto cvt_pair = [&](uint32_t xr_u, uint32_t br_u, float gx, float gy) -> __half2 {
            float2 xf = hc_w5b6_bf162_to_f2(xr_u);
            if constexpr (DO_WRITEBACK) {
                const float2 bf = hc_w5b6_bf162_to_f2(br_u);
                const __nv_bfloat162 nx = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
                xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&nx));
            }
            ss = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss));
            return __floats2half2_rn(xf.x * gx, xf.y * gy);
        };
        xh[0] = cvt_pair(x0.x, b0.x, g0.x, g0.y);
        xh[1] = cvt_pair(x0.y, b0.y, g0.z, g0.w);
        xh[2] = cvt_pair(x0.z, b0.z, g1.x, g1.y);
        xh[3] = cvt_pair(x0.w, b0.w, g1.z, g1.w);
        xh[4] = cvt_pair(x1.x, b1.x, g2.x, g2.y);
        xh[5] = cvt_pair(x1.y, b1.y, g2.z, g2.w);
        xh[6] = cvt_pair(x1.z, b1.z, g3.x, g3.y);
        xh[7] = cvt_pair(x1.w, b1.w, g3.z, g3.w);

        hc_nvfp4_decode_e2m1x16_u32pair_to_h2(q0_lo, q0_hi, wh);
        dot0 = fmaf(hc_nvfp4_dot8_h2(wh, xh), hc_nvfp4_decode_ue4m3(s0_b), dot0);
        hc_nvfp4_decode_e2m1x16_u32pair_to_h2(q1_lo, q1_hi, wh);
        dot1 = fmaf(hc_nvfp4_dot8_h2(wh, xh), hc_nvfp4_decode_ue4m3(s1_b), dot1);
    };

    proc_g16_pair(ch0,      wq0.x, wq0.y, static_cast<uint8_t>(wsc0 & 0xFFu), wq1.x, wq1.y, static_cast<uint8_t>(wsc1 & 0xFFu));
    proc_g16_pair(ch0 + 16, wq0.z, wq0.w, static_cast<uint8_t>(wsc0 >> 8),    wq1.z, wq1.w, static_cast<uint8_t>(wsc1 >> 8));

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss   += __shfl_down_sync(0xffffffffu, ss,   o);
        dot0 += __shfl_down_sync(0xffffffffu, dot0, o);
        dot1 += __shfl_down_sync(0xffffffffu, dot1, o);
    }

    if (lane == 0) {
        sh_ss[warp]   = ss;
        sh_dot0[warp] = dot0;
        sh_dot1[warp] = dot1;
    }
    __syncthreads();

    if (tid == 0) {
        float tot0 = 0.0f, tot1 = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float ir = rsqrtf((sh_ss[st * 2] + sh_ss[st * 2 + 1]) * (1.0f / 2048.0f) + eps);
            if (bx == 0 && inv_rms_out != nullptr) inv_rms_out[st] = ir;
            tot0 = fmaf(sh_dot0[st * 2] + sh_dot0[st * 2 + 1], ir, tot0);
            tot1 = fmaf(sh_dot1[st * 2] + sh_dot1[st * 2 + 1], ir, tot1);
        }
        const float s2_q = ((W_down_s2 != nullptr) ? __ldg(W_down_s2) : 1.0f) * 0.25f;
        const float sc0  = tot0 * s2_q;
        const float sc1  = tot1 * s2_q;
        const float m0   = sc0 / (1.0f + __expf(-sc0));
        const float m1   = sc1 / (1.0f + __expf(-sc1));
        *reinterpret_cast<__nv_bfloat162*>(M_down + r0) = __floats2bfloat162_rn(m0, m1);
    }
}

// ----------------------------------------------------------------------------
// W5B6 Kernel D2A (T == 1, !EMIT_FP16_ROT && !EMIT_MXF4_1T, H == 2048, R == 256):
//   - Grid: `256` CTAs (`H >> 3`) x `128` threads (4 warps = 1 warp/stream).
//   - 100% of 170 SMs busy in 1 wave! 2x upfront `LDG.E.NA.128`, 128-bit `M_down`
//     load, warp-private `sh_g[s]` -> ONLY 2 `__syncthreads()`, coalesced `X` WB!
// ----------------------------------------------------------------------------
template <bool DO_WRITEBACK>
__global__ __launch_bounds__(128, 6)
void hc_w5b6_t1_up_mix_wb_256cta_kernel(
    __nv_bfloat16*       __restrict__ X,          // [1, 8192] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out,  // [1, 2048] BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,   // [1, 4]    FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ inv_rms,    // [1, 4]    FP32
    const float*         __restrict__ gamma,      // [8192]    FP32
    const __nv_bfloat16* __restrict__ M_down,     // [1, 256]  BF16
    const uint32_t*      __restrict__ W_up_q4,    // [8192, 32] E2M1
    const uint8_t*       __restrict__ W_up_s1,    // [8192, 16] UE4M3
    const float*         __restrict__ W_up_s2,    // [1]        FP32 (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_out       // [1, 2048]  BF16
) {
    const int i_base = static_cast<int>(blockIdx.x) * 8;
    const int tid    = threadIdx.x; // 0..127 (4 warps = 4 streams)
    const int s      = tid >> 5;    // 0..3 -> stream
    const int lane   = tid & 31;
    const int r_sub  = lane >> 3;   // 0..3 -> 4 rows/pass x 2 passes = 8 rows
    const int hl     = lane & 7;    // 0..7 -> 2 g16 groups = 32 elems
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ alignas(16) __half2 sh_m[128]; // 512 B
    __shared__ alignas(16) float   sh_g[4][8];
    __shared__ alignas(16) float   sh_y[4][8];

    const int row_base = s * 2048 + i_base;
    const int r0 = row_base + r_sub;
    const int r1 = row_base + 4 + r_sub;
    const uint4    wq0  = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(r0) * 32 + hl * 4), l2_pol);
    const uint4    wq1  = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(r1) * 32 + hl * 4), l2_pol);
    const uint16_t wsc0 = hc_w5b6_ldg_na_u16(reinterpret_cast<const uint16_t*>(W_up_s1 + static_cast<size_t>(r0) * 16 + hl * 2), l2_pol);
    const uint16_t wsc1 = hc_w5b6_ldg_na_u16(reinterpret_cast<const uint16_t*>(W_up_s1 + static_cast<size_t>(r1) * 16 + hl * 2), l2_pol);

    // Vectorized 128-bit M_down load (32 threads x 8 BF16 = all 256 elems!)
    if (tid < 32) {
        const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(M_down + tid * 8));
        sh_m[tid * 4 + 0] = __float22half2_rn(hc_w5b6_bf162_to_f2(mraw.x));
        sh_m[tid * 4 + 1] = __float22half2_rn(hc_w5b6_bf162_to_f2(mraw.y));
        sh_m[tid * 4 + 2] = __float22half2_rn(hc_w5b6_bf162_to_f2(mraw.z));
        sh_m[tid * 4 + 3] = __float22half2_rn(hc_w5b6_bf162_to_f2(mraw.w));
    }
    __syncthreads();

    __half2 mh0[8], mh1[8];
    const int m_off = hl * 16;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        mh0[q] = sh_m[m_off + q];
        mh1[q] = sh_m[m_off + 8 + q];
    }

    auto eval_row = [&](int ch, const uint4& wq, uint16_t wsc) {
        __half2 wh[8];
        hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq.x, wq.y, wh);
        float acc = hc_nvfp4_dot8_h2(wh, mh0) * hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc & 0xFFu));
        hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq.z, wq.w, wh);
        acc = fmaf(hc_nvfp4_dot8_h2(wh, mh1), hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc >> 8)), acc);
        acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
        acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
        acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);
        if (hl == 0) sh_g[s][ch] = acc;
    };
    eval_row(r_sub,     wq0, wsc0);
    eval_row(4 + r_sub, wq1, wsc1);
    __syncwarp();

    // Warp-parallel coalesced 16B X load/WB/store (all 4 streams concurrently, NO barrier needed before!)
    if (lane < 4) {
        const int ch0 = lane * 2;
        const int r   = row_base + ch0;
        const float ir = __ldg(inv_rms + s);
        const float s2 = (W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f;
        const float2 gm = __ldg(reinterpret_cast<const float2*>(gamma + r));
        float2 xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(X + r));
        if constexpr (DO_WRITEBACK) {
            const float ws = 2.0f / (1.0f + __expf(-__ldg(prev_inj + s)));
            const float2 bf = hc_w5b6_bf162_to_f2(__ldg(reinterpret_cast<const uint32_t*>(block_out + i_base + ch0)));
            const __nv_bfloat162 nx = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
            *reinterpret_cast<__nv_bfloat162*>(X + r) = nx;
            xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&nx));
        }
        sh_y[s][ch0]     = (xf.x * ir * gm.x) / (1.0f + __expf(-(sh_g[s][ch0]     * s2)));
        sh_y[s][ch0 + 1] = (xf.y * ir * gm.y) / (1.0f + __expf(-(sh_g[s][ch0 + 1] * s2)));
    }
    __syncthreads();

    if (tid < 4 && Y_out != nullptr) {
        const int c0 = tid * 2;
        const float a = (sh_y[0][c0]     + sh_y[1][c0]     + sh_y[2][c0]     + sh_y[3][c0])     * 0.25f;
        const float b = (sh_y[0][c0 + 1] + sh_y[1][c0 + 1] + sh_y[2][c0 + 1] + sh_y[3][c0 + 1]) * 0.25f;
        *reinterpret_cast<__nv_bfloat162*>(Y_out + i_base + c0) = __floats2bfloat162_rn(a, b);
    }
}

// ----------------------------------------------------------------------------
// W5B6 Kernel D2B (T == 1, !EMIT_FP16_ROT && EMIT_MXF4_1T, H == 2048, R == 256):
//   - Grid: `128` CTAs (`H >> 4`) x `128` threads (4 warps = 1 warp/stream).
//   - 4x upfront `LDG.E.NA.128`, 128-bit `M_down` load, ONLY 2 barriers, coalesced
//     32B `X` WB + `Y_out` + inline g16 MXF4_1T!
// ----------------------------------------------------------------------------
template <bool DO_WRITEBACK>
__global__ __launch_bounds__(128, 6)
void hc_w5b6_t1_up_mix_wb_128cta_mxf4_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float*         __restrict__ prev_inj,
    const float*         __restrict__ inv_rms,
    const float*         __restrict__ gamma,
    const __nv_bfloat16* __restrict__ M_down,
    const uint32_t*      __restrict__ W_up_q4,
    const uint8_t*       __restrict__ W_up_s1,
    const float*         __restrict__ W_up_s2,
    __nv_bfloat16*       __restrict__ Y_out,
    uint32_t*            __restrict__ Y_mxf4_q4,
    uint8_t*             __restrict__ Y_mxf4_s1
) {
    const int i_base = static_cast<int>(blockIdx.x) * 16;
    const int tid    = threadIdx.x;
    const int s      = tid >> 5;
    const int lane   = tid & 31;
    const int r_sub  = lane >> 3;
    const int hl     = lane & 7;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ alignas(16) __half2 sh_m[128];
    __shared__ alignas(16) float   sh_g[4][16];
    __shared__ alignas(16) float   sh_y[4][16];

    const int row_base = s * 2048 + i_base;
    uint4    wq[4];
    uint16_t wsc[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = row_base + p * 4 + r_sub;
        wq[p]  = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(r) * 32 + hl * 4), l2_pol);
        wsc[p] = hc_w5b6_ldg_na_u16(reinterpret_cast<const uint16_t*>(W_up_s1 + static_cast<size_t>(r) * 16 + hl * 2), l2_pol);
    }

    if (tid < 32) {
        const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(M_down + tid * 8));
        sh_m[tid * 4 + 0] = __float22half2_rn(hc_w5b6_bf162_to_f2(mraw.x));
        sh_m[tid * 4 + 1] = __float22half2_rn(hc_w5b6_bf162_to_f2(mraw.y));
        sh_m[tid * 4 + 2] = __float22half2_rn(hc_w5b6_bf162_to_f2(mraw.z));
        sh_m[tid * 4 + 3] = __float22half2_rn(hc_w5b6_bf162_to_f2(mraw.w));
    }
    __syncthreads();

    __half2 mh0[8], mh1[8];
    const int m_off = hl * 16;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        mh0[q] = sh_m[m_off + q];
        mh1[q] = sh_m[m_off + 8 + q];
    }

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        __half2 wh[8];
        hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq[p].x, wq[p].y, wh);
        float acc = hc_nvfp4_dot8_h2(wh, mh0) * hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc[p] & 0xFFu));
        hc_nvfp4_decode_e2m1x16_u32pair_to_h2(wq[p].z, wq[p].w, wh);
        acc = fmaf(hc_nvfp4_dot8_h2(wh, mh1), hc_nvfp4_decode_ue4m3(static_cast<uint8_t>(wsc[p] >> 8)), acc);
        acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
        acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
        acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);
        if (hl == 0) sh_g[s][p * 4 + r_sub] = acc;
    }
    __syncwarp();

    if (lane < 8) {
        const int ch0 = lane * 2;
        const int r   = row_base + ch0;
        const float ir = __ldg(inv_rms + s);
        const float s2 = (W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f;
        const float2 gm = __ldg(reinterpret_cast<const float2*>(gamma + r));
        float2 xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(X + r));
        if constexpr (DO_WRITEBACK) {
            const float ws = 2.0f / (1.0f + __expf(-__ldg(prev_inj + s)));
            const float2 bf = hc_w5b6_bf162_to_f2(__ldg(reinterpret_cast<const uint32_t*>(block_out + i_base + ch0)));
            const __nv_bfloat162 nx = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
            *reinterpret_cast<__nv_bfloat162*>(X + r) = nx;
            xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&nx));
        }
        sh_y[s][ch0]     = (xf.x * ir * gm.x) / (1.0f + __expf(-(sh_g[s][ch0]     * s2)));
        sh_y[s][ch0 + 1] = (xf.y * ir * gm.y) / (1.0f + __expf(-(sh_g[s][ch0 + 1] * s2)));
    }
    __syncthreads();

    if (tid < 8) {
        const int c0 = tid * 2;
        const float a = (sh_y[0][c0]     + sh_y[1][c0]     + sh_y[2][c0]     + sh_y[3][c0])     * 0.25f;
        const float b = (sh_y[0][c0 + 1] + sh_y[1][c0 + 1] + sh_y[2][c0 + 1] + sh_y[3][c0 + 1]) * 0.25f;
        const __nv_bfloat162 y2 = __floats2bfloat162_rn(a, b);
        if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + i_base + c0) = y2;
        if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
            hc_nvfp4_emit_mxf4_g16_masked(y2, tid, static_cast<size_t>(blockIdx.x), 0x000000FFu, true, Y_mxf4_q4, Y_mxf4_s1);
        }
    }
}

// ----------------------------------------------------------------------------
// W5B6 Kernel S1 (Small-T 2 <= T <= 32, H == 2048, R == 256):
//   - Grid: `dim3(8 + (HAS_INJ ? 1 : 0), 32)` = `256 / 288` CTAs x `256` threads!
//   - `BM_W = 32` rows/CTA, `SK = 32` (`k_per_cta = 256` -> ZERO K-loop!).
//   - 1 single `LDG.E.NA.128.CONSTANT` per thread for `W_down` overlapped with
//     8-warp inline X-quant (`1/2/4` passes for `T=8/16/32`)!
//   - Coalesced 128-bit `STG.E.CG.128` / `LDG.E.CG.128` turnstile + warp-shuffle
//     stream reduction + coalesced `uint2` (`4x BF16`) `M_down` stores!
// ----------------------------------------------------------------------------
template <bool DO_WRITEBACK, bool HAS_INJ, int T_MAX, bool TWO_TERM = true>
__global__ __launch_bounds__(256, (T_MAX <= 16) ? 3 : 2)
void hc_w5b6_small_t_rms_down_inj_kernel(
    const __nv_bfloat16* __restrict__ X,            // [T, 8192] BF16 (READ-ONLY)
    const __nv_bfloat16* __restrict__ block_out,    // [T, 2048] BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,     // [T, 4]    FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,        // [8192]    FP32
    const uint32_t*      __restrict__ W_down_q4,    // [256, 1024] E2M1
    const uint8_t*       __restrict__ W_down_s1,    // [256, 512]  UE4M3
    const float*         __restrict__ W_down_s2,    // [1]         FP32 (nullable -> 1.0f)
    const __nv_bfloat16* __restrict__ W_inj,        // [4, 8192]   BF16 (unused if !HAS_INJ)
    float*               __restrict__ partial_down, // [8, 32, T_MAX, 32] FP32
    float*               __restrict__ partial_inj,  // [32, T_MAX, 4]     FP32 (unused if !HAS_INJ)
    float*               __restrict__ ss_part,      // [9, 32, T_MAX]     FP32
    __nv_bfloat16*       __restrict__ M_down,       // [T, 256]           BF16
    float*               __restrict__ Inj_out,      // [T, 4]             FP32 (unused if !HAS_INJ)
    float*               __restrict__ inv_rms_out,  // [T, 4]             FP32 (written by bx == 0)
    uint32_t*            __restrict__ sk_done,      // [9]                self-resetting turnstile
    int T, float eps
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int SK        = 32;
    constexpr int N_TILES   = T_MAX / 8;  // 1, 2, or 4
    constexpr int PASSES_8W = T_MAX / 8;  // 1, 2, or 4 (8 warps = 8 tokens/pass!)
    constexpr int TK_MASK   = T_MAX - 1;
    constexpr int RR_SH     = (T_MAX == 32) ? 5 : ((T_MAX == 16) ? 4 : 3);
    constexpr int M_TILES_INJ = (T_MAX == 32) ? 2 : 1;
    constexpr int XB_ROWS_INJ = M_TILES_INJ * 16;

    const int bx   = static_cast<int>(blockIdx.x); // 0..7 (W_down) or 8 (W_inj)
    const int sk   = static_cast<int>(blockIdx.y); // 0..31 -> stream st_s = sk >> 3, sub = sk & 7
    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int tl   = lane & 3;    // 0..3

    const int st_s   = sk >> 3;        // 0..3
    const int k_in_s = (sk & 7) * 256; // 0, 256, ..., 1792
    const int k_beg  = st_s * 2048 + k_in_s;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    union ShIn {
        struct {
            alignas(16) __nv_bfloat16 xb[XB_ROWS_INJ][256];
            alignas(16) __nv_bfloat16 wi[8][256];
        } inj_k;
        struct {
            alignas(16) uint32_t w[32][36];
            alignas(16) uint32_t sw[32][4];
            alignas(16) uint32_t x_hi[T_MAX][36];
            alignas(16) uint32_t sx_hi[T_MAX][4];
            alignas(16) uint32_t x_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 36 : 1];
            alignas(16) uint32_t sx_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 4 : 1];
        } k;
    };
    union ShOut {
        alignas(16) float sm[4][T_MAX][36];
        alignas(16) float inj_sm[8][T_MAX][4];
    };
    __shared__ alignas(16) ShIn  sh_in;
    __shared__ alignas(16) ShOut sh_out;
    __shared__ float sh_ir[T_MAX][4];
    __shared__ int   sh_is_last;

    float ws_tok[PASSES_8W];
    #pragma unroll
    for (int pt = 0; pt < PASSES_8W; ++pt) {
        const int tk = warp + pt * 8;
        if constexpr (DO_WRITEBACK) {
            ws_tok[pt] = (tk < T)
                ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st_s))))
                : 0.0f;
        } else {
            ws_tok[pt] = 0.0f;
        }
    }

    // ---- Optional bx == 8: BF16 TC W_inj (32 CTAs x 2 KB = 64 KB, 8 warps split K=256 into 32 each) ----
    if (bx == 8) {
        if constexpr (!HAS_INJ) {
            return;
        } else {
            const int wi_r = (tid & 127) >> 5;
            const int wi_c = (tid & 31) * 8;
            if (tid < 128) {
                const uint4 wi_v = hc_w5b6_ldg_na_u4(
                    reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(wi_r) * 8192 + k_beg + wi_c), l2_pol);
                *reinterpret_cast<uint4*>(&sh_in.inj_k.wi[wi_r][wi_c]) = wi_v;
            } else {
                *reinterpret_cast<uint4*>(&sh_in.inj_k.wi[wi_r + 4][wi_c]) = make_uint4(0u, 0u, 0u, 0u);
            }

            const int x_col  = lane * 8;
            const int bo_col = k_in_s + x_col;
            const float4 g0  = __ldg(reinterpret_cast<const float4*>(gamma + k_beg + x_col));
            const float4 g1  = __ldg(reinterpret_cast<const float4*>(gamma + k_beg + x_col + 4));

            float ss_tok[PASSES_8W];
            #pragma unroll
            for (int pt = 0; pt < PASSES_8W; ++pt) {
                ss_tok[pt] = 0.0f;
                const int tk = warp + pt * 8;
                if (tk < T) {
                    const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * 8192 + k_beg + x_col));
                    uint4 braw = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (DO_WRITEBACK) {
                        braw = __ldg(reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(tk) * 2048 + bo_col));
                    }
                    const uint32_t xu[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
                    const uint32_t bu[4] = {braw.x, braw.y, braw.z, braw.w};
                    const float ga[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                    uint4 xg_raw;
                    auto* xgv = reinterpret_cast<__nv_bfloat162*>(&xg_raw);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 xf = hc_w5b6_bf162_to_f2(xu[p]);
                        if constexpr (DO_WRITEBACK) {
                            const float2 bf = hc_w5b6_bf162_to_f2(bu[p]);
                            const __nv_bfloat162 nx = __floats2bfloat162_rn(
                                fmaf(bf.x, ws_tok[pt], xf.x), fmaf(bf.y, ws_tok[pt], xf.y));
                            xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&nx));
                        }
                        ss_tok[pt] = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss_tok[pt]));
                        xgv[p] = __floats2bfloat162_rn(xf.x * ga[p * 2 + 0], xf.y * ga[p * 2 + 1]);
                    }
                    *reinterpret_cast<uint4*>(&sh_in.inj_k.xb[tk][x_col]) = xg_raw;
                } else {
                    *reinterpret_cast<uint4*>(&sh_in.inj_k.xb[tk][x_col]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if constexpr (T_MAX == 8) {
                *reinterpret_cast<uint4*>(&sh_in.inj_k.xb[8 + warp][x_col]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            float acc[M_TILES_INJ][4];
            #pragma unroll
            for (int mt = 0; mt < M_TILES_INJ; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

            const int wk = warp * 32;
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const int kc = wk + ks;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_in.inj_k.wi[g][kc + tl * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_in.inj_k.wi[g][kc + 8 + tl * 2]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES_INJ; ++mt) {
                    const int mr0 = mt * 16 + g;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_in.inj_k.xb[mr0][kc + tl * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_in.inj_k.xb[mr0 + 8][kc + tl * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_in.inj_k.xb[mr0][kc + 8 + tl * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_in.inj_k.xb[mr0 + 8][kc + 8 + tl * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }

            #pragma unroll
            for (int pt = 0; pt < PASSES_8W; ++pt) {
                float ss = ss_tok[pt];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
                const int tk = warp + pt * 8;
                if (lane == 0 && tk < T) {
                    hc_w5b6_stg_cg_f32(&ss_part[(static_cast<size_t>(bx) * SK + sk) * T_MAX + tk], ss);
                }
            }

            if (tl < 2) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES_INJ; ++mt) {
                    const int tk0 = mt * 16 + g;
                    const int tk1 = tk0 + 8;
                    if (tk0 < T_MAX) {
                        sh_out.inj_sm[warp][tk0][tl * 2 + 0] = acc[mt][0];
                        sh_out.inj_sm[warp][tk0][tl * 2 + 1] = acc[mt][1];
                    }
                    if (tk1 < T_MAX) {
                        sh_out.inj_sm[warp][tk1][tl * 2 + 0] = acc[mt][2];
                        sh_out.inj_sm[warp][tk1][tl * 2 + 1] = acc[mt][3];
                    }
                }
            }
            __syncthreads();

            if (tid < T_MAX && tid < T) {
                float4 sum4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const float4 v = *reinterpret_cast<const float4*>(&sh_out.inj_sm[w][tid][0]);
                    sum4.x += v.x; sum4.y += v.y; sum4.z += v.z; sum4.w += v.w;
                }
                hc_w5b6_stg_cg_f4(&partial_inj[(static_cast<size_t>(sk) * T_MAX + tid) * 4], sum4);
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
                if (prev == static_cast<uint32_t>(SK - 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&sk_done[bx]), "r"(0u) : "memory");
#else
                    sk_done[bx] = 0u;
#endif
                    sh_is_last = 1;
                } else {
                    sh_is_last = 0;
                }
            }
            __syncthreads();
            if (!sh_is_last) return;

            if (tid < 4 * T_MAX) {
                const int st = tid >> RR_SH;
                const int tk = tid & TK_MASK;
                if (tk < T) {
                    float ssum = 0.0f;
                    const size_t ss_base = (static_cast<size_t>(bx) * SK + st * 8) * T_MAX + tk;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) ssum += __ldcg(&ss_part[ss_base + static_cast<size_t>(k) * T_MAX]);
                    sh_ir[tk][st] = rsqrtf(ssum * (1.0f / 2048.0f) + eps);
                } else {
                    sh_ir[tk][st] = 0.0f;
                }
            }
            __syncthreads();
            if (tid < T_MAX && tid < T && Inj_out != nullptr) {
                float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    float4 ps = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float4 p = hc_w5b6_ldg_cg_f4(&partial_inj[(static_cast<size_t>(st * 8 + k) * T_MAX + tid) * 4]);
                        ps.x += p.x; ps.y += p.y; ps.z += p.z; ps.w += p.w;
                    }
                    const float ir = sh_ir[tid][st];
                    tot.x = fmaf(ps.x, ir, tot.x);
                    tot.y = fmaf(ps.y, ir, tot.y);
                    tot.z = fmaf(ps.z, ir, tot.z);
                    tot.w = fmaf(ps.w, ir, tot.w);
                }
                *reinterpret_cast<float4*>(Inj_out + static_cast<size_t>(tid) * 4) =
                    make_float4(tot.x * 0.25f, tot.y * 0.25f, tot.z * 0.25f, tot.w * 0.25f);
            }
            return;
        }
    }

    // ---- Main bx < 8: 32 rows/CTA Blackwell `mxf4nvf4.m16n8k64` TC `W_down` (ZERO K-loop!) ----
    const int r_base = bx * 32;
    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_down_s1);

    // 1) Fire 1 single streaming `LDG.E.NA.128` per thread upfront so HBM RTT hides inline X-quant!
    const int w_row = tid >> 3;      // 0..31
    const int w_c4  = (tid & 7) * 4; // 0, 4, ..., 28 (128B coalesced across 8 lanes!)
    const int sw_r  = tid >> 2;      // 0..31 (for tid < 128)
    const int sw_c  = tid & 3;       // 0..3
    const uint4 w_val = hc_w5b6_ldg_na_u4(
        reinterpret_cast<const uint4*>(W_down_q4 + static_cast<size_t>(r_base + w_row) * 1024 + (k_beg >> 3) + w_c4),
        l2_pol);
    const uint32_t sw_val = (tid < 128)
        ? hc_w5b6_ldg_na_u32(W_s32 + static_cast<size_t>(r_base + sw_r) * 128 + (k_beg >> 6) + sw_c, l2_pol)
        : 0u;

    // 2) Overlapped 8-warp inline X-quant + RMS ss accumulation (ONLY 1/2/4 passes for T=8/16/32!)
    const int x_col  = lane * 8;
    const int bo_col = k_in_s + x_col;
    const float4 g0  = __ldg(reinterpret_cast<const float4*>(gamma + k_beg + x_col));
    const float4 g1  = __ldg(reinterpret_cast<const float4*>(gamma + k_beg + x_col + 4));

    float ss_tok[PASSES_8W];
    #pragma unroll
    for (int pt = 0; pt < PASSES_8W; ++pt) {
        ss_tok[pt] = 0.0f;
        const int tk = warp + pt * 8;
        if (tk < T) {
            const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(tk) * 8192 + k_beg + x_col));
            uint4 braw = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (DO_WRITEBACK) {
                braw = __ldg(reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(tk) * 2048 + bo_col));
            }
            const uint32_t xu[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
            const uint32_t bu[4] = {braw.x, braw.y, braw.z, braw.w};
            float v[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = hc_w5b6_bf162_to_f2(xu[p]);
                if constexpr (DO_WRITEBACK) {
                    const float2 bf = hc_w5b6_bf162_to_f2(bu[p]);
                    const __nv_bfloat162 nx = __floats2bfloat162_rn(
                        fmaf(bf.x, ws_tok[pt], xf.x), fmaf(bf.y, ws_tok[pt], xf.y));
                    xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&nx));
                }
                ss_tok[pt] = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, ss_tok[pt]));
                v[p * 2 + 0] = xf.x;
                v[p * 2 + 1] = xf.y;
            }
            v[0] *= g0.x; v[1] *= g0.y; v[2] *= g0.z; v[3] *= g0.w;
            v[4] *= g1.x; v[5] *= g1.y; v[6] *= g1.z; v[7] *= g1.w;

            uint32_t q_hi, q_lo;
            uint8_t  s_hi, s_lo;
            hc_w5b6_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);
            sh_in.k.x_hi[tk][lane] = q_hi;
            const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane & 7);
            if ((lane & 7) == 0) sh_in.k.sx_hi[tk][lane >> 3] = sp_hi;
            if constexpr (TWO_TERM) {
                sh_in.k.x_lo[tk][lane] = q_lo;
                const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane & 7);
                if ((lane & 7) == 0) sh_in.k.sx_lo[tk][lane >> 3] = sp_lo;
            }
        } else {
            sh_in.k.x_hi[tk][lane] = 0u;
            if ((lane & 7) == 0) sh_in.k.sx_hi[tk][lane >> 3] = 0u;
            if constexpr (TWO_TERM) {
                sh_in.k.x_lo[tk][lane] = 0u;
                if ((lane & 7) == 0) sh_in.k.sx_lo[tk][lane >> 3] = 0u;
            }
        }
    }

    // Stage W_down into 0-way bank-conflict SMEM
    *reinterpret_cast<uint4*>(&sh_in.k.w[w_row][w_c4]) = w_val;
    if (tid < 128) sh_in.k.sw[sw_r][sw_c] = sw_val;
    __syncthreads();

    // 3) 8 warps = 2 row-warps (16 rows each = 32 rows) x 4 kh-warps (64 K-elems each = 256!)
    const int row_warp = warp >> 2; // 0..1
    const int kh_warp  = warp & 3;  // 0..3
    const int r_off    = row_warp * 16;
    const int ko       = kh_warp * 8;

    const uint32_t a[4] = {
        sh_in.k.w[r_off + g][ko + tl],     sh_in.k.w[r_off + g + 8][ko + tl],
        sh_in.k.w[r_off + g][ko + 4 + tl], sh_in.k.w[r_off + g + 8][ko + 4 + tl]
    };
    const uint32_t sa = (tl == 0) ? sh_in.k.sw[r_off + g][kh_warp]
                                  : ((tl == 1) ? sh_in.k.sw[r_off + g + 8][kh_warp] : 0u);

    float d_hi[N_TILES][4];
    float d_lo[TWO_TERM ? N_TILES : 1][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_hi[nt_i][0] = d_hi[nt_i][1] = d_hi[nt_i][2] = d_hi[nt_i][3] = 0.0f;
        const int tok = nt_i * 8 + g;
        const uint32_t b_hi[2] = { sh_in.k.x_hi[tok][ko + tl], sh_in.k.x_hi[tok][ko + 4 + tl] };
        const uint32_t sb_hi   = (tl == 0) ? sh_in.k.sx_hi[tok][kh_warp] : 0u;
        hc_nvfp4_mma_m16n8k64(d_hi[nt_i], a, b_hi, sa, sb_hi);
        if constexpr (TWO_TERM) {
            d_lo[nt_i][0] = d_lo[nt_i][1] = d_lo[nt_i][2] = d_lo[nt_i][3] = 0.0f;
            const uint32_t b_lo[2] = { sh_in.k.x_lo[tok][ko + tl], sh_in.k.x_lo[tok][ko + 4 + tl] };
            const uint32_t sb_lo   = (tl == 0) ? sh_in.k.sx_lo[tok][kh_warp] : 0u;
            hc_nvfp4_mma_m16n8k64(d_lo[nt_i], a, b_lo, sa, sb_lo);
        }
    }

    // Write ss_part (cg store) & stage MMA outputs directly to separate sh_out.sm (0 extra barrier!)
    #pragma unroll
    for (int pt = 0; pt < PASSES_8W; ++pt) {
        float ss = ss_tok[pt];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        const int tk = warp + pt * 8;
        if (lane == 0 && tk < T) {
            hc_w5b6_stg_cg_f32(&ss_part[(static_cast<size_t>(bx) * SK + sk) * T_MAX + tk], ss);
        }
    }

    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + tl * 2;
        const int tk1 = tk0 + 1;
        sh_out.sm[kh_warp][tk0][r_off + g]     = comb(d_hi[nt_i][0], d_lo[TWO_TERM ? nt_i : 0][0]);
        sh_out.sm[kh_warp][tk1][r_off + g]     = comb(d_hi[nt_i][1], d_lo[TWO_TERM ? nt_i : 0][1]);
        sh_out.sm[kh_warp][tk0][r_off + g + 8] = comb(d_hi[nt_i][2], d_lo[TWO_TERM ? nt_i : 0][2]);
        sh_out.sm[kh_warp][tk1][r_off + g + 8] = comb(d_hi[nt_i][3], d_lo[TWO_TERM ? nt_i : 0][3]);
    }
    __syncthreads();

    // Coalesced float4 intra-CTA kh=0..3 reduction -> STG.E.CG.128 to partial_down!
    const int c4_w = tid & 7;  // 0..7 -> cols c4_w*4 .. +3 (128B coalesced!)
    const int tk_w = tid >> 3; // 0..31
    if (tk_w < T) {
        const float4 v0 = *reinterpret_cast<const float4*>(&sh_out.sm[0][tk_w][c4_w * 4]);
        const float4 v1 = *reinterpret_cast<const float4*>(&sh_out.sm[1][tk_w][c4_w * 4]);
        const float4 v2 = *reinterpret_cast<const float4*>(&sh_out.sm[2][tk_w][c4_w * 4]);
        const float4 v3 = *reinterpret_cast<const float4*>(&sh_out.sm[3][tk_w][c4_w * 4]);
        const float4 sum4 = make_float4(
            v0.x + v1.x + v2.x + v3.x,
            v0.y + v1.y + v2.y + v3.y,
            v0.z + v1.z + v2.z + v3.z,
            v0.w + v1.w + v2.w + v3.w);
        const size_t p_off = ((static_cast<size_t>(bx) * SK + sk) * T_MAX + tk_w) * 32 + c4_w * 4;
        hc_w5b6_stg_cg_f4(&partial_down[p_off], sum4);
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
        if (prev == static_cast<uint32_t>(SK - 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&sk_done[bx]), "r"(0u) : "memory");
#else
            sk_done[bx] = 0u;
#endif
            sh_is_last = 1;
        } else {
            sh_is_last = 0;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Last CTA: compute inv_rms[tk][0..3] from ss_part[bx]
    if (tid < 4 * T_MAX) {
        const int st = tid >> RR_SH;
        const int tk = tid & TK_MASK;
        if (tk < T) {
            float ssum = 0.0f;
            const size_t ss_base = (static_cast<size_t>(bx) * SK + st * 8) * T_MAX + tk;
            #pragma unroll
            for (int k = 0; k < 8; ++k) ssum += __ldcg(&ss_part[ss_base + static_cast<size_t>(k) * T_MAX]);
            const float ir = rsqrtf(ssum * (1.0f / 2048.0f) + eps);
            sh_ir[tk][st] = ir;
            if (bx == 0 && inv_rms_out != nullptr) inv_rms_out[static_cast<size_t>(tk) * 4 + st] = ir;
        } else {
            sh_ir[tk][st] = 0.0f;
        }
    }
    __syncthreads();

    // Coalesced float4 L2-coherent turnstile reduction + warp-shuffle stream combine + coalesced uint2 M_down store!
    const float s2_q = ((W_down_s2 != nullptr) ? __ldg(W_down_s2) : 1.0f) * 0.25f;
    const size_t bx_base = static_cast<size_t>(bx) * SK * T_MAX * 32ULL;
    const size_t sk_step = static_cast<size_t>(T_MAX) * 32ULL;

    auto emit_m4 = [&](int tk, int c4_loc, const float4& tot) {
        const float x0 = tot.x * s2_q, x1 = tot.y * s2_q, x2 = tot.z * s2_q, x3 = tot.w * s2_q;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0 / (1.0f + __expf(-x0)), x1 / (1.0f + __expf(-x1)));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2 / (1.0f + __expf(-x2)), x3 / (1.0f + __expf(-x3)));
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&b0);
        pack.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(M_down + static_cast<size_t>(tk) * 256 + r_base + c4_loc * 4) = pack;
    };

    if constexpr (T_MAX == 8) {
        // 1 warp = 1 token; 4 quarter-warps = 4 streams (only 8 float4 loads/thread + 2 shuffles!)
        const int tk = warp;
        if (tk < T) {
            const int c4_r = lane & 7;
            const int st   = lane >> 3; // 0..3
            float4 ps = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const size_t off0 = bx_base + static_cast<size_t>(st * 8) * sk_step + static_cast<size_t>(tk) * 32 + c4_r * 4;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 p = hc_w5b6_ldg_cg_f4(&partial_down[off0 + static_cast<size_t>(k) * sk_step]);
                ps.x += p.x; ps.y += p.y; ps.z += p.z; ps.w += p.w;
            }
            const float ir = sh_ir[tk][st];
            float vx = ps.x * ir, vy = ps.y * ir, vz = ps.z * ir, vw = ps.w * ir;
            vx += __shfl_xor_sync(0xffffffffu, vx, 8);  vy += __shfl_xor_sync(0xffffffffu, vy, 8);
            vz += __shfl_xor_sync(0xffffffffu, vz, 8);  vw += __shfl_xor_sync(0xffffffffu, vw, 8);
            vx += __shfl_xor_sync(0xffffffffu, vx, 16); vy += __shfl_xor_sync(0xffffffffu, vy, 16);
            vz += __shfl_xor_sync(0xffffffffu, vz, 16); vw += __shfl_xor_sync(0xffffffffu, vw, 16);
            if (st == 0) emit_m4(tk, c4_r, make_float4(vx, vy, vz, vw));
        }
    } else if constexpr (T_MAX == 16) {
        // 1 warp = 2 tokens; 2 halves per token = 2 streams each (16 float4 loads/thread + 1 shuffle!)
        const int c4_r = lane & 7;
        const int sp   = (lane >> 3) & 1; // 0 -> streams 0,1; 1 -> streams 2,3
        const int tk   = warp * 2 + (lane >> 4);
        float vx = 0.0f, vy = 0.0f, vz = 0.0f, vw = 0.0f;
        if (tk < T) {
            #pragma unroll
            for (int ds = 0; ds < 2; ++ds) {
                const int st = sp * 2 + ds;
                float4 ps = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const size_t off0 = bx_base + static_cast<size_t>(st * 8) * sk_step + static_cast<size_t>(tk) * 32 + c4_r * 4;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 p = hc_w5b6_ldg_cg_f4(&partial_down[off0 + static_cast<size_t>(k) * sk_step]);
                    ps.x += p.x; ps.y += p.y; ps.z += p.z; ps.w += p.w;
                }
                const float ir = sh_ir[tk][st];
                vx = fmaf(ps.x, ir, vx); vy = fmaf(ps.y, ir, vy);
                vz = fmaf(ps.z, ir, vz); vw = fmaf(ps.w, ir, vw);
            }
        }
        vx += __shfl_xor_sync(0xffffffffu, vx, 8);
        vy += __shfl_xor_sync(0xffffffffu, vy, 8);
        vz += __shfl_xor_sync(0xffffffffu, vz, 8);
        vw += __shfl_xor_sync(0xffffffffu, vw, 8);
        if (tk < T && sp == 0) emit_m4(tk, c4_r, make_float4(vx, vy, vz, vw));
    } else {
        // T_MAX == 32: 256 threads = 32 tokens x 8 float4s!
        const int c4_r = tid & 7;
        const int tk   = tid >> 3;
        if (tk < T) {
            float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                float4 ps = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const size_t off0 = bx_base + static_cast<size_t>(st * 8) * sk_step + static_cast<size_t>(tk) * 32 + c4_r * 4;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 p = hc_w5b6_ldg_cg_f4(&partial_down[off0 + static_cast<size_t>(k) * sk_step]);
                    ps.x += p.x; ps.y += p.y; ps.z += p.z; ps.w += p.w;
                }
                const float ir = sh_ir[tk][st];
                tot.x = fmaf(ps.x, ir, tot.x); tot.y = fmaf(ps.y, ir, tot.y);
                tot.z = fmaf(ps.z, ir, tot.z); tot.w = fmaf(ps.w, ir, tot.w);
            }
            emit_m4(tk, c4_r, tot);
        }
    }
}

// ----------------------------------------------------------------------------
// W5B6 Kernel S2A (Small-T 2 <= T <= 32, !EMIT_FP16_ROT && !EMIT_MXF4_1T, H=2048, R=256):
//   - Grid: `256` CTAs (`H >> 3`) x `256` threads -> 100% of 170 SMs busy in 1 wave!
//   - 1 single `LDG.E.NA.128` per thread for `W_up` (`32` rows = 4 streams x 8 ch)
//     overlapped with 8-warp inline `M_down` quant!
//   - ONLY 2 `__syncthreads()` total! Coalesced 16B `X` WB + in-register warp-shuffle
//     4-stream mix (ZERO uncoalesced scalar 16-bit accesses, ZERO `sh_y` SMEM!).
// ----------------------------------------------------------------------------
template <bool DO_WRITEBACK, int T_MAX, bool TWO_TERM = true>
__global__ __launch_bounds__(256, (T_MAX <= 16) ? 3 : 2)
void hc_w5b6_small_t_up_mix_wb_256cta_kernel(
    __nv_bfloat16*       __restrict__ X,          // [T, 8192] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* __restrict__ block_out,  // [T, 2048] BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,   // [T, 4]    FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ inv_rms,    // [T, 4]    FP32
    const float*         __restrict__ gamma,      // [8192]    FP32
    const __nv_bfloat16* __restrict__ M_down,     // [T, 256]  BF16
    const uint32_t*      __restrict__ W_up_q4,    // [8192, 32] E2M1
    const uint8_t*       __restrict__ W_up_s1,    // [8192, 16] UE4M3
    const float*         __restrict__ W_up_s2,    // [1]        FP32 (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_out,      // [T, 2048]  BF16
    int T
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES   = T_MAX / 8;
    constexpr int PASSES_8W = T_MAX / 8;

    const int i_base = static_cast<int>(blockIdx.x) * 8;
    const int tid    = threadIdx.x; // 0..255 (8 warps)
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tl     = lane & 3;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ alignas(16) uint32_t sh_w[32][36];
    __shared__ alignas(16) uint32_t sh_sw[32][4];
    __shared__ alignas(16) uint32_t sh_m_hi[T_MAX][36];
    __shared__ alignas(16) uint32_t sh_sm_hi[T_MAX][4];
    __shared__ alignas(16) uint32_t sh_m_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 36 : 1];
    __shared__ alignas(16) uint32_t sh_sm_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 4 : 1];
    __shared__ alignas(16) float    sh_sm[4][T_MAX][36];
    __shared__ float sh_ir[T_MAX][4];
    __shared__ float sh_ws[T_MAX][4];

    // 1) Fire 1 single streaming `LDG.E.NA.128` per thread for W_up upfront (1 DRAM RTT!)
    const int w_row = tid >> 3; // 0..31 -> stream = w_row >> 3, ch = w_row & 7
    const int w_c4  = (tid & 7) * 4;
    const int g_row = (w_row >> 3) * 2048 + i_base + (w_row & 7);
    const uint4 w_val = hc_w5b6_ldg_na_u4(
        reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(g_row) * 32 + w_c4), l2_pol);

    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_up_s1);
    const int sw_r = tid >> 2;
    const int sw_c = tid & 3;
    const int g_sr = (sw_r >> 3) * 2048 + i_base + (sw_r & 7);
    const uint32_t sw_val = (tid < 128)
        ? hc_w5b6_ldg_na_u32(W_s32 + static_cast<size_t>(g_sr) * 4 + sw_c, l2_pol)
        : 0u;

    if (tid < T_MAX * 4) {
        const int tk = tid >> 2;
        const int st = tid & 3;
        sh_ir[tk][st] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + st) : 0.0f;
        if constexpr (DO_WRITEBACK) {
            sh_ws[tk][st] = (tk < T)
                ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st))))
                : 0.0f;
        }
    }

    // 2) Overlapped 8-warp inline M_down quant (1/2/4 passes for T=8/16/32)
    #pragma unroll
    for (int pt = 0; pt < PASSES_8W; ++pt) {
        const int tk = warp + pt * 8;
        if (tk < T) {
            const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * 256 + lane * 8));
            const float2 f0 = hc_w5b6_bf162_to_f2(mraw.x);
            const float2 f1 = hc_w5b6_bf162_to_f2(mraw.y);
            const float2 f2 = hc_w5b6_bf162_to_f2(mraw.z);
            const float2 f3 = hc_w5b6_bf162_to_f2(mraw.w);
            const float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            uint32_t q_hi, q_lo;
            uint8_t  s_hi, s_lo;
            hc_w5b6_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);
            sh_m_hi[tk][lane] = q_hi;
            const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane & 7);
            if ((lane & 7) == 0) sh_sm_hi[tk][lane >> 3] = sp_hi;
            if constexpr (TWO_TERM) {
                sh_m_lo[tk][lane] = q_lo;
                const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane & 7);
                if ((lane & 7) == 0) sh_sm_lo[tk][lane >> 3] = sp_lo;
            }
        } else {
            sh_m_hi[tk][lane] = 0u;
            if ((lane & 7) == 0) sh_sm_hi[tk][lane >> 3] = 0u;
            if constexpr (TWO_TERM) {
                sh_m_lo[tk][lane] = 0u;
                if ((lane & 7) == 0) sh_sm_lo[tk][lane >> 3] = 0u;
            }
        }
    }

    *reinterpret_cast<uint4*>(&sh_w[w_row][w_c4]) = w_val;
    if (tid < 128) sh_sw[sw_r][sw_c] = sw_val;
    __syncthreads();

    // 3) 8 warps = 2 row-warps (streams 0,1 and streams 2,3) x 4 kh-warps (k64 each)
    const int row_warp = warp >> 2;
    const int kh_warp  = warp & 3;
    const int r_off    = row_warp * 16;
    const int ko       = kh_warp * 8;

    const uint32_t a[4] = {
        sh_w[r_off + g][ko + tl],     sh_w[r_off + g + 8][ko + tl],
        sh_w[r_off + g][ko + 4 + tl], sh_w[r_off + g + 8][ko + 4 + tl]
    };
    const uint32_t sa = (tl == 0) ? sh_sw[r_off + g][kh_warp]
                                  : ((tl == 1) ? sh_sw[r_off + g + 8][kh_warp] : 0u);

    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        float d_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int tok = nt_i * 8 + g;
        const uint32_t b_hi[2] = { sh_m_hi[tok][ko + tl], sh_m_hi[tok][ko + 4 + tl] };
        const uint32_t sb_hi   = (tl == 0) ? sh_sm_hi[tok][kh_warp] : 0u;
        hc_nvfp4_mma_m16n8k64(d_hi, a, b_hi, sa, sb_hi);
        if constexpr (TWO_TERM) {
            const uint32_t b_lo[2] = { sh_m_lo[tok][ko + tl], sh_m_lo[tok][ko + 4 + tl] };
            const uint32_t sb_lo   = (tl == 0) ? sh_sm_lo[tok][kh_warp] : 0u;
            hc_nvfp4_mma_m16n8k64(d_lo, a, b_lo, sa, sb_lo);
        }
        const int tk0 = nt_i * 8 + tl * 2;
        const int tk1 = tk0 + 1;
        sh_sm[kh_warp][tk0][r_off + g]     = comb(d_hi[0], d_lo[0]);
        sh_sm[kh_warp][tk1][r_off + g]     = comb(d_hi[1], d_lo[1]);
        sh_sm[kh_warp][tk0][r_off + g + 8] = comb(d_hi[2], d_lo[2]);
        sh_sm[kh_warp][tk1][r_off + g + 8] = comb(d_hi[3], d_lo[3]);
    }
    __syncthreads();

    // 4) Coalesced 16B X load/WB/store + warp-shuffle 4-stream mix -> coalesced 16B Y_out!
    //    lane: c2 = lane&3 (4 lanes x 2 ch = 8 ch = 16B contiguous!), st = (lane>>2)&3, t_sub = lane>>4 (2 toks/warp)
    const int c2    = lane & 3;
    const int ch0   = c2 * 2;
    const int st    = (lane >> 2) & 3;
    const int t_sub = lane >> 4;
    const float s2  = (W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f;
    const float2 gm = __ldg(reinterpret_cast<const float2*>(gamma + st * 2048 + i_base + ch0));
    constexpr int EPI_PASSES = (T_MAX == 32) ? 2 : 1;

    #pragma unroll
    for (int ep = 0; ep < EPI_PASSES; ++ep) {
        const int tk = ep * 16 + warp * 2 + t_sub;
        float y0 = 0.0f, y1 = 0.0f;
        if (tk < T) {
            const int sc0 = st * 8 + ch0;
            const float lg0 = (sh_sm[0][tk][sc0]     + sh_sm[1][tk][sc0]     + sh_sm[2][tk][sc0]     + sh_sm[3][tk][sc0])     * s2;
            const float lg1 = (sh_sm[0][tk][sc0 + 1] + sh_sm[1][tk][sc0 + 1] + sh_sm[2][tk][sc0 + 1] + sh_sm[3][tk][sc0 + 1]) * s2;
            const size_t x_off = static_cast<size_t>(tk) * 8192 + static_cast<size_t>(st) * 2048 + i_base + ch0;
            float2 xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(X + x_off));
            if constexpr (DO_WRITEBACK) {
                const float ws = sh_ws[tk][st];
                const float2 bf = hc_w5b6_bf162_to_f2(
                    __ldg(reinterpret_cast<const uint32_t*>(block_out + static_cast<size_t>(tk) * 2048 + i_base + ch0)));
                const __nv_bfloat162 nx = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
                *reinterpret_cast<__nv_bfloat162*>(X + x_off) = nx;
                xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&nx));
            }
            const float ir = sh_ir[tk][st];
            y0 = (xf.x * ir * gm.x) / (1.0f + __expf(-lg0));
            y1 = (xf.y * ir * gm.y) / (1.0f + __expf(-lg1));
        }
        // All 32 lanes participate (XOR 4 & 8 stay strictly inside t_sub=0 [0..15] and t_sub=1 [16..31]!)
        y0 += __shfl_xor_sync(0xffffffffu, y0, 4);
        y1 += __shfl_xor_sync(0xffffffffu, y1, 4);
        y0 += __shfl_xor_sync(0xffffffffu, y0, 8);
        y1 += __shfl_xor_sync(0xffffffffu, y1, 8);
        if (tk < T && st == 0 && Y_out != nullptr) {
            *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<size_t>(tk) * 2048 + i_base + ch0) =
                __floats2bfloat162_rn(y0 * 0.25f, y1 * 0.25f);
        }
    }
}

// ----------------------------------------------------------------------------
// W5B6 Kernel S2B (Small-T 2 <= T <= 32, !EMIT_FP16_ROT && EMIT_MXF4_1T, H=2048, R=256):
//   - Grid: `128` CTAs (`H >> 4`) x `256` threads (4 stream-warps x 2 kh-warps).
//   - 2x upfront `LDG.E.NA.128` for 64 rows of `W_up`, 8-warp `M_down` quant,
//     ONLY 2 `__syncthreads()` total, coalesced 32B `X` WB + warp-shuffle 4-stream
//     mix + inline g16 MXF4_1T!
// ----------------------------------------------------------------------------
template <bool DO_WRITEBACK, int T_MAX, bool TWO_TERM = true>
__global__ __launch_bounds__(256, (T_MAX <= 16) ? 3 : 2)
void hc_w5b6_small_t_up_mix_wb_128cta_mxf4_kernel(
    __nv_bfloat16*       __restrict__ X,
    const __nv_bfloat16* __restrict__ block_out,
    const float*         __restrict__ prev_inj,
    const float*         __restrict__ inv_rms,
    const float*         __restrict__ gamma,
    const __nv_bfloat16* __restrict__ M_down,
    const uint32_t*      __restrict__ W_up_q4,
    const uint8_t*       __restrict__ W_up_s1,
    const float*         __restrict__ W_up_s2,
    __nv_bfloat16*       __restrict__ Y_out,
    uint32_t*            __restrict__ Y_mxf4_q4,
    uint8_t*             __restrict__ Y_mxf4_s1,
    int T
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    constexpr int N_TILES   = T_MAX / 8;
    constexpr int PASSES_8W = T_MAX / 8;

    const int i_base = static_cast<int>(blockIdx.x) * 16;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tl     = lane & 3;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ alignas(16) uint32_t sh_w[64][36];
    __shared__ alignas(16) uint32_t sh_sw[64][4];
    __shared__ alignas(16) uint32_t sh_m_hi[T_MAX][36];
    __shared__ alignas(16) uint32_t sh_sm_hi[T_MAX][4];
    __shared__ alignas(16) uint32_t sh_m_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 36 : 1];
    __shared__ alignas(16) uint32_t sh_sm_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 4 : 1];
    __shared__ alignas(16) float    sh_sm[2][T_MAX][68];
    __shared__ float sh_ir[T_MAX][4];
    __shared__ float sh_ws[T_MAX][4];

    // 1) Fire 2x upfront streaming `LDG.E.NA.128` for 64 rows (4 streams x 16 ch) + 1x scale!
    const int w_r0  = tid >> 3; // 0..31 -> stream = w_r0 >> 4 (0..1), ch = w_r0 & 15
    const int w_r1  = 32 + w_r0;
    const int w_c4  = (tid & 7) * 4;
    const int gr0   = (w_r0 >> 4) * 2048 + i_base + (w_r0 & 15);
    const int gr1   = (w_r1 >> 4) * 2048 + i_base + (w_r1 & 15);
    const uint4 w_v0 = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(gr0) * 32 + w_c4), l2_pol);
    const uint4 w_v1 = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(gr1) * 32 + w_c4), l2_pol);

    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_up_s1);
    const int sw_r  = tid >> 2; // 0..63
    const int sw_c  = tid & 3;
    const int g_sr  = (sw_r >> 4) * 2048 + i_base + (sw_r & 15);
    const uint32_t sw_val = hc_w5b6_ldg_na_u32(W_s32 + static_cast<size_t>(g_sr) * 4 + sw_c, l2_pol);

    if (tid < T_MAX * 4) {
        const int tk = tid >> 2;
        const int st = tid & 3;
        sh_ir[tk][st] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + st) : 0.0f;
        if constexpr (DO_WRITEBACK) {
            sh_ws[tk][st] = (tk < T)
                ? (2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st))))
                : 0.0f;
        }
    }

    // 2) Overlapped 8-warp inline M_down quant
    #pragma unroll
    for (int pt = 0; pt < PASSES_8W; ++pt) {
        const int tk = warp + pt * 8;
        if (tk < T) {
            const uint4 mraw = __ldg(reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * 256 + lane * 8));
            const float2 f0 = hc_w5b6_bf162_to_f2(mraw.x);
            const float2 f1 = hc_w5b6_bf162_to_f2(mraw.y);
            const float2 f2 = hc_w5b6_bf162_to_f2(mraw.z);
            const float2 f3 = hc_w5b6_bf162_to_f2(mraw.w);
            const float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            uint32_t q_hi, q_lo;
            uint8_t  s_hi, s_lo;
            hc_w5b6_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);
            sh_m_hi[tk][lane] = q_hi;
            const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane & 7);
            if ((lane & 7) == 0) sh_sm_hi[tk][lane >> 3] = sp_hi;
            if constexpr (TWO_TERM) {
                sh_m_lo[tk][lane] = q_lo;
                const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane & 7);
                if ((lane & 7) == 0) sh_sm_lo[tk][lane >> 3] = sp_lo;
            }
        } else {
            sh_m_hi[tk][lane] = 0u;
            if ((lane & 7) == 0) sh_sm_hi[tk][lane >> 3] = 0u;
            if constexpr (TWO_TERM) {
                sh_m_lo[tk][lane] = 0u;
                if ((lane & 7) == 0) sh_sm_lo[tk][lane >> 3] = 0u;
            }
        }
    }

    *reinterpret_cast<uint4*>(&sh_w[w_r0][w_c4]) = w_v0;
    *reinterpret_cast<uint4*>(&sh_w[w_r1][w_c4]) = w_v1;
    sh_sw[sw_r][sw_c] = sw_val;
    __syncthreads();

    // 3) 8 warps = 4 stream-warps (16 ch each) x 2 kh-warps (k128 each = 2 k64 steps!)
    const int s_warp  = warp >> 1; // 0..3
    const int kh_warp = warp & 1;  // 0..1
    const int r_off   = s_warp * 16;

    float d_hi[N_TILES][4];
    float d_lo[TWO_TERM ? N_TILES : 1][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_hi[nt_i][0] = d_hi[nt_i][1] = d_hi[nt_i][2] = d_hi[nt_i][3] = 0.0f;
        if constexpr (TWO_TERM) d_lo[nt_i][0] = d_lo[nt_i][1] = d_lo[nt_i][2] = d_lo[nt_i][3] = 0.0f;
    }

    #pragma unroll
    for (int kh_loc = 0; kh_loc < 2; ++kh_loc) {
        const int kh = kh_warp * 2 + kh_loc;
        const int ko = kh * 8;
        const uint32_t a[4] = {
            sh_w[r_off + g][ko + tl],     sh_w[r_off + g + 8][ko + tl],
            sh_w[r_off + g][ko + 4 + tl], sh_w[r_off + g + 8][ko + 4 + tl]
        };
        const uint32_t sa = (tl == 0) ? sh_sw[r_off + g][kh]
                                      : ((tl == 1) ? sh_sw[r_off + g + 8][kh] : 0u);
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const int tok = nt_i * 8 + g;
            const uint32_t b_hi[2] = { sh_m_hi[tok][ko + tl], sh_m_hi[tok][ko + 4 + tl] };
            const uint32_t sb_hi   = (tl == 0) ? sh_sm_hi[tok][kh] : 0u;
            hc_nvfp4_mma_m16n8k64(d_hi[nt_i], a, b_hi, sa, sb_hi);
            if constexpr (TWO_TERM) {
                const uint32_t b_lo[2] = { sh_m_lo[tok][ko + tl], sh_m_lo[tok][ko + 4 + tl] };
                const uint32_t sb_lo   = (tl == 0) ? sh_sm_lo[tok][kh] : 0u;
                hc_nvfp4_mma_m16n8k64(d_lo[nt_i], a, b_lo, sa, sb_lo);
            }
        }
    }

    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + tl * 2;
        const int tk1 = tk0 + 1;
        sh_sm[kh_warp][tk0][r_off + g]     = comb(d_hi[nt_i][0], d_lo[TWO_TERM ? nt_i : 0][0]);
        sh_sm[kh_warp][tk1][r_off + g]     = comb(d_hi[nt_i][1], d_lo[TWO_TERM ? nt_i : 0][1]);
        sh_sm[kh_warp][tk0][r_off + g + 8] = comb(d_hi[nt_i][2], d_lo[TWO_TERM ? nt_i : 0][2]);
        sh_sm[kh_warp][tk1][r_off + g + 8] = comb(d_hi[nt_i][3], d_lo[TWO_TERM ? nt_i : 0][3]);
    }
    __syncthreads();

    // 4) 1 warp = 1 token (warp-uniform!); st = lane>>3 (0..3), c2 = lane&7 (16 ch = 32B coalesced!)
    const int st  = lane >> 3;
    const int c2  = lane & 7;
    const int ch0 = c2 * 2;
    const float s2  = (W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f;
    const float2 gm = __ldg(reinterpret_cast<const float2*>(gamma + st * 2048 + i_base + ch0));

    #pragma unroll
    for (int pt = 0; pt < PASSES_8W; ++pt) {
        const int tk = warp + pt * 8;
        if (tk >= T) break;
        const int sc0 = st * 16 + ch0;
        const float lg0 = (sh_sm[0][tk][sc0]     + sh_sm[1][tk][sc0])     * s2;
        const float lg1 = (sh_sm[0][tk][sc0 + 1] + sh_sm[1][tk][sc0 + 1]) * s2;
        const size_t x_off = static_cast<size_t>(tk) * 8192 + static_cast<size_t>(st) * 2048 + i_base + ch0;
        float2 xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(X + x_off));
        if constexpr (DO_WRITEBACK) {
            const float ws = sh_ws[tk][st];
            const float2 bf = hc_w5b6_bf162_to_f2(
                __ldg(reinterpret_cast<const uint32_t*>(block_out + static_cast<size_t>(tk) * 2048 + i_base + ch0)));
            const __nv_bfloat162 nx = __floats2bfloat162_rn(fmaf(bf.x, ws, xf.x), fmaf(bf.y, ws, xf.y));
            *reinterpret_cast<__nv_bfloat162*>(X + x_off) = nx;
            xf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&nx));
        }
        const float ir = sh_ir[tk][st];
        float y0 = (xf.x * ir * gm.x) / (1.0f + __expf(-lg0));
        float y1 = (xf.y * ir * gm.y) / (1.0f + __expf(-lg1));
        y0 += __shfl_xor_sync(0xffffffffu, y0, 8);
        y1 += __shfl_xor_sync(0xffffffffu, y1, 8);
        y0 += __shfl_xor_sync(0xffffffffu, y0, 16);
        y1 += __shfl_xor_sync(0xffffffffu, y1, 16);
        if (st == 0) {
            const __nv_bfloat162 y2 = __floats2bfloat162_rn(y0 * 0.25f, y1 * 0.25f);
            if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<size_t>(tk) * 2048 + i_base + ch0) = y2;
            if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                const size_t gid = static_cast<size_t>(tk) * 128 + static_cast<size_t>(blockIdx.x);
                hc_nvfp4_emit_mxf4_g16_masked(y2, c2, gid, 0x000000FFu, true, Y_mxf4_q4, Y_mxf4_s1);
            }
        }
    }
}

// ============================================================================
// Wave 8A2 (WT-8A2): 3-Stage Pre-Quantized `T=16..32` NVFP4-HC 2T Overhaul (H=2048, R=256)
//   - Stage 1 (`dim3(T, 4)`, 256T): Single-pass in-place X writeback + per-stream RMSNorm +
//     W_inj dot + ONCE-only 2T-MXF4 quant of normalized `X * gamma * inv_rms` into workspace!
//     Eliminates 9x redundant X/WB/RMS/2T-quant (373 MB L2 traffic -> 1x) AND `ss_part`!
//   - Stage 2 (`dim3(16, 8)` = 128 CTAs x 128T): `BM=16, SK=8` (`partial_down` drops 4x:
//     1 MB -> 256 KB, 16 reducing CTAs!), consumes pre-quantized 2T `X_norm`, emits ONCE-only
//     pre-quantized 2T `(M_q4_hi/lo, M_s1_hi/lo)` (+ finalizes `Inj_out` in `bx==0`)!
//   - Stage 3 (`128` CTAs x `256T` for EMIT_MXF4_1T, `256` CTAs x `128T` for !EMIT_MXF4_1T):
//     Consumes pre-quantized 2T `M` (eliminating 128-256x redundant M quant!), unions `sh.k` &
//     `sh.sm` (SMEM drops 38->20.5 KB / 34->15.5 KB!), and reads already-written-back `X`!
//   - Preserves exact 2T NVFP4 HC quality (`KLD = 0.0105`, `cos > 0.9999`), 0 B spills!
// ============================================================================

template <bool DO_WRITEBACK, bool HAS_INJ, bool TWO_TERM = true>
__global__ __launch_bounds__(256, 4)
void hc_w8a2_s1_wb_rms_inj_quant_kernel(
    __nv_bfloat16*       __restrict__ X,           // [T, 8192] BF16 (updated in-place ONCE if DO_WRITEBACK!)
    const __nv_bfloat16* __restrict__ block_out,   // [T, 2048] BF16 (unused if !DO_WRITEBACK)
    const float*         __restrict__ prev_inj,    // [T, 4]    FP32 (unused if !DO_WRITEBACK)
    const float*         __restrict__ gamma,       // [8192]    FP32
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 8192] BF16 (unused if !HAS_INJ)
    uint32_t*            __restrict__ X_q4_hi,     // [T, 1024] E2M1
    uint8_t*             __restrict__ X_s1_hi,     // [T, 512]  UE4M3
    uint32_t*            __restrict__ X_q4_lo,     // [T, 1024] E2M1 (unused if !TWO_TERM)
    uint8_t*             __restrict__ X_s1_lo,     // [T, 512]  UE4M3 (unused if !TWO_TERM)
    float*               __restrict__ inv_rms_out, // [T, 4]    FP32
    float*               __restrict__ partial_inj, // [T, 4, 4] FP32 (unused if !HAS_INJ)
    int T, float eps,
    const __nv_bfloat16* __restrict__ lora_block_out = nullptr, // Wave 9C Cut #3b: [B_d, 2048] draft-only LoRA delta!
    int lora_draft_start = 0
) {
    const int tk   = static_cast<int>(blockIdx.x);
    const int st   = static_cast<int>(blockIdx.y); // 0..3
    if (tk >= T) return;

    const int tid      = threadIdx.x; // 0..255 (8 warps)
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int ch0      = tid * 8;              // 0, 8, ..., 2040
    const int col_base = st * 2048 + ch0;      // 0..8184

    float ws = 0.0f;
    if constexpr (DO_WRITEBACK) {
        ws = 2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st)));
    }

    const size_t x_off = static_cast<size_t>(tk) * 8192 + col_base;
    const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X + x_off));
    uint4 braw = make_uint4(0u, 0u, 0u, 0u);
    uint4 lraw = make_uint4(0u, 0u, 0u, 0u);
    const bool has_lora = DO_WRITEBACK && (lora_block_out != nullptr) && (tk >= lora_draft_start);
    if constexpr (DO_WRITEBACK) {
        braw = __ldg(reinterpret_cast<const uint4*>(block_out + static_cast<size_t>(tk) * 2048 + ch0));
        if (has_lora) {
            lraw = __ldg(reinterpret_cast<const uint4*>(lora_block_out + static_cast<size_t>(tk - lora_draft_start) * 2048 + ch0));
        }
    }

    const uint32_t xu[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
    const uint32_t bu[4] = {braw.x, braw.y, braw.z, braw.w};
    const uint32_t lu[4] = {lraw.x, lraw.y, lraw.z, lraw.w};
    float xf[8];
    float ss = 0.0f;
    uint4 xout;
    auto* xov = reinterpret_cast<__nv_bfloat162*>(&xout);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 v2 = hc_w5b6_bf162_to_f2(xu[p]);
        if constexpr (DO_WRITEBACK) {
            float2 bf = hc_w5b6_bf162_to_f2(bu[p]);
            if (has_lora) {
                const float2 lf = hc_w5b6_bf162_to_f2(lu[p]);
                const __nv_bfloat162 bs = __floats2bfloat162_rn(bf.x + lf.x, bf.y + lf.y);
                bf = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&bs));
            }
            const __nv_bfloat162 nx = __floats2bfloat162_rn(fmaf(bf.x, ws, v2.x), fmaf(bf.y, ws, v2.y));
            xov[p] = nx;
            v2 = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&nx));
        }
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, ss));
        xf[p * 2 + 0] = v2.x;
        xf[p * 2 + 1] = v2.y;
    }

    if constexpr (DO_WRITEBACK) {
        *reinterpret_cast<uint4*>(X + x_off) = xout;
    }

    // Intra-CTA RMSNorm across all 2048 channels of stream `st` (ZERO inter-CTA sync!)
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    __shared__ float sh_ss[8];
    __shared__ float sh_ir_val;
    if (lane == 0) sh_ss[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sh_ss[lane] : 0.0f;
        tot += __shfl_down_sync(0xffffffffu, tot, 4);
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) {
            const float ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            sh_ir_val = ir;
            if (inv_rms_out != nullptr) inv_rms_out[static_cast<size_t>(tk) * 4 + st] = ir;
        }
    }
    __syncthreads();

    const float ir = sh_ir_val;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + col_base));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + col_base + 4));
    float v[8] = {
        xf[0] * (g0.x * ir), xf[1] * (g0.y * ir), xf[2] * (g0.z * ir), xf[3] * (g0.w * ir),
        xf[4] * (g1.x * ir), xf[5] * (g1.y * ir), xf[6] * (g1.z * ir), xf[7] * (g1.w * ir)
    };

    // ONCE-only 2T-MXF4 quantization of normalized X_norm[tk, st, 0..2047]
    uint32_t q_hi, q_lo;
    uint8_t  s_hi, s_lo;
    hc_w5b6_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);

    const size_t q_off = static_cast<size_t>(tk) * 1024 + static_cast<size_t>(st) * 256 + tid;
    X_q4_hi[q_off] = q_hi;
    const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane & 7);
    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t*>(X_s1_hi + static_cast<size_t>(tk) * 512 + static_cast<size_t>(st) * 128)[tid >> 3] = sp_hi;
    }
    if constexpr (TWO_TERM) {
        X_q4_lo[q_off] = q_lo;
        const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane & 7);
        if ((lane & 7) == 0) {
            reinterpret_cast<uint32_t*>(X_s1_lo + static_cast<size_t>(tk) * 512 + static_cast<size_t>(st) * 128)[tid >> 3] = sp_lo;
        }
    }

    // Optional fused W_inj dot product using already-normalized `v[0..7]` in registers (W_inj is 16 KB/stream -> L1/L2-hot!)
    if constexpr (HAS_INJ) {
        __shared__ float sh_dot[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(
                W_inj + static_cast<size_t>(r) * 8192 + col_base));
            const float2 w0 = hc_w5b6_bf162_to_f2(wraw.x);
            const float2 w1 = hc_w5b6_bf162_to_f2(wraw.y);
            const float2 w2 = hc_w5b6_bf162_to_f2(wraw.z);
            const float2 w3 = hc_w5b6_bf162_to_f2(wraw.w);
            float dot = fmaf(v[0], w0.x, fmaf(v[1], w0.y, fmaf(v[2], w1.x, v[3] * w1.y)));
            dot = fmaf(v[4], w2.x, fmaf(v[5], w2.y, fmaf(v[6], w3.x, fmaf(v[7], w3.y, dot))));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (lane == 0) sh_dot[r][warp] = dot;
        }
        __syncthreads();
        if (warp == 0 && lane < 4) {
            const float sum = (sh_dot[lane][0] + sh_dot[lane][1] + sh_dot[lane][2] + sh_dot[lane][3])
                            + (sh_dot[lane][4] + sh_dot[lane][5] + sh_dot[lane][6] + sh_dot[lane][7]);
            partial_inj[(static_cast<size_t>(tk) * 4 + st) * 4 + lane] = sum;
        }
    }
}

// Wave 10C (WT-10C): Fused MoE FP32->BF16 + Shared-Gate + HC Writeback + RMSNorm + W_inj + 2T-MXF4 Quant!
//   - Fuses `moe_f32_shared_hc_wb_kernel` from layer `li` directly into layer `li + 1` Attn HC Stage 1!
//   - Kills 37-38 kernel launches + `20.5 MB` @ T=32 / `10.5 MB` @ T=16 of `[T, 4, 2048]` BF16 `dX` R+W!
//   - All 4 stream CTAs `(tk, st=0..3)` read `moe_y_f32[tk]` read-only (ZERO race!); next layer's
//     `moe_mxf4_quant_x_zero_y_kernel<..., true>` clears `y_f32` for free in its existing launch!
template <bool HAS_INJ, bool TWO_TERM = true>
__global__ __launch_bounds__(256, 4)
void hc_w8a2_s1_moe_wb_rms_inj_quant_kernel(
    __nv_bfloat16*       __restrict__ X,           // [T, 8192] BF16 (updated in-place ONCE!)
    const float*         __restrict__ moe_y_f32,   // [T, 2048] FP32 L2-hot MoE output
    const __nv_bfloat16* __restrict__ shared_out,  // [T, 2048] BF16 L2-hot shared expert output
    const __nv_bfloat16* __restrict__ mlp_x_in,    // [T, 2048] BF16 L2-hot MLP input (for shared gate)
    const __nv_bfloat16* __restrict__ w_sh_gate,   // [2048]    BF16 shared expert gate weight (nullable)
    const float*         __restrict__ prev_inj,    // [T, 4]    FP32 previous layer MLP HC inj
    const float*         __restrict__ gamma,       // [8192]    FP32
    const __nv_bfloat16* __restrict__ W_inj,       // [4, 8192] BF16 (unused if !HAS_INJ)
    uint32_t*            __restrict__ X_q4_hi,     // [T, 1024] E2M1
    uint8_t*             __restrict__ X_s1_hi,     // [T, 512]  UE4M3
    uint32_t*            __restrict__ X_q4_lo,     // [T, 1024] E2M1 (unused if !TWO_TERM)
    uint8_t*             __restrict__ X_s1_lo,     // [T, 512]  UE4M3 (unused if !TWO_TERM)
    float*               __restrict__ inv_rms_out, // [T, 4]    FP32
    float*               __restrict__ partial_inj, // [T, 4, 4] FP32 (unused if !HAS_INJ)
    int T, float eps
) {
    const int tk = static_cast<int>(blockIdx.x);
    const int st = static_cast<int>(blockIdx.y); // 0..3
    if (tk >= T) return;

    const int tid      = threadIdx.x; // 0..255 (8 warps)
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int ch0      = tid * 8;         // 0, 8, ..., 2040
    const int col_base = st * 2048 + ch0; // 0..8184

    __shared__ float sh_ss[8];
    __shared__ float sh_scalar; // reused for g_sh then inv_rms!

    // 1) Shared expert scalar sigmoid gate: dot(mlp_x_in[tk], w_sh_gate) across 256 threads x 8 elems = 2048!
    float g_sh = 1.0f;
    if (w_sh_gate != nullptr) {
        const uint4 mx_raw = __ldg(reinterpret_cast<const uint4*>(mlp_x_in + static_cast<size_t>(tk) * 2048 + ch0));
        const uint4 wg_raw = __ldg(reinterpret_cast<const uint4*>(w_sh_gate + ch0));
        float dot = 0.0f;
        dot = fmaf(__uint_as_float(mx_raw.x << 16),         __uint_as_float(wg_raw.x << 16),         dot);
        dot = fmaf(__uint_as_float(mx_raw.x & 0xFFFF0000u), __uint_as_float(wg_raw.x & 0xFFFF0000u), dot);
        dot = fmaf(__uint_as_float(mx_raw.y << 16),         __uint_as_float(wg_raw.y << 16),         dot);
        dot = fmaf(__uint_as_float(mx_raw.y & 0xFFFF0000u), __uint_as_float(wg_raw.y & 0xFFFF0000u), dot);
        dot = fmaf(__uint_as_float(mx_raw.z << 16),         __uint_as_float(wg_raw.z << 16),         dot);
        dot = fmaf(__uint_as_float(mx_raw.z & 0xFFFF0000u), __uint_as_float(wg_raw.z & 0xFFFF0000u), dot);
        dot = fmaf(__uint_as_float(mx_raw.w << 16),         __uint_as_float(wg_raw.w << 16),         dot);
        dot = fmaf(__uint_as_float(mx_raw.w & 0xFFFF0000u), __uint_as_float(wg_raw.w & 0xFFFF0000u), dot);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        if (lane == 0) sh_ss[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? sh_ss[lane] : 0.0f;
            tot += __shfl_down_sync(0xffffffffu, tot, 4);
            tot += __shfl_down_sync(0xffffffffu, tot, 2);
            tot += __shfl_down_sync(0xffffffffu, tot, 1);
            if (lane == 0) sh_scalar = 1.0f / (1.0f + __expf(-tot));
        }
        __syncthreads();
        g_sh = sh_scalar;
    }

    // 2) Single-pass MoE FP32->BF16 + gated shared add + HC writeback into `X` + RMS sum-of-squares!
    const float ws = 2.0f / (1.0f + __expf(-__ldg(prev_inj + static_cast<size_t>(tk) * 4 + st)));
    const size_t x_off  = static_cast<size_t>(tk) * 8192 + col_base;
    const size_t h_off  = static_cast<size_t>(tk) * 2048 + ch0;
    const uint4  xraw   = __ldg(reinterpret_cast<const uint4*>(X + x_off));
    const float4 mf0    = __ldg(reinterpret_cast<const float4*>(moe_y_f32 + h_off));
    const float4 mf1    = __ldg(reinterpret_cast<const float4*>(moe_y_f32 + h_off + 4));
    const uint4  sh_raw = __ldg(reinterpret_cast<const uint4*>(shared_out + h_off));

    const __nv_bfloat162 mb0 = __floats2bfloat162_rn(mf0.x, mf0.y);
    const __nv_bfloat162 mb1 = __floats2bfloat162_rn(mf0.z, mf0.w);
    const __nv_bfloat162 mb2 = __floats2bfloat162_rn(mf1.x, mf1.y);
    const __nv_bfloat162 mb3 = __floats2bfloat162_rn(mf1.z, mf1.w);
    const uint32_t mu[4] = {
        *reinterpret_cast<const uint32_t*>(&mb0),
        *reinterpret_cast<const uint32_t*>(&mb1),
        *reinterpret_cast<const uint32_t*>(&mb2),
        *reinterpret_cast<const uint32_t*>(&mb3)
    };
    const uint32_t xu[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
    const uint32_t su[4] = {sh_raw.x, sh_raw.y, sh_raw.z, sh_raw.w};

    float xf[8];
    float ss = 0.0f;
    uint4 xout;
    auto* xov = reinterpret_cast<__nv_bfloat162*>(&xout);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 x2 = hc_w5b6_bf162_to_f2(xu[p]);
        const float2 m2 = hc_w5b6_bf162_to_f2(mu[p]);
        const float2 s2 = hc_w5b6_bf162_to_f2(su[p]);
        const float c0 = fmaf(g_sh, s2.x, m2.x);
        const float c1 = fmaf(g_sh, s2.y, m2.y);
        const __nv_bfloat162 nx = __floats2bfloat162_rn(fmaf(c0, ws, x2.x), fmaf(c1, ws, x2.y));
        xov[p] = nx;
        const float2 v2 = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&nx));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, ss));
        xf[p * 2 + 0] = v2.x;
        xf[p * 2 + 1] = v2.y;
    }

    *reinterpret_cast<uint4*>(X + x_off) = xout;

    // 3) Intra-CTA RMSNorm across all 2048 channels of stream `st`
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sh_ss[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sh_ss[lane] : 0.0f;
        tot += __shfl_down_sync(0xffffffffu, tot, 4);
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) {
            const float ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            sh_scalar = ir;
            if (inv_rms_out != nullptr) inv_rms_out[static_cast<size_t>(tk) * 4 + st] = ir;
        }
    }
    __syncthreads();

    const float ir = sh_scalar;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + col_base));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + col_base + 4));
    float v[8] = {
        xf[0] * (g0.x * ir), xf[1] * (g0.y * ir), xf[2] * (g0.z * ir), xf[3] * (g0.w * ir),
        xf[4] * (g1.x * ir), xf[5] * (g1.y * ir), xf[6] * (g1.z * ir), xf[7] * (g1.w * ir)
    };

    // 4) ONCE-only 2T-MXF4 quantization of normalized X_norm[tk, st, 0..2047]
    uint32_t q_hi, q_lo;
    uint8_t  s_hi, s_lo;
    hc_w5b6_quant8_pair<TWO_TERM>(v, q_hi, s_hi, q_lo, s_lo);

    const size_t q_off = static_cast<size_t>(tk) * 1024 + static_cast<size_t>(st) * 256 + tid;
    X_q4_hi[q_off] = q_hi;
    const uint32_t sp_hi = hc_nvfp4_pack4_scales_even(s_hi, lane & 7);
    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t*>(X_s1_hi + static_cast<size_t>(tk) * 512 + static_cast<size_t>(st) * 128)[tid >> 3] = sp_hi;
    }
    if constexpr (TWO_TERM) {
        X_q4_lo[q_off] = q_lo;
        const uint32_t sp_lo = hc_nvfp4_pack4_scales_even(s_lo, lane & 7);
        if ((lane & 7) == 0) {
            reinterpret_cast<uint32_t*>(X_s1_lo + static_cast<size_t>(tk) * 512 + static_cast<size_t>(st) * 128)[tid >> 3] = sp_lo;
        }
    }

    // 5) Optional fused W_inj dot product using already-normalized `v[0..7]` in registers
    if constexpr (HAS_INJ) {
        __shared__ float sh_dot[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(
                W_inj + static_cast<size_t>(r) * 8192 + col_base));
            const float2 w0 = hc_w5b6_bf162_to_f2(wraw.x);
            const float2 w1 = hc_w5b6_bf162_to_f2(wraw.y);
            const float2 w2 = hc_w5b6_bf162_to_f2(wraw.z);
            const float2 w3 = hc_w5b6_bf162_to_f2(wraw.w);
            float dot = fmaf(v[0], w0.x, fmaf(v[1], w0.y, fmaf(v[2], w1.x, v[3] * w1.y)));
            dot = fmaf(v[4], w2.x, fmaf(v[5], w2.y, fmaf(v[6], w3.x, fmaf(v[7], w3.y, dot))));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (lane == 0) sh_dot[r][warp] = dot;
        }
        __syncthreads();
        if (warp == 0 && lane < 4) {
            const float sum = (sh_dot[lane][0] + sh_dot[lane][1] + sh_dot[lane][2] + sh_dot[lane][3])
                            + (sh_dot[lane][4] + sh_dot[lane][5] + sh_dot[lane][6] + sh_dot[lane][7]);
            partial_inj[(static_cast<size_t>(tk) * 4 + st) * 4 + lane] = sum;
        }
    }
}

template <bool HAS_INJ, int T_MAX, bool TWO_TERM = true>
__global__ __launch_bounds__(128, 4)
void hc_w8a2_s2_down_preq_kernel(
    const uint32_t* __restrict__ X_q4_hi,      // [T, 1024] pre-quantized E2M1 (L2-hot!)
    const uint8_t*  __restrict__ X_s1_hi,      // [T, 512]  UE4M3
    const uint32_t* __restrict__ X_q4_lo,      // [T, 1024] E2M1 (unused if !TWO_TERM)
    const uint8_t*  __restrict__ X_s1_lo,      // [T, 512]  UE4M3 (unused if !TWO_TERM)
    const uint32_t* __restrict__ W_down_q4,    // [256, 1024] E2M1
    const uint8_t*  __restrict__ W_down_s1,    // [256, 512]  UE4M3
    const float*    __restrict__ W_down_s2,    // [1] FP32 (nullable -> 1.0f)
    const float*    __restrict__ partial_inj,  // [T, 4, 4] FP32 (unused if !HAS_INJ)
    float*          __restrict__ partial_down, // [16, 8, T_MAX, 16] FP32 (only 256 KB!)
    uint32_t*       __restrict__ M_q4_hi,      // [T, 32] pre-quantized 2T M_down E2M1
    uint8_t*        __restrict__ M_s1_hi,      // [T, 16] UE4M3
    uint32_t*       __restrict__ M_q4_lo,      // [T, 32] E2M1 (unused if !TWO_TERM)
    uint8_t*        __restrict__ M_s1_lo,      // [T, 16] UE4M3 (unused if !TWO_TERM)
    float*          __restrict__ Inj_out,      // [T, 4] FP32 (finalized by bx==0 if HAS_INJ)
    uint32_t*       __restrict__ sk_done,      // [16] self-resetting turnstile
    int T
) {
    static_assert(T_MAX == 16 || T_MAX == 32, "T_MAX must be 16 or 32");
    constexpr int SK       = 8;
    constexpr int N_TILES  = T_MAX / 8;
    constexpr int X_PASSES = T_MAX / 16; // 1 for T_MAX=16, 2 for T_MAX=32

    const int bx     = static_cast<int>(blockIdx.x); // 0..15 -> 16 rows = 1 g16 group of M_down!
    const int sk     = static_cast<int>(blockIdx.y); // 0..7  -> 1024 K-elems = 4 x k256!
    const int r_base = bx * 16;
    const int tid    = threadIdx.x; // 0..127 (4 warps = 4 kh-warps x k64 = k256)
    const int warp   = tid >> 5;    // 0..3
    const int lane   = tid & 31;
    const int g      = lane >> 2;   // 0..7
    const int tl     = lane & 3;    // 0..3
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    union ShUnion {
        struct {
            alignas(16) uint32_t w[16][36];
            alignas(16) uint32_t sw[16][4];
            alignas(16) uint32_t x_hi[T_MAX][36];
            alignas(16) uint32_t sx_hi[T_MAX][4];
            alignas(16) uint32_t x_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 36 : 1];
            alignas(16) uint32_t sx_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 4 : 1];
        } k;
        alignas(16) float red[4][T_MAX][20];
    };
    __shared__ alignas(16) ShUnion sh;
    __shared__ int sh_is_last;

    float d_hi[N_TILES][4];
    float d_lo[TWO_TERM ? N_TILES : 1][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d_hi[nt][0] = d_hi[nt][1] = d_hi[nt][2] = d_hi[nt][3] = 0.0f;
        if constexpr (TWO_TERM) {
            d_lo[nt][0] = d_lo[nt][1] = d_lo[nt][2] = d_lo[nt][3] = 0.0f;
        }
    }

    const uint32_t* W_s32     = reinterpret_cast<const uint32_t*>(W_down_s1);
    const uint32_t* X_s32_hi  = reinterpret_cast<const uint32_t*>(X_s1_hi);
    const uint32_t* X_s32_lo  = reinterpret_cast<const uint32_t*>(X_s1_lo);

    const int w_r  = tid >> 3;      // 0..15
    const int w_c4 = (tid & 7) * 4; // 0, 4, ..., 28
    const int sw_r = tid >> 2;      // 0..15 (for tid < 64)
    const int sw_c = tid & 3;       // 0..3
    const uint32_t* w_base_ptr  = W_down_q4 + static_cast<size_t>(r_base + w_r) * 1024 + sk * 128 + w_c4;
    const uint32_t* sw_base_ptr = W_s32 + static_cast<size_t>(r_base + (sw_r & 15)) * 128 + sk * 16 + sw_c;

    const int x_r  = tid >> 3;      // 0..15
    const int x_c4 = (tid & 7) * 4; // 0, 4, ..., 28
    const int xs_t = tid >> 2;      // 0..31
    const int xs_c = tid & 3;       // 0..3

    // Prologue: fire iter 0 streaming W_down loads upfront
    uint4    w_cur  = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(w_base_ptr), l2_pol);
    uint32_t sw_cur = (tid < 64) ? hc_w5b6_ldg_na_u32(sw_base_ptr, l2_pol) : 0u;

    const int ko = warp * 8;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int ku_off = sk * 128 + it * 32;
        const int ks_off = sk * 16  + it * 4;

        // Load L2-hot pre-quantized X_norm into SMEM while W_down arrives
        #pragma unroll
        for (int xp = 0; xp < X_PASSES; ++xp) {
            const int tk = xp * 16 + x_r;
            const bool ok = (tk < T);
            const uint4 xh = ok
                ? __ldg(reinterpret_cast<const uint4*>(X_q4_hi + static_cast<size_t>(tk) * 1024 + ku_off + x_c4))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh.k.x_hi[tk][x_c4]) = xh;
            if constexpr (TWO_TERM) {
                const uint4 xl = ok
                    ? __ldg(reinterpret_cast<const uint4*>(X_q4_lo + static_cast<size_t>(tk) * 1024 + ku_off + x_c4))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh.k.x_lo[tk][x_c4]) = xl;
            }
        }
        if (xs_t < T_MAX) {
            const bool ok = (xs_t < T);
            sh.k.sx_hi[xs_t][xs_c] = ok ? __ldg(X_s32_hi + static_cast<size_t>(xs_t) * 128 + ks_off + xs_c) : 0u;
            if constexpr (TWO_TERM) {
                sh.k.sx_lo[xs_t][xs_c] = ok ? __ldg(X_s32_lo + static_cast<size_t>(xs_t) * 128 + ks_off + xs_c) : 0u;
            }
        }

        *reinterpret_cast<uint4*>(&sh.k.w[w_r][w_c4]) = w_cur;
        if (tid < 64) sh.k.sw[sw_r][sw_c] = sw_cur;
        __syncthreads();

        // Prefetch next iteration's W_down to overlap HBM RTT with 4-8 TC MMAs!
        if (it + 1 < 4) {
            w_cur  = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(w_base_ptr + (it + 1) * 32), l2_pol);
            sw_cur = (tid < 64) ? hc_w5b6_ldg_na_u32(sw_base_ptr + (it + 1) * 4, l2_pol) : 0u;
        }

        const uint32_t a[4] = {
            sh.k.w[g][ko + tl],     sh.k.w[g + 8][ko + tl],
            sh.k.w[g][ko + 4 + tl], sh.k.w[g + 8][ko + 4 + tl]
        };
        const uint32_t sa = (tl == 0) ? sh.k.sw[g][warp]
                                      : ((tl == 1) ? sh.k.sw[g + 8][warp] : 0u);

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tok = nt * 8 + g;
            const uint32_t b_hi[2] = { sh.k.x_hi[tok][ko + tl], sh.k.x_hi[tok][ko + 4 + tl] };
            const uint32_t sb_hi   = (tl == 0) ? sh.k.sx_hi[tok][warp] : 0u;
            hc_nvfp4_mma_m16n8k64(d_hi[nt], a, b_hi, sa, sb_hi);
            if constexpr (TWO_TERM) {
                const uint32_t b_lo[2] = { sh.k.x_lo[tok][ko + tl], sh.k.x_lo[tok][ko + 4 + tl] };
                const uint32_t sb_lo   = (tl == 0) ? sh.k.sx_lo[tok][warp] : 0u;
                hc_nvfp4_mma_m16n8k64(d_lo[nt], a, b_lo, sa, sb_lo);
            }
        }
        __syncthreads();
    }

    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tk0 = nt * 8 + tl * 2;
        const int tk1 = tk0 + 1;
        sh.red[warp][tk0][g]     = comb(d_hi[nt][0], d_lo[TWO_TERM ? nt : 0][0]);
        sh.red[warp][tk1][g]     = comb(d_hi[nt][1], d_lo[TWO_TERM ? nt : 0][1]);
        sh.red[warp][tk0][g + 8] = comb(d_hi[nt][2], d_lo[TWO_TERM ? nt : 0][2]);
        sh.red[warp][tk1][g + 8] = comb(d_hi[nt][3], d_lo[TWO_TERM ? nt : 0][3]);
    }
    __syncthreads();

    // Coalesced float4 intra-CTA kh=0..3 reduction -> STG.E.CG.128 to partial_down (only 256 KB total!)
    const int tk_w = tid >> 2; // 0..31
    const int c4_w = tid & 3;  // 0..3 -> cols c4_w*4 .. +3 (16 rows!)
    if (tk_w < T && tk_w < T_MAX) {
        const float4 v0 = *reinterpret_cast<const float4*>(&sh.red[0][tk_w][c4_w * 4]);
        const float4 v1 = *reinterpret_cast<const float4*>(&sh.red[1][tk_w][c4_w * 4]);
        const float4 v2 = *reinterpret_cast<const float4*>(&sh.red[2][tk_w][c4_w * 4]);
        const float4 v3 = *reinterpret_cast<const float4*>(&sh.red[3][tk_w][c4_w * 4]);
        const float4 sum4 = make_float4(
            v0.x + v1.x + v2.x + v3.x,
            v0.y + v1.y + v2.y + v3.y,
            v0.z + v1.z + v2.z + v3.z,
            v0.w + v1.w + v2.w + v3.w);
        const size_t p_off = ((static_cast<size_t>(bx) * SK + sk) * T_MAX + tk_w) * 16 + c4_w * 4;
        hc_w5b6_stg_cg_f4(&partial_down[p_off], sum4);
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
        if (prev == static_cast<uint32_t>(SK - 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&sk_done[bx]), "r"(0u) : "memory");
#else
            sk_done[bx] = 0u;
#endif
            sh_is_last = 1;
        } else {
            sh_is_last = 0;
        }
    }
    __syncthreads();
    if (!sh_is_last) return;

    // Optional: bx == 0 reduces 2 KB L2-hot `partial_inj[T, 4, 4]` -> `Inj_out[T, 4]` (0 extra launches!)
    if constexpr (HAS_INJ) {
        if (bx == 0 && tid < T && Inj_out != nullptr) {
            const float4 p0 = __ldg(reinterpret_cast<const float4*>(partial_inj + (static_cast<size_t>(tid) * 4 + 0) * 4));
            const float4 p1 = __ldg(reinterpret_cast<const float4*>(partial_inj + (static_cast<size_t>(tid) * 4 + 1) * 4));
            const float4 p2 = __ldg(reinterpret_cast<const float4*>(partial_inj + (static_cast<size_t>(tid) * 4 + 2) * 4));
            const float4 p3 = __ldg(reinterpret_cast<const float4*>(partial_inj + (static_cast<size_t>(tid) * 4 + 3) * 4));
            *reinterpret_cast<float4*>(Inj_out + static_cast<size_t>(tid) * 4) = make_float4(
                (p0.x + p1.x + p2.x + p3.x) * 0.25f,
                (p0.y + p1.y + p2.y + p3.y) * 0.25f,
                (p0.z + p1.z + p2.z + p3.z) * 0.25f,
                (p0.w + p1.w + p2.w + p3.w) * 0.25f);
        }
    }

    // Last CTA: reduce SK=8 partials -> SiLU -> BF16 round -> ONCE-only 2T-MXF4 quant of g16 group `bx`!
    const float s2_q = ((W_down_s2 != nullptr) ? __ldg(W_down_s2) : 1.0f) * 0.25f;
    const size_t bx_base = static_cast<size_t>(bx) * SK * T_MAX * 16ULL;
    const size_t sk_step = static_cast<size_t>(T_MAX) * 16ULL;

    const int tk_r  = tid >> 2; // 0..31 (uniform across each 4-lane group!)
    const int lane4 = tid & 3;  // 0..3
    if (tk_r < T && tk_r < T_MAX) {
        const unsigned act_mask = __activemask();
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const size_t off0 = bx_base + static_cast<size_t>(tk_r) * 16 + lane4 * 4;
        #pragma unroll
        for (int s = 0; s < SK; ++s) {
            const float4 p = hc_w5b6_ldg_cg_f4(&partial_down[off0 + static_cast<size_t>(s) * sk_step]);
            acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
        }
        const float x0 = acc.x * s2_q, x1 = acc.y * s2_q, x2 = acc.z * s2_q, x3 = acc.w * s2_q;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0 / (1.0f + __expf(-x0)), x1 / (1.0f + __expf(-x1)));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2 / (1.0f + __expf(-x2)), x3 / (1.0f + __expf(-x3)));
        const float2 r0 = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&b0));
        const float2 r1 = hc_w5b6_bf162_to_f2(*reinterpret_cast<const uint32_t*>(&b1));
        const float f00 = r0.x, f01 = r0.y, f10 = r1.x, f11 = r1.y;

        float ax = fmaxf(fmaxf(fabsf(f00), fabsf(f01)), fmaxf(fabsf(f10), fabsf(f11)));
        ax = fmaxf(ax, __shfl_xor_sync(act_mask, ax, 2, 4));
        ax = fmaxf(ax, __shfl_xor_sync(act_mask, ax, 1, 4));

        const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        const __nv_fp8_e4m3 fp8_hi(sc_raw);
        const float sc_hi  = static_cast<float>(fp8_hi);
        const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

        float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
        uint32_t hw16_hi;
        if constexpr (TWO_TERM) {
            const uint32_t q0 = hc_nvfp4_quant_e2m1x2_hw(f00 * inv_hi, f01 * inv_hi, d00, d01);
            const uint32_t q1 = hc_nvfp4_quant_e2m1x2_hw(f10 * inv_hi, f11 * inv_hi, d10, d11);
            hw16_hi = q0 | (q1 << 8);
        } else {
            hw16_hi = hc_w5b6_quant_e2m1x4_nodeq(f00 * inv_hi, f01 * inv_hi, f10 * inv_hi, f11 * inv_hi);
        }
        uint32_t p_hi = hw16_hi << ((lane4 & 1) * 16);
        p_hi |= __shfl_xor_sync(act_mask, p_hi, 1, 2);
        const uint32_t o_hi = __shfl_xor_sync(act_mask, p_hi, 2, 4);
        if (lane4 == 0) {
            *reinterpret_cast<uint2*>(M_q4_hi + static_cast<size_t>(tk_r) * 32 + bx * 2) = make_uint2(p_hi, o_hi);
            M_s1_hi[static_cast<size_t>(tk_r) * 16 + bx] = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
        }

        if constexpr (TWO_TERM) {
            constexpr float kResScale = 16.0f;
            const float e00 = (f00 - d00 * sc_hi) * kResScale;
            const float e01 = (f01 - d01 * sc_hi) * kResScale;
            const float e10 = (f10 - d10 * sc_hi) * kResScale;
            const float e11 = (f11 - d11 * sc_hi) * kResScale;
            float ar = fmaxf(fmaxf(fabsf(e00), fabsf(e01)), fmaxf(fabsf(e10), fabsf(e11)));
            ar = fmaxf(ar, __shfl_xor_sync(act_mask, ar, 2, 4));
            ar = fmaxf(ar, __shfl_xor_sync(act_mask, ar, 1, 4));

            const float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
            const float inv_lo = (ar > 0.0f) ? (1.0f / static_cast<float>(fp8_lo)) : 0.0f;

            const uint32_t hw16_lo = hc_w5b6_quant_e2m1x4_nodeq(e00 * inv_lo, e01 * inv_lo, e10 * inv_lo, e11 * inv_lo);
            uint32_t p_lo = hw16_lo << ((lane4 & 1) * 16);
            p_lo |= __shfl_xor_sync(act_mask, p_lo, 1, 2);
            const uint32_t o_lo = __shfl_xor_sync(act_mask, p_lo, 2, 4);
            if (lane4 == 0) {
                *reinterpret_cast<uint2*>(M_q4_lo + static_cast<size_t>(tk_r) * 32 + bx * 2) = make_uint2(p_lo, o_lo);
                M_s1_lo[static_cast<size_t>(tk_r) * 16 + bx] = (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
            }
        }
    }
}

// Stage 3A (`128` CTAs x `256T`, EMIT_MXF4_1T = true, NO X writeback needed, unioned 20.5 KB SMEM!)
template <int T_MAX, bool TWO_TERM = true>
__global__ __launch_bounds__(256, 3)
void hc_w8a2_s3_up_mix_128cta_mxf4_preq_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, 8192] BF16 (ALREADY written back by Stage 1!)
    const float*         __restrict__ inv_rms,    // [T, 4]    FP32
    const float*         __restrict__ gamma,      // [8192]    FP32
    const uint32_t*      __restrict__ M_q4_hi,    // [T, 32]   pre-quantized E2M1 (L2-hot!)
    const uint8_t*       __restrict__ M_s1_hi,    // [T, 16]   UE4M3
    const uint32_t*      __restrict__ M_q4_lo,    // [T, 32]   E2M1 (unused if !TWO_TERM)
    const uint8_t*       __restrict__ M_s1_lo,    // [T, 16]   UE4M3 (unused if !TWO_TERM)
    const uint32_t*      __restrict__ W_up_q4,    // [8192, 32] E2M1
    const uint8_t*       __restrict__ W_up_s1,    // [8192, 16] UE4M3
    const float*         __restrict__ W_up_s2,    // [1]        FP32 (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_out,      // [T, 2048]  BF16
    uint32_t*            __restrict__ Y_mxf4_q4,  // [T, 256]   1T E2M1
    uint8_t*             __restrict__ Y_mxf4_s1,  // [T, 128]   1T UE4M3
    int T
) {
    static_assert(T_MAX == 16 || T_MAX == 32, "T_MAX must be 16 or 32");
    constexpr int N_TILES   = T_MAX / 8;
    constexpr int PASSES_8W = T_MAX / 8;

    const int i_base = static_cast<int>(blockIdx.x) * 16;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tl     = lane & 3;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    union ShUnion {
        struct {
            alignas(16) uint32_t w[64][36];
            alignas(16) uint32_t sw[64][4];
            alignas(16) uint32_t m_hi[T_MAX][36];
            alignas(16) uint32_t sm_hi[T_MAX][4];
            alignas(16) uint32_t m_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 36 : 1];
            alignas(16) uint32_t sm_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 4 : 1];
        } k;
        alignas(16) float sm[2][T_MAX][68];
    };
    __shared__ alignas(16) ShUnion sh;
    __shared__ float sh_ir[T_MAX][4];

    // 1) Fire 2x upfront streaming `LDG.E.NA.128` for 64 rows of W_up + 1x scale!
    const int w_r0  = tid >> 3;
    const int w_r1  = 32 + w_r0;
    const int w_c4  = (tid & 7) * 4;
    const int gr0   = (w_r0 >> 4) * 2048 + i_base + (w_r0 & 15);
    const int gr1   = (w_r1 >> 4) * 2048 + i_base + (w_r1 & 15);
    const uint4 w_v0 = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(gr0) * 32 + w_c4), l2_pol);
    const uint4 w_v1 = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(gr1) * 32 + w_c4), l2_pol);

    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_up_s1);
    const int sw_r  = tid >> 2;
    const int sw_c  = tid & 3;
    const int g_sr  = (sw_r >> 4) * 2048 + i_base + (sw_r & 15);
    const uint32_t sw_val = hc_w5b6_ldg_na_u32(W_s32 + static_cast<size_t>(g_sr) * 4 + sw_c, l2_pol);

    if (tid < T_MAX * 4) {
        const int tk = tid >> 2;
        const int st = tid & 3;
        sh_ir[tk][st] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + st) : 0.0f;
    }

    // 2) Direct L2-hot pre-quantized 2T M_down load (ZERO inline M quantization!)
    const int mt   = tid >> 3;      // 0..31
    const int mc4  = (tid & 7) * 4; // 0, 4, ..., 28
    if (mt < T_MAX) {
        const bool ok = (mt < T);
        *reinterpret_cast<uint4*>(&sh.k.m_hi[mt][mc4]) = ok
            ? __ldg(reinterpret_cast<const uint4*>(M_q4_hi + static_cast<size_t>(mt) * 32 + mc4))
            : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (TWO_TERM) {
            *reinterpret_cast<uint4*>(&sh.k.m_lo[mt][mc4]) = ok
                ? __ldg(reinterpret_cast<const uint4*>(M_q4_lo + static_cast<size_t>(mt) * 32 + mc4))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const int mst = tid >> 2; // 0..63
    const int msc = tid & 3;  // 0..3
    if (mst < T_MAX) {
        const bool ok = (mst < T);
        const uint32_t* Ms_hi = reinterpret_cast<const uint32_t*>(M_s1_hi);
        sh.k.sm_hi[mst][msc] = ok ? __ldg(Ms_hi + static_cast<size_t>(mst) * 4 + msc) : 0u;
        if constexpr (TWO_TERM) {
            const uint32_t* Ms_lo = reinterpret_cast<const uint32_t*>(M_s1_lo);
            sh.k.sm_lo[mst][msc] = ok ? __ldg(Ms_lo + static_cast<size_t>(mst) * 4 + msc) : 0u;
        }
    }

    *reinterpret_cast<uint4*>(&sh.k.w[w_r0][w_c4]) = w_v0;
    *reinterpret_cast<uint4*>(&sh.k.w[w_r1][w_c4]) = w_v1;
    sh.k.sw[sw_r][sw_c] = sw_val;
    __syncthreads();

    // 3) 8 warps = 4 stream-warps (16 ch each) x 2 kh-warps (2 x k64 steps!)
    const int s_warp  = warp >> 1;
    const int kh_warp = warp & 1;
    const int r_off   = s_warp * 16;

    float d_hi[N_TILES][4];
    float d_lo[TWO_TERM ? N_TILES : 1][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_hi[nt_i][0] = d_hi[nt_i][1] = d_hi[nt_i][2] = d_hi[nt_i][3] = 0.0f;
        if constexpr (TWO_TERM) d_lo[nt_i][0] = d_lo[nt_i][1] = d_lo[nt_i][2] = d_lo[nt_i][3] = 0.0f;
    }

    #pragma unroll
    for (int kh_loc = 0; kh_loc < 2; ++kh_loc) {
        const int kh = kh_warp * 2 + kh_loc;
        const int ko = kh * 8;
        const uint32_t a[4] = {
            sh.k.w[r_off + g][ko + tl],     sh.k.w[r_off + g + 8][ko + tl],
            sh.k.w[r_off + g][ko + 4 + tl], sh.k.w[r_off + g + 8][ko + 4 + tl]
        };
        const uint32_t sa = (tl == 0) ? sh.k.sw[r_off + g][kh]
                                      : ((tl == 1) ? sh.k.sw[r_off + g + 8][kh] : 0u);
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const int tok = nt_i * 8 + g;
            const uint32_t b_hi[2] = { sh.k.m_hi[tok][ko + tl], sh.k.m_hi[tok][ko + 4 + tl] };
            const uint32_t sb_hi   = (tl == 0) ? sh.k.sm_hi[tok][kh] : 0u;
            hc_nvfp4_mma_m16n8k64(d_hi[nt_i], a, b_hi, sa, sb_hi);
            if constexpr (TWO_TERM) {
                const uint32_t b_lo[2] = { sh.k.m_lo[tok][ko + tl], sh.k.m_lo[tok][ko + 4 + tl] };
                const uint32_t sb_lo   = (tl == 0) ? sh.k.sm_lo[tok][kh] : 0u;
                hc_nvfp4_mma_m16n8k64(d_lo[nt_i], a, b_lo, sa, sb_lo);
            }
        }
    }
    __syncthreads(); // ensure all warps finish reading sh.k before writing unioned sh.sm!

    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + tl * 2;
        const int tk1 = tk0 + 1;
        sh.sm[kh_warp][tk0][r_off + g]     = comb(d_hi[nt_i][0], d_lo[TWO_TERM ? nt_i : 0][0]);
        sh.sm[kh_warp][tk1][r_off + g]     = comb(d_hi[nt_i][1], d_lo[TWO_TERM ? nt_i : 0][1]);
        sh.sm[kh_warp][tk0][r_off + g + 8] = comb(d_hi[nt_i][2], d_lo[TWO_TERM ? nt_i : 0][2]);
        sh.sm[kh_warp][tk1][r_off + g + 8] = comb(d_hi[nt_i][3], d_lo[TWO_TERM ? nt_i : 0][3]);
    }
    __syncthreads();

    // 4) Read-only L2-hot X mix + warp-shuffle 4-stream reduce -> Y_out + inline 1T MXF4!
    const int st  = lane >> 3;
    const int c2  = lane & 7;
    const int ch0 = c2 * 2;
    const float s2  = (W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f;
    const float2 gm = __ldg(reinterpret_cast<const float2*>(gamma + st * 2048 + i_base + ch0));

    #pragma unroll
    for (int pt = 0; pt < PASSES_8W; ++pt) {
        const int tk = warp + pt * 8;
        if (tk >= T) break;
        const int sc0 = st * 16 + ch0;
        const float lg0 = (sh.sm[0][tk][sc0]     + sh.sm[1][tk][sc0])     * s2;
        const float lg1 = (sh.sm[0][tk][sc0 + 1] + sh.sm[1][tk][sc0 + 1]) * s2;
        const size_t x_off = static_cast<size_t>(tk) * 8192 + static_cast<size_t>(st) * 2048 + i_base + ch0;
        const float2 xf = hc_w5b6_bf162_to_f2(__ldg(reinterpret_cast<const uint32_t*>(X + x_off)));
        const float ir = sh_ir[tk][st];
        float y0 = (xf.x * ir * gm.x) / (1.0f + __expf(-lg0));
        float y1 = (xf.y * ir * gm.y) / (1.0f + __expf(-lg1));
        y0 += __shfl_xor_sync(0xffffffffu, y0, 8);
        y1 += __shfl_xor_sync(0xffffffffu, y1, 8);
        y0 += __shfl_xor_sync(0xffffffffu, y0, 16);
        y1 += __shfl_xor_sync(0xffffffffu, y1, 16);
        if (st == 0) {
            const __nv_bfloat162 y2 = __floats2bfloat162_rn(y0 * 0.25f, y1 * 0.25f);
            if (Y_out != nullptr) *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<size_t>(tk) * 2048 + i_base + ch0) = y2;
            if (Y_mxf4_q4 != nullptr && Y_mxf4_s1 != nullptr) {
                const size_t gid = static_cast<size_t>(tk) * 128 + static_cast<size_t>(blockIdx.x);
                hc_nvfp4_emit_mxf4_g16_masked(y2, c2, gid, 0x000000FFu, true, Y_mxf4_q4, Y_mxf4_s1);
            }
        }
    }
}

// Stage 3B (`256` CTAs x `128T`, !EMIT_MXF4_1T, NO X writeback needed, unioned 15.5 KB SMEM -> 6 CTAs/SM!)
template <int T_MAX, bool TWO_TERM = true>
__global__ __launch_bounds__(128, 6)
void hc_w8a2_s3_up_mix_256cta_preq_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, 8192] BF16 (ALREADY written back by Stage 1!)
    const float*         __restrict__ inv_rms,    // [T, 4]    FP32
    const float*         __restrict__ gamma,      // [8192]    FP32
    const uint32_t*      __restrict__ M_q4_hi,    // [T, 32]   pre-quantized E2M1
    const uint8_t*       __restrict__ M_s1_hi,    // [T, 16]   UE4M3
    const uint32_t*      __restrict__ M_q4_lo,    // [T, 32]   E2M1 (unused if !TWO_TERM)
    const uint8_t*       __restrict__ M_s1_lo,    // [T, 16]   UE4M3 (unused if !TWO_TERM)
    const uint32_t*      __restrict__ W_up_q4,    // [8192, 32] E2M1
    const uint8_t*       __restrict__ W_up_s1,    // [8192, 16] UE4M3
    const float*         __restrict__ W_up_s2,    // [1]        FP32 (nullable -> 1.0f)
    __nv_bfloat16*       __restrict__ Y_out,      // [T, 2048]  BF16
    int T
) {
    static_assert(T_MAX == 16 || T_MAX == 32, "T_MAX must be 16 or 32");
    constexpr int N_TILES  = T_MAX / 8;
    constexpr int M_PASSES = T_MAX / 16; // 1 for T_MAX=16, 2 for T_MAX=32

    const int i_base = static_cast<int>(blockIdx.x) * 8;
    const int tid    = threadIdx.x; // 0..127 (4 warps)
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tl     = lane & 3;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    union ShUnion {
        struct {
            alignas(16) uint32_t w[32][36];
            alignas(16) uint32_t sw[32][4];
            alignas(16) uint32_t m_hi[T_MAX][36];
            alignas(16) uint32_t sm_hi[T_MAX][4];
            alignas(16) uint32_t m_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 36 : 1];
            alignas(16) uint32_t sm_lo[TWO_TERM ? T_MAX : 1][TWO_TERM ? 4 : 1];
        } k;
        alignas(16) float sm[2][T_MAX][36];
    };
    __shared__ alignas(16) ShUnion sh;
    __shared__ float sh_ir[T_MAX][4];

    // 1) Fire 2x upfront streaming `LDG.E.NA.128` for 32 rows of W_up + 1x scale!
    const int w_r0  = tid >> 3; // 0..15 -> stream 0..1
    const int w_r1  = 16 + w_r0; // 16..31 -> stream 2..3
    const int w_c4  = (tid & 7) * 4;
    const int gr0   = (w_r0 >> 3) * 2048 + i_base + (w_r0 & 7);
    const int gr1   = (w_r1 >> 3) * 2048 + i_base + (w_r1 & 7);
    const uint4 w_v0 = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(gr0) * 32 + w_c4), l2_pol);
    const uint4 w_v1 = hc_w5b6_ldg_na_u4(reinterpret_cast<const uint4*>(W_up_q4 + static_cast<size_t>(gr1) * 32 + w_c4), l2_pol);

    const uint32_t* W_s32 = reinterpret_cast<const uint32_t*>(W_up_s1);
    const int sw_r  = tid >> 2; // 0..31
    const int sw_c  = tid & 3;
    const int g_sr  = (sw_r >> 3) * 2048 + i_base + (sw_r & 7);
    const uint32_t sw_val = hc_w5b6_ldg_na_u32(W_s32 + static_cast<size_t>(g_sr) * 4 + sw_c, l2_pol);

    if (tid < T_MAX * 4) {
        const int tk = tid >> 2;
        const int st = tid & 3;
        sh_ir[tk][st] = (tk < T) ? __ldg(inv_rms + static_cast<size_t>(tk) * 4 + st) : 0.0f;
    }

    // 2) Direct L2-hot pre-quantized 2T M_down load (ZERO inline M quant!)
    const int mr  = tid >> 3;      // 0..15
    const int mc4 = (tid & 7) * 4; // 0..28
    #pragma unroll
    for (int mp = 0; mp < M_PASSES; ++mp) {
        const int mt = mp * 16 + mr;
        const bool ok = (mt < T);
        *reinterpret_cast<uint4*>(&sh.k.m_hi[mt][mc4]) = ok
            ? __ldg(reinterpret_cast<const uint4*>(M_q4_hi + static_cast<size_t>(mt) * 32 + mc4))
            : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (TWO_TERM) {
            *reinterpret_cast<uint4*>(&sh.k.m_lo[mt][mc4]) = ok
                ? __ldg(reinterpret_cast<const uint4*>(M_q4_lo + static_cast<size_t>(mt) * 32 + mc4))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const int mst = tid >> 2; // 0..31
    const int msc = tid & 3;
    if (mst < T_MAX) {
        const bool ok = (mst < T);
        const uint32_t* Ms_hi = reinterpret_cast<const uint32_t*>(M_s1_hi);
        sh.k.sm_hi[mst][msc] = ok ? __ldg(Ms_hi + static_cast<size_t>(mst) * 4 + msc) : 0u;
        if constexpr (TWO_TERM) {
            const uint32_t* Ms_lo = reinterpret_cast<const uint32_t*>(M_s1_lo);
            sh.k.sm_lo[mst][msc] = ok ? __ldg(Ms_lo + static_cast<size_t>(mst) * 4 + msc) : 0u;
        }
    }

    *reinterpret_cast<uint4*>(&sh.k.w[w_r0][w_c4]) = w_v0;
    *reinterpret_cast<uint4*>(&sh.k.w[w_r1][w_c4]) = w_v1;
    sh.k.sw[sw_r][sw_c] = sw_val;
    __syncthreads();

    // 3) 4 warps = 2 row-warps (streams 0,1 and streams 2,3) x 2 kh-warps (2 x k64 steps)
    const int row_warp = warp >> 1;
    const int kh_warp  = warp & 1;
    const int r_off    = row_warp * 16;

    float d_hi[N_TILES][4];
    float d_lo[TWO_TERM ? N_TILES : 1][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        d_hi[nt_i][0] = d_hi[nt_i][1] = d_hi[nt_i][2] = d_hi[nt_i][3] = 0.0f;
        if constexpr (TWO_TERM) d_lo[nt_i][0] = d_lo[nt_i][1] = d_lo[nt_i][2] = d_lo[nt_i][3] = 0.0f;
    }

    #pragma unroll
    for (int kh_loc = 0; kh_loc < 2; ++kh_loc) {
        const int kh = kh_warp * 2 + kh_loc;
        const int ko = kh * 8;
        const uint32_t a[4] = {
            sh.k.w[r_off + g][ko + tl],     sh.k.w[r_off + g + 8][ko + tl],
            sh.k.w[r_off + g][ko + 4 + tl], sh.k.w[r_off + g + 8][ko + 4 + tl]
        };
        const uint32_t sa = (tl == 0) ? sh.k.sw[r_off + g][kh]
                                      : ((tl == 1) ? sh.k.sw[r_off + g + 8][kh] : 0u);
        #pragma unroll
        for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
            const int tok = nt_i * 8 + g;
            const uint32_t b_hi[2] = { sh.k.m_hi[tok][ko + tl], sh.k.m_hi[tok][ko + 4 + tl] };
            const uint32_t sb_hi   = (tl == 0) ? sh.k.sm_hi[tok][kh] : 0u;
            hc_nvfp4_mma_m16n8k64(d_hi[nt_i], a, b_hi, sa, sb_hi);
            if constexpr (TWO_TERM) {
                const uint32_t b_lo[2] = { sh.k.m_lo[tok][ko + tl], sh.k.m_lo[tok][ko + 4 + tl] };
                const uint32_t sb_lo   = (tl == 0) ? sh.k.sm_lo[tok][kh] : 0u;
                hc_nvfp4_mma_m16n8k64(d_lo[nt_i], a, b_lo, sa, sb_lo);
            }
        }
    }
    __syncthreads();

    auto comb = [](float h, float l) -> float {
        if constexpr (TWO_TERM) return fmaf(l, 0.0625f, h);
        else return h;
    };

    #pragma unroll
    for (int nt_i = 0; nt_i < N_TILES; ++nt_i) {
        const int tk0 = nt_i * 8 + tl * 2;
        const int tk1 = tk0 + 1;
        sh.sm[kh_warp][tk0][r_off + g]     = comb(d_hi[nt_i][0], d_lo[TWO_TERM ? nt_i : 0][0]);
        sh.sm[kh_warp][tk1][r_off + g]     = comb(d_hi[nt_i][1], d_lo[TWO_TERM ? nt_i : 0][1]);
        sh.sm[kh_warp][tk0][r_off + g + 8] = comb(d_hi[nt_i][2], d_lo[TWO_TERM ? nt_i : 0][2]);
        sh.sm[kh_warp][tk1][r_off + g + 8] = comb(d_hi[nt_i][3], d_lo[TWO_TERM ? nt_i : 0][3]);
    }
    __syncthreads();

    // 4) Coalesced read-only X load + warp-shuffle 4-stream mix -> coalesced Y_out!
    const int c2    = lane & 3;
    const int ch0   = c2 * 2;
    const int st    = (lane >> 2) & 3;
    const int t_sub = lane >> 4;
    const float s2  = (W_up_s2 != nullptr) ? __ldg(W_up_s2) : 1.0f;
    const float2 gm = __ldg(reinterpret_cast<const float2*>(gamma + st * 2048 + i_base + ch0));
    constexpr int EPI_PASSES = T_MAX / 8; // 4 warps * 2 toks/warp = 8 toks/pass!

    #pragma unroll
    for (int ep = 0; ep < EPI_PASSES; ++ep) {
        const int tk = ep * 8 + warp * 2 + t_sub;
        float y0 = 0.0f, y1 = 0.0f;
        if (tk < T) {
            const int sc0 = st * 8 + ch0;
            const float lg0 = (sh.sm[0][tk][sc0]     + sh.sm[1][tk][sc0])     * s2;
            const float lg1 = (sh.sm[0][tk][sc0 + 1] + sh.sm[1][tk][sc0 + 1]) * s2;
            const size_t x_off = static_cast<size_t>(tk) * 8192 + static_cast<size_t>(st) * 2048 + i_base + ch0;
            const float2 xf = hc_w5b6_bf162_to_f2(__ldg(reinterpret_cast<const uint32_t*>(X + x_off)));
            const float ir = sh_ir[tk][st];
            y0 = (xf.x * ir * gm.x) / (1.0f + __expf(-lg0));
            y1 = (xf.y * ir * gm.y) / (1.0f + __expf(-lg1));
        }
        y0 += __shfl_xor_sync(0xffffffffu, y0, 4);
        y1 += __shfl_xor_sync(0xffffffffu, y1, 4);
        y0 += __shfl_xor_sync(0xffffffffu, y0, 8);
        y1 += __shfl_xor_sync(0xffffffffu, y1, 8);
        if (tk < T && st == 0 && Y_out != nullptr) {
            *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<size_t>(tk) * 2048 + i_base + ch0) =
                __floats2bfloat162_rn(y0 * 0.25f, y1 * 0.25f);
        }
    }
}

// ============================================================================
// Wave 5A2 / 5B6 NVFP4 Dynamic HC Workspace & Unified / Split Launchers
// ============================================================================
inline size_t hc_dyn_nvfp4_workspace_bytes(int T, int H, int R, int prefill_t_chunk = 4096) {
    (void)H;
    const size_t small_t_base =
        (8ULL * static_cast<size_t>(R + 4) * 32ULL + static_cast<size_t>((R / 16) + 1) * 8ULL * 32ULL) * sizeof(float)
        + 32ULL * static_cast<size_t>(R) * sizeof(__nv_bfloat16)
        + 32ULL * 4ULL * sizeof(float) + 4096ULL;
    const size_t small_t_w5b6 =
        (32ULL * static_cast<size_t>(R + 4) * 32ULL + static_cast<size_t>((R / 32) + 1) * 32ULL * 32ULL) * sizeof(float)
        + 32ULL * static_cast<size_t>(R) * sizeof(__nv_bfloat16)
        + 32ULL * 4ULL * sizeof(float) + 4096ULL;
    const size_t small_t_bytes = (small_t_w5b6 > small_t_base) ? small_t_w5b6 : small_t_base;
    if (T <= 64) return small_t_bytes;
    const int tc = (T < prefill_t_chunk) ? T : prefill_t_chunk;
    const size_t pref_bytes =
        4ULL * static_cast<size_t>(tc) * R * sizeof(__nv_bfloat16)
        + 4ULL * static_cast<size_t>(tc) * 4ULL * sizeof(float)
        + static_cast<size_t>(tc) * 4ULL * sizeof(float)
        + 2ULL * static_cast<size_t>(tc) * (R >> 3) * sizeof(uint32_t)
        + 2ULL * static_cast<size_t>(tc) * (R >> 4) * sizeof(uint8_t)
        + 4096ULL;
    return (pref_bytes > small_t_bytes) ? pref_bytes : small_t_bytes;
}

template <bool TWO_TERM = true>
inline void launch_hc_dynamic_nvfp4_down_prefill(
    const __nv_bfloat16* X, const float* inv_rms, const float* gamma,
    const uint32_t* W_down_q4, const uint8_t* W_down_s1, const float* W_down_s2,
    __nv_bfloat16* partial_bf16,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    uint32_t* M_q4_lo, uint8_t* M_s1_lo,
    uint32_t* sk_done,
    int T_cur, int H, int R, cudaStream_t stream = nullptr
) {
    (void)R;
    if (T_cur <= 0 || H <= 0) return;
    const int n_t64 = (T_cur + 63) / 64;
    hc_nvfp4_down_prefill_kernel<TWO_TERM><<<dim3(n_t64, 4), 256, 0, stream>>>(
        X, inv_rms, gamma, W_down_q4, W_down_s1, W_down_s2,
        partial_bf16, M_q4_hi, M_s1_hi, M_q4_lo, M_s1_lo, sk_done, T_cur, H);
}

template <bool EMIT_FP16_ROT = false, bool EMIT_MXF4_1T = false, bool TWO_TERM = true>
inline void launch_hc_dynamic_nvfp4_up_mix_prefill(
    const uint32_t* M_q4_hi, const uint8_t* M_s1_hi,
    const uint32_t* M_q4_lo, const uint8_t* M_s1_lo,
    const uint32_t* W_up_q4, const uint8_t* W_up_s1, const float* W_up_s2,
    const __nv_bfloat16* X, const float* inv_rms, const float* gamma,
    __nv_bfloat16* Y_out, __half* Y_rot, uint32_t* Y_mxf4_q4, uint8_t* Y_mxf4_s1,
    int T_cur, int H, int R, cudaStream_t stream = nullptr
) {
    if (T_cur <= 0 || H <= 0 || R <= 0) return;
    const int n_t64 = (T_cur + 63) / 64;
    hc_nvfp4_up_mix_prefill_kernel<EMIT_FP16_ROT, EMIT_MXF4_1T, TWO_TERM><<<dim3(H >> 6, n_t64), 256, 0, stream>>>(
        M_q4_hi, M_s1_hi, M_q4_lo, M_s1_lo, W_up_q4, W_up_s1, W_up_s2,
        X, inv_rms, gamma, Y_out, Y_rot, Y_mxf4_q4, Y_mxf4_s1, T_cur, H, R);
}

template <bool DO_WRITEBACK, bool EMIT_FP16_ROT = false, bool EMIT_MXF4_1T = false, bool TWO_TERM = true>
inline void launch_hc_dynamic_nvfp4_fused_impl(
    __nv_bfloat16*       X,               // [T, 4*H] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* block_out,       // [T, H]   BF16 (nullable if !DO_WRITEBACK)
    const float*         prev_inj,        // [T, 4]   FP32 (nullable if !DO_WRITEBACK)
    const float*         gamma,           // [4*H]    FP32
    const uint32_t*      W_down_q4,       // [R, 4*H/8] E2M1
    const uint8_t*       W_down_s1,       // [R, 4*H/16] UE4M3
    const float*         W_down_s2,       // [1]      FP32 (nullable -> 1.0f)
    const uint32_t*      W_up_q4,         // [4*H, R/8] E2M1
    const uint8_t*       W_up_s1,         // [4*H, R/16] UE4M3
    const float*         W_up_s2,         // [1]      FP32 (nullable -> 1.0f)
    const __nv_bfloat16* W_inj,           // [4, 4*H] BF16 (nullptr for final mixer)
    float*               Inj_out,         // [T, 4]   FP32 (nullptr for final mixer)
    __nv_bfloat16*       Y_out,           // [T, H]   BF16
    __half*              Y_rot,           // [T, H]   FP16 (used if EMIT_FP16_ROT)
    uint32_t*            Y_mxf4_q4,       // [T, H/8] E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             Y_mxf4_s1,       // [T, H/16] UE4M3 (used if EMIT_MXF4_1T)
    void*                workspace_buf,   // scratch memory (see hc_dyn_nvfp4_workspace_bytes)
    uint32_t*            sk_done_buf,     // zero-init self-resetting turnstile counters
    int T, int H, int R,
    cudaStream_t stream,
    int prefill_t_chunk,
    float eps,
    bool use_w5b6,
    bool canonical = false,
    const __nv_bfloat16* lora_block_out = nullptr,
    int lora_draft_start = 0,
    const HcDeferredMoeWb* deferred_moe_wb = nullptr
) {
    if (T <= 0 || H <= 0 || R <= 0) return;
    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);
    auto align256_ptr = [](uintptr_t p) -> uintptr_t { return (p + 255ULL) & ~255ULL; };

    // Regime 0: Canonical 0-ULP Prefix-Invariant Mode -> exact T=1 FP32-activation kernels per token
    //           (ZERO impact on FAST mode where canonical==false!)
    if (canonical && T > 1) {
        for (int t = 0; t < T; ++t) {
            launch_hc_dynamic_nvfp4_fused_impl<DO_WRITEBACK, EMIT_FP16_ROT, EMIT_MXF4_1T, TWO_TERM>(
                X + static_cast<size_t>(t) * (4 * H),
                block_out ? (block_out + static_cast<size_t>(t) * H) : nullptr,
                prev_inj  ? (prev_inj  + static_cast<size_t>(t) * 4) : nullptr,
                gamma, W_down_q4, W_down_s1, W_down_s2, W_up_q4, W_up_s1, W_up_s2, W_inj,
                Inj_out   ? (Inj_out   + static_cast<size_t>(t) * 4) : nullptr,
                Y_out     ? (Y_out     + static_cast<size_t>(t) * H) : nullptr,
                Y_rot     ? (Y_rot     + static_cast<size_t>(t) * H) : nullptr,
                Y_mxf4_q4 ? (Y_mxf4_q4 + static_cast<size_t>(t) * (H >> 3)) : nullptr,
                Y_mxf4_s1 ? (Y_mxf4_s1 + static_cast<size_t>(t) * (H >> 4)) : nullptr,
                workspace_buf, sk_done_buf, 1, H, R, stream, prefill_t_chunk, eps, use_w5b6, false);
        }
        return;
    }

    // Regime 3: T == 1 Single-Token Decode (2 launches, 0 X_norm!)
    if (T == 1) {
        uintptr_t cur = align256_ptr(reinterpret_cast<uintptr_t>(workspace_buf));
        __nv_bfloat16* m_down = reinterpret_cast<__nv_bfloat16*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(R) * sizeof(__nv_bfloat16));
        float* inv_rms_buf = reinterpret_cast<float*>(cur);

        if (use_w5b6 && H == 2048 && R == 256) {
            if (has_inj) {
                hc_w5b6_t1_rms_down_inj_kernel<DO_WRITEBACK, true><<<132, 256, 0, stream>>>(
                    X, block_out, prev_inj, gamma, W_down_q4, W_down_s1, W_down_s2,
                    W_inj, m_down, Inj_out, inv_rms_buf, eps);
            } else {
                hc_w5b6_t1_rms_down_inj_kernel<DO_WRITEBACK, false><<<128, 256, 0, stream>>>(
                    X, block_out, prev_inj, gamma, W_down_q4, W_down_s1, W_down_s2,
                    nullptr, m_down, nullptr, inv_rms_buf, eps);
            }
            if constexpr (EMIT_FP16_ROT) {
                hc_nvfp4_t1_up_mix_wb_h64_kernel<DO_WRITEBACK, true, EMIT_MXF4_1T><<<H >> 6, 512, 0, stream>>>(
                    X, block_out, prev_inj, inv_rms_buf, gamma, m_down, W_up_q4, W_up_s1, W_up_s2,
                    Y_out, Y_rot, Y_mxf4_q4, Y_mxf4_s1, H, R);
            } else if constexpr (EMIT_MXF4_1T) {
                hc_w5b6_t1_up_mix_wb_128cta_mxf4_kernel<DO_WRITEBACK><<<128, 128, 0, stream>>>(
                    X, block_out, prev_inj, inv_rms_buf, gamma, m_down, W_up_q4, W_up_s1, W_up_s2,
                    Y_out, Y_mxf4_q4, Y_mxf4_s1);
            } else {
                hc_w5b6_t1_up_mix_wb_256cta_kernel<DO_WRITEBACK><<<256, 128, 0, stream>>>(
                    X, block_out, prev_inj, inv_rms_buf, gamma, m_down, W_up_q4, W_up_s1, W_up_s2,
                    Y_out);
            }
            return;
        }

        const int n_down = has_inj ? (R + 4) : R;
        if (has_inj) {
            hc_nvfp4_t1_rms_down_inj_kernel<DO_WRITEBACK, true><<<n_down, 256, 0, stream>>>(
                X, block_out, prev_inj, gamma, W_down_q4, W_down_s1, W_down_s2,
                W_inj, m_down, Inj_out, inv_rms_buf, H, R, eps);
        } else {
            hc_nvfp4_t1_rms_down_inj_kernel<DO_WRITEBACK, false><<<n_down, 256, 0, stream>>>(
                X, block_out, prev_inj, gamma, W_down_q4, W_down_s1, W_down_s2,
                nullptr, m_down, nullptr, inv_rms_buf, H, R, eps);
        }
        if constexpr (EMIT_FP16_ROT) {
            hc_nvfp4_t1_up_mix_wb_h64_kernel<DO_WRITEBACK, true, EMIT_MXF4_1T><<<H >> 6, 512, 0, stream>>>(
                X, block_out, prev_inj, inv_rms_buf, gamma, m_down, W_up_q4, W_up_s1, W_up_s2,
                Y_out, Y_rot, Y_mxf4_q4, Y_mxf4_s1, H, R);
        } else {
            hc_nvfp4_t1_up_mix_wb_128cta_kernel<DO_WRITEBACK, EMIT_MXF4_1T><<<H >> 4, 256, 0, stream>>>(
                X, block_out, prev_inj, inv_rms_buf, gamma, m_down, W_up_q4, W_up_s1, W_up_s2,
                Y_out, Y_mxf4_q4, Y_mxf4_s1, H, R);
        }
        return;
    }

    // Regime 2: Small-T Batched Decode (2 <= T <= 64, chunked at <= 32)
    if (T <= 64) {
        auto run_small_chunk = [&](int off, int cnt) {
            const int t_max = (cnt <= 8) ? 8 : ((cnt <= 16) ? 16 : 32);

            __nv_bfloat16*       Xc  = X + static_cast<size_t>(off) * (4 * H);
            const __nv_bfloat16* bc  = block_out ? (block_out + static_cast<size_t>(off) * H) : nullptr;
            const float*         pic = prev_inj  ? (prev_inj  + static_cast<size_t>(off) * 4) : nullptr;
            float*               ioc = Inj_out   ? (Inj_out   + static_cast<size_t>(off) * 4) : nullptr;
            __nv_bfloat16*       Yc  = Y_out     ? (Y_out     + static_cast<size_t>(off) * H) : nullptr;
            __half*              Yrc = Y_rot     ? (Y_rot     + static_cast<size_t>(off) * H) : nullptr;
            uint32_t*            Yq4 = Y_mxf4_q4 ? (Y_mxf4_q4 + static_cast<size_t>(off) * (H >> 3)) : nullptr;
            uint8_t*             Ys1 = Y_mxf4_s1 ? (Y_mxf4_s1 + static_cast<size_t>(off) * (H >> 4)) : nullptr;

            if (use_w5b6 && H == 2048 && R == 256) {
                // Wave 8A2 + Wave 10C: 3-Stage Pre-Quantized `T=16..32` NVFP4-HC 2T Overhaul (0 B spills!)
                //   + optional fused MoE+Shared WB directly inside Stage 1 (`deferred_moe_wb`)!
                if constexpr (!EMIT_FP16_ROT) {
                    const int w8a2_min_t = optc_use_w10c_hc_moe_fuse() ? 16 : 28;
                    if (optc_use_w8a2_hc() && cnt >= w8a2_min_t) {
                        const int tm_w8 = (cnt <= 16) ? 16 : 32;
                        uintptr_t cur = align256_ptr(reinterpret_cast<uintptr_t>(workspace_buf));
                        uint32_t* x_q4_hi = reinterpret_cast<uint32_t*>(cur);
                        cur = align256_ptr(cur + static_cast<size_t>(tm_w8) * 1024ULL * sizeof(uint32_t));
                        uint8_t* x_s1_hi = reinterpret_cast<uint8_t*>(cur);
                        cur = align256_ptr(cur + static_cast<size_t>(tm_w8) * 512ULL * sizeof(uint8_t));
                        uint32_t* x_q4_lo = reinterpret_cast<uint32_t*>(cur);
                        cur = align256_ptr(cur + (TWO_TERM ? static_cast<size_t>(tm_w8) * 1024ULL * sizeof(uint32_t) : 256ULL));
                        uint8_t* x_s1_lo = reinterpret_cast<uint8_t*>(cur);
                        cur = align256_ptr(cur + (TWO_TERM ? static_cast<size_t>(tm_w8) * 512ULL * sizeof(uint8_t) : 256ULL));
                        float* partial_down = reinterpret_cast<float*>(cur);
                        cur = align256_ptr(cur + 16ULL * 8ULL * static_cast<size_t>(tm_w8) * 16ULL * sizeof(float));
                        float* partial_inj = reinterpret_cast<float*>(cur);
                        cur = align256_ptr(cur + static_cast<size_t>(tm_w8) * 16ULL * sizeof(float));
                        float* inv_rms_buf = reinterpret_cast<float*>(cur);
                        cur = align256_ptr(cur + static_cast<size_t>(tm_w8) * 4ULL * sizeof(float));
                        uint32_t* m_q4_hi = reinterpret_cast<uint32_t*>(cur);
                        cur = align256_ptr(cur + static_cast<size_t>(tm_w8) * 32ULL * sizeof(uint32_t));
                        uint8_t* m_s1_hi = reinterpret_cast<uint8_t*>(cur);
                        cur = align256_ptr(cur + static_cast<size_t>(tm_w8) * 16ULL * sizeof(uint8_t));
                        uint32_t* m_q4_lo = reinterpret_cast<uint32_t*>(cur);
                        cur = align256_ptr(cur + (TWO_TERM ? static_cast<size_t>(tm_w8) * 32ULL * sizeof(uint32_t) : 256ULL));
                        uint8_t* m_s1_lo = reinterpret_cast<uint8_t*>(cur);

                        const bool do_moe_wb = (!DO_WRITEBACK) && (deferred_moe_wb != nullptr) && deferred_moe_wb->active();
                        const float*         mw_y   = do_moe_wb ? (deferred_moe_wb->moe_y_f32  + static_cast<size_t>(off) * 2048) : nullptr;
                        const __nv_bfloat16* mw_sh  = do_moe_wb ? (deferred_moe_wb->shared_out + static_cast<size_t>(off) * 2048) : nullptr;
                        const __nv_bfloat16* mw_x   = do_moe_wb ? (deferred_moe_wb->mlp_x_in   + static_cast<size_t>(off) * 2048) : nullptr;
                        const __nv_bfloat16* mw_wg  = do_moe_wb ? deferred_moe_wb->w_sh_gate : nullptr;
                        const float*         mw_inj = do_moe_wb ? (deferred_moe_wb->prev_inj   + static_cast<size_t>(off) * 4)    : nullptr;

                        auto launch_w8a2_trio = [&]<int TM>() {
                            const int rel_draft_start = lora_draft_start - off;
                            if (has_inj) {
                                if (do_moe_wb) {
                                    hc_w8a2_s1_moe_wb_rms_inj_quant_kernel<true, TWO_TERM><<<dim3(cnt, 4), 256, 0, stream>>>(
                                        Xc, mw_y, mw_sh, mw_x, mw_wg, mw_inj, gamma, W_inj,
                                        x_q4_hi, x_s1_hi, x_q4_lo, x_s1_lo, inv_rms_buf, partial_inj, cnt, eps);
                                } else {
                                    hc_w8a2_s1_wb_rms_inj_quant_kernel<DO_WRITEBACK, true, TWO_TERM><<<dim3(cnt, 4), 256, 0, stream>>>(
                                        Xc, bc, pic, gamma, W_inj,
                                        x_q4_hi, x_s1_hi, x_q4_lo, x_s1_lo, inv_rms_buf, partial_inj, cnt, eps,
                                        lora_block_out, rel_draft_start);
                                }
                                hc_w8a2_s2_down_preq_kernel<true, TM, TWO_TERM><<<dim3(16, 8), 128, 0, stream>>>(
                                    x_q4_hi, x_s1_hi, x_q4_lo, x_s1_lo,
                                    W_down_q4, W_down_s1, W_down_s2, partial_inj, partial_down,
                                    m_q4_hi, m_s1_hi, m_q4_lo, m_s1_lo, ioc, sk_done_buf, cnt);
                            } else {
                                if (do_moe_wb) {
                                    hc_w8a2_s1_moe_wb_rms_inj_quant_kernel<false, TWO_TERM><<<dim3(cnt, 4), 256, 0, stream>>>(
                                        Xc, mw_y, mw_sh, mw_x, mw_wg, mw_inj, gamma, nullptr,
                                        x_q4_hi, x_s1_hi, x_q4_lo, x_s1_lo, inv_rms_buf, nullptr, cnt, eps);
                                } else {
                                    hc_w8a2_s1_wb_rms_inj_quant_kernel<DO_WRITEBACK, false, TWO_TERM><<<dim3(cnt, 4), 256, 0, stream>>>(
                                        Xc, bc, pic, gamma, nullptr,
                                        x_q4_hi, x_s1_hi, x_q4_lo, x_s1_lo, inv_rms_buf, nullptr, cnt, eps,
                                        lora_block_out, rel_draft_start);
                                }
                                hc_w8a2_s2_down_preq_kernel<false, TM, TWO_TERM><<<dim3(16, 8), 128, 0, stream>>>(
                                    x_q4_hi, x_s1_hi, x_q4_lo, x_s1_lo,
                                    W_down_q4, W_down_s1, W_down_s2, nullptr, partial_down,
                                    m_q4_hi, m_s1_hi, m_q4_lo, m_s1_lo, nullptr, sk_done_buf, cnt);
                            }
                            if constexpr (EMIT_MXF4_1T) {
                                hc_w8a2_s3_up_mix_128cta_mxf4_preq_kernel<TM, TWO_TERM><<<128, 256, 0, stream>>>(
                                    Xc, inv_rms_buf, gamma,
                                    m_q4_hi, m_s1_hi, m_q4_lo, m_s1_lo,
                                    W_up_q4, W_up_s1, W_up_s2, Yc, Yq4, Ys1, cnt);
                            } else {
                                hc_w8a2_s3_up_mix_256cta_preq_kernel<TM, TWO_TERM><<<256, 128, 0, stream>>>(
                                    Xc, inv_rms_buf, gamma,
                                    m_q4_hi, m_s1_hi, m_q4_lo, m_s1_lo,
                                    W_up_q4, W_up_s1, W_up_s2, Yc, cnt);
                            }
                        };

                        if (cnt <= 16) launch_w8a2_trio.template operator()<16>();
                        else           launch_w8a2_trio.template operator()<32>();
                        return;
                    }
                }

                uintptr_t cur = align256_ptr(reinterpret_cast<uintptr_t>(workspace_buf));
                float* partial_down = reinterpret_cast<float*>(cur);
                cur = align256_ptr(cur + 32ULL * 256ULL * static_cast<size_t>(t_max) * sizeof(float));
                float* partial_inj = reinterpret_cast<float*>(cur);
                cur = align256_ptr(cur + 32ULL * 4ULL * static_cast<size_t>(t_max) * sizeof(float));
                float* ss_part = reinterpret_cast<float*>(cur);
                cur = align256_ptr(cur + 9ULL * 32ULL * static_cast<size_t>(t_max) * sizeof(float));
                __nv_bfloat16* m_down = reinterpret_cast<__nv_bfloat16*>(cur);
                cur = align256_ptr(cur + static_cast<size_t>(t_max) * 256ULL * sizeof(__nv_bfloat16));
                float* inv_rms_buf = reinterpret_cast<float*>(cur);

                auto launch_w5b6_pair = [&]<int TM>() {
                    if (has_inj) {
                        hc_w5b6_small_t_rms_down_inj_kernel<DO_WRITEBACK, true, TM, TWO_TERM><<<dim3(9, 32), 256, 0, stream>>>(
                            Xc, bc, pic, gamma, W_down_q4, W_down_s1, W_down_s2, W_inj,
                            partial_down, partial_inj, ss_part, m_down, ioc, inv_rms_buf, sk_done_buf, cnt, eps);
                    } else {
                        hc_w5b6_small_t_rms_down_inj_kernel<DO_WRITEBACK, false, TM, TWO_TERM><<<dim3(8, 32), 256, 0, stream>>>(
                            Xc, bc, pic, gamma, W_down_q4, W_down_s1, W_down_s2, nullptr,
                            partial_down, nullptr, ss_part, m_down, nullptr, inv_rms_buf, sk_done_buf, cnt, eps);
                    }
                    if constexpr (EMIT_FP16_ROT) {
                        hc_nvfp4_small_t_up_mix_wb_h64_kernel<DO_WRITEBACK, true, EMIT_MXF4_1T, TM, TWO_TERM><<<H >> 6, 512, 0, stream>>>(
                            Xc, bc, pic, inv_rms_buf, gamma, m_down, W_up_q4, W_up_s1, W_up_s2,
                            Yc, Yrc, Yq4, Ys1, H, R, cnt);
                    } else if constexpr (EMIT_MXF4_1T) {
                        hc_w5b6_small_t_up_mix_wb_128cta_mxf4_kernel<DO_WRITEBACK, TM, TWO_TERM><<<128, 256, 0, stream>>>(
                            Xc, bc, pic, inv_rms_buf, gamma, m_down, W_up_q4, W_up_s1, W_up_s2,
                            Yc, Yq4, Ys1, cnt);
                    } else {
                        hc_w5b6_small_t_up_mix_wb_256cta_kernel<DO_WRITEBACK, TM, TWO_TERM><<<256, 256, 0, stream>>>(
                            Xc, bc, pic, inv_rms_buf, gamma, m_down, W_up_q4, W_up_s1, W_up_s2,
                            Yc, cnt);
                    }
                };

                if (cnt <= 8)       launch_w5b6_pair.template operator()<8>();
                else if (cnt <= 16) launch_w5b6_pair.template operator()<16>();
                else                launch_w5b6_pair.template operator()<32>();
                return;
            }

            const int r_tot = has_inj ? (R + 4) : R;
            const int n_bx  = (R >> 4) + (has_inj ? 1 : 0);

            uintptr_t cur = align256_ptr(reinterpret_cast<uintptr_t>(workspace_buf));
            float* partial = reinterpret_cast<float*>(cur);
            cur = align256_ptr(cur + 8ULL * r_tot * t_max * sizeof(float));
            float* ss_part = reinterpret_cast<float*>(cur);
            cur = align256_ptr(cur + static_cast<size_t>(n_bx) * 8ULL * t_max * sizeof(float));
            __nv_bfloat16* m_down = reinterpret_cast<__nv_bfloat16*>(cur);
            cur = align256_ptr(cur + static_cast<size_t>(t_max) * R * sizeof(__nv_bfloat16));
            float* inv_rms_buf = reinterpret_cast<float*>(cur);

            auto launch_pair = [&]<int TM>() {
                if (has_inj) {
                    hc_nvfp4_small_t_rms_down_inj_kernel<DO_WRITEBACK, true, TM, TWO_TERM><<<dim3(n_bx, 8), 128, 0, stream>>>(
                        Xc, bc, pic, gamma, W_down_q4, W_down_s1, W_down_s2, W_inj,
                        partial, ss_part, m_down, ioc, inv_rms_buf, sk_done_buf, H, R, r_tot, cnt, eps);
                } else {
                    hc_nvfp4_small_t_rms_down_inj_kernel<DO_WRITEBACK, false, TM, TWO_TERM><<<dim3(n_bx, 8), 128, 0, stream>>>(
                        Xc, bc, pic, gamma, W_down_q4, W_down_s1, W_down_s2, nullptr,
                        partial, ss_part, m_down, nullptr, inv_rms_buf, sk_done_buf, H, R, r_tot, cnt, eps);
                }
                if constexpr (EMIT_FP16_ROT) {
                    hc_nvfp4_small_t_up_mix_wb_h64_kernel<DO_WRITEBACK, true, EMIT_MXF4_1T, TM, TWO_TERM><<<H >> 6, 512, 0, stream>>>(
                        Xc, bc, pic, inv_rms_buf, gamma, m_down, W_up_q4, W_up_s1, W_up_s2,
                        Yc, Yrc, Yq4, Ys1, H, R, cnt);
                } else {
                    hc_nvfp4_small_t_up_mix_wb_128cta_kernel<DO_WRITEBACK, EMIT_MXF4_1T, TM, TWO_TERM><<<H >> 4, 128, 0, stream>>>(
                        Xc, bc, pic, inv_rms_buf, gamma, m_down, W_up_q4, W_up_s1, W_up_s2,
                        Yc, Yq4, Ys1, H, R, cnt);
                }
            };

            if (cnt <= 8)       launch_pair.template operator()<8>();
            else if (cnt <= 16) launch_pair.template operator()<16>();
            else                launch_pair.template operator()<32>();
        };

        for (int off = 0; off < T; off += 32) {
            const int cnt = ((T - off) > 32) ? 32 : (T - off);
            run_small_chunk(off, cnt);
        }
        return;
    }

    // Regime 1: Prefill / Large-T (`T > 64`, 2-CTA/SM 256T `mxf4nvf4.m16n8k64`, R == 256)
    const int chunk_sz = (prefill_t_chunk >= 64) ? ((prefill_t_chunk + 63) & ~63) : 4096;
    for (int off = 0; off < T; off += chunk_sz) {
        const int T_cur = ((T - off) > chunk_sz) ? chunk_sz : (T - off);
        const int n_t64 = (T_cur + 63) / 64;

        uintptr_t cur = align256_ptr(reinterpret_cast<uintptr_t>(workspace_buf));
        __nv_bfloat16* part_bf16 = reinterpret_cast<__nv_bfloat16*>(cur);
        cur = align256_ptr(cur + 4ULL * static_cast<size_t>(T_cur) * R * sizeof(__nv_bfloat16));
        float* inj_part = reinterpret_cast<float*>(cur);
        cur = align256_ptr(cur + 4ULL * static_cast<size_t>(T_cur) * 4ULL * sizeof(float));
        float* inv_rms_buf = reinterpret_cast<float*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(T_cur) * 4ULL * sizeof(float));
        uint32_t* m_q4_hi = reinterpret_cast<uint32_t*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(T_cur) * (R >> 3) * sizeof(uint32_t));
        uint8_t* m_s1_hi = reinterpret_cast<uint8_t*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(T_cur) * (R >> 4) * sizeof(uint8_t));
        uint32_t* m_q4_lo = reinterpret_cast<uint32_t*>(cur);
        cur = align256_ptr(cur + static_cast<size_t>(T_cur) * (R >> 3) * sizeof(uint32_t));
        uint8_t* m_s1_lo = reinterpret_cast<uint8_t*>(cur);

        __nv_bfloat16*       Xc  = X + static_cast<size_t>(off) * (4 * H);
        const __nv_bfloat16* bc  = block_out ? (block_out + static_cast<size_t>(off) * H) : nullptr;
        const float*         pic = prev_inj  ? (prev_inj  + static_cast<size_t>(off) * 4) : nullptr;
        float*               ioc = Inj_out   ? (Inj_out   + static_cast<size_t>(off) * 4) : nullptr;
        __nv_bfloat16*       Yc  = Y_out     ? (Y_out     + static_cast<size_t>(off) * H) : nullptr;
        __half*              Yrc = Y_rot     ? (Y_rot     + static_cast<size_t>(off) * H) : nullptr;
        uint32_t*            Yq4 = Y_mxf4_q4 ? (Y_mxf4_q4 + static_cast<size_t>(off) * (H >> 3)) : nullptr;
        uint8_t*             Ys1 = Y_mxf4_s1 ? (Y_mxf4_s1 + static_cast<size_t>(off) * (H >> 4)) : nullptr;

        if (has_inj) {
            hc_nvfp4_wb_rms_down_inj_prefill_kernel<DO_WRITEBACK, true, TWO_TERM><<<dim3(n_t64, 4), 256, 0, stream>>>(
                Xc, bc, pic, gamma, W_down_q4, W_down_s1, W_down_s2, W_inj,
                part_bf16, inj_part, inv_rms_buf, m_q4_hi, m_s1_hi, m_q4_lo, m_s1_lo, ioc, sk_done_buf, T_cur, H, eps);
        } else {
            hc_nvfp4_wb_rms_down_inj_prefill_kernel<DO_WRITEBACK, false, TWO_TERM><<<dim3(n_t64, 4), 256, 0, stream>>>(
                Xc, bc, pic, gamma, W_down_q4, W_down_s1, W_down_s2, nullptr,
                part_bf16, nullptr, inv_rms_buf, m_q4_hi, m_s1_hi, m_q4_lo, m_s1_lo, nullptr, sk_done_buf, T_cur, H, eps);
        }
        hc_nvfp4_up_mix_prefill_kernel<EMIT_FP16_ROT, EMIT_MXF4_1T, TWO_TERM><<<dim3(H >> 6, n_t64), 256, 0, stream>>>(
            m_q4_hi, m_s1_hi, m_q4_lo, m_s1_lo, W_up_q4, W_up_s1, W_up_s2,
            Xc, inv_rms_buf, gamma, Yc, Yrc, Yq4, Ys1, T_cur, H, R);
    }
}

template <bool DO_WRITEBACK, bool EMIT_FP16_ROT = false, bool EMIT_MXF4_1T = false, bool TWO_TERM = true>
inline void launch_hc_dynamic_nvfp4_fused(
    __nv_bfloat16*       X,               // [T, 4*H] BF16 (updated in-place if DO_WRITEBACK)
    const __nv_bfloat16* block_out,       // [T, H]   BF16 (nullable if !DO_WRITEBACK)
    const float*         prev_inj,        // [T, 4]   FP32 (nullable if !DO_WRITEBACK)
    const float*         gamma,           // [4*H]    FP32
    const uint32_t*      W_down_q4,       // [R, 4*H/8] E2M1
    const uint8_t*       W_down_s1,       // [R, 4*H/16] UE4M3
    const float*         W_down_s2,       // [1]      FP32 (nullable -> 1.0f)
    const uint32_t*      W_up_q4,         // [4*H, R/8] E2M1
    const uint8_t*       W_up_s1,         // [4*H, R/16] UE4M3
    const float*         W_up_s2,         // [1]      FP32 (nullable -> 1.0f)
    const __nv_bfloat16* W_inj,           // [4, 4*H] BF16 (nullptr for final mixer)
    float*               Inj_out,         // [T, 4]   FP32 (nullptr for final mixer)
    __nv_bfloat16*       Y_out,           // [T, H]   BF16
    __half*              Y_rot,           // [T, H]   FP16 (used if EMIT_FP16_ROT)
    uint32_t*            Y_mxf4_q4,       // [T, H/8] E2M1 (used if EMIT_MXF4_1T)
    uint8_t*             Y_mxf4_s1,       // [T, H/16] UE4M3 (used if EMIT_MXF4_1T)
    void*                workspace_buf,   // scratch memory (see hc_dyn_nvfp4_workspace_bytes)
    uint32_t*            sk_done_buf,     // zero-init self-resetting turnstile counters
    int T, int H, int R,
    cudaStream_t stream = nullptr,
    int prefill_t_chunk = 4096,
    float eps = 1e-6f,
    bool canonical = false,
    const __nv_bfloat16* lora_block_out = nullptr,
    int lora_draft_start = 0,
    const HcDeferredMoeWb* deferred_moe_wb = nullptr
) {
    launch_hc_dynamic_nvfp4_fused_impl<DO_WRITEBACK, EMIT_FP16_ROT, EMIT_MXF4_1T, TWO_TERM>(
        X, block_out, prev_inj, gamma, W_down_q4, W_down_s1, W_down_s2,
        W_up_q4, W_up_s1, W_up_s2, W_inj, Inj_out, Y_out, Y_rot, Y_mxf4_q4, Y_mxf4_s1,
        workspace_buf, sk_done_buf, T, H, R, stream, prefill_t_chunk, eps, optc_use_w5b6_hc_decode(), canonical,
        lora_block_out, lora_draft_start, deferred_moe_wb);
}

} // namespace optc::kernels
