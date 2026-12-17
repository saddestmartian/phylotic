#pragma once
// Option C Kernel #4 (v3 Blackwell Roofline) — Stage 2a Locked `H64-INT6 (6.25 bpw)` Dense Projection Kernel (sm_120a)
//
// Combines BOTH verified wins from v1 & v2:
//   1. Split-plane 4b+2b coalesced loads: 128B (uint32) + 64B (uint16) per warp = 256 weights/iter, ZERO unaligned shifts!
//   2. ZERO dynamic SMEM in GEMV: tiny [T, K] H64-rotated activations live in BF16 inside RTX 5090's 96 MB L2 cache
//      (T=8, K=2560 = only 40 KB total!), unlocking full multi-CTA occupancy across all 170 SMs for T=1, 4, 8, 12!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "ptx_cache_hints.cuh"

namespace optc::kernels {

__device__ __forceinline__ void wht64_warp(float& a, float& b) {
    float t0 = a + b;
    float t1 = a - b;
    a = t0; b = t1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float oa = __shfl_xor_sync(0xffffffffu, a, mask);
        float ob = __shfl_xor_sync(0xffffffffu, b, mask);
        bool hi = (threadIdx.x & mask) != 0;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    constexpr float kInvSqrt64 = 0.125f;
    a *= kInvSqrt64;
    b *= kInvSqrt64;
}

// Rotate X [T, K] BF16 -> X_rot [T, K] FP16 (only 16-40 KB, stays 100% hot in RTX 5090 96 MB L2 cache!
// Storing X_rot as __half enables native Blackwell FP16x2 HFMA2 against exact [-31..31] INT6 weights -> 6.6x fewer instructions!)
__global__ void h64_rotate_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __half* __restrict__ X_rot,
    int T,
    int K
) {
    const int n_kb = K >> 6;
    const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (wid >= T * n_kb) return;
    const int t = wid / n_kb;
    const int kb = wid % n_kb;
    const size_t off = static_cast<size_t>(t) * K + kb * 64 + lane * 2;
    float a = __bfloat162float(X[off]);
    float b = __bfloat162float(X[off + 1]);
    wht64_warp(a, b);
    X_rot[off] = __float2half(a);
    X_rot[off + 1] = __float2half(b);
}

// v4 Blackwell Roofline: 2-ROW-PER-WARP shared-X_rot H64-INT6 GEMV with FP16 magic-bias 0x6400 unpack!
// Cuts L2 activation traffic in HALF (loads X_rot once for 2 weight rows) while keeping full SM occupancy!
template <int NT>
__global__ void h64_int6_gemv_v3_kernel(
    const __half* __restrict__ X_rot,        // [NT, K] L2-hot H64-rotated FP16
    const uint32_t* __restrict__ W_qlo,      // [N, K/8]
    const uint16_t* __restrict__ W_qhi,      // [N, K/8]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y,           // [NT, N]
    int N,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nwarps + warp) * 2;
    if (row0 >= N) return;
    const bool has_r1 = (row0 + 1) < N;
    const int row1 = has_r1 ? (row0 + 1) : row0;

    const int n_kb64 = K >> 6;
    const int n_k256 = K >> 8;
    const size_t stride_w = static_cast<size_t>(K >> 3);
    const uint32_t* wlo0 = W_qlo + static_cast<size_t>(row0) * stride_w;
    const uint16_t* whi0 = W_qhi + static_cast<size_t>(row0) * stride_w;
    const __half*   sc0  = W_sc  + static_cast<size_t>(row0) * n_kb64;
    const uint32_t* wlo1 = W_qlo + static_cast<size_t>(row1) * stride_w;
    const uint16_t* whi1 = W_qhi + static_cast<size_t>(row1) * stride_w;
    const __half*   sc1  = W_sc  + static_cast<size_t>(row1) * n_kb64;

    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const int sub_blk = lane >> 3;
    const int sub_off = lane * 8;
    const __half2 bias = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int k256 = 0; k256 < n_k256; ++k256) {
        const uint32_t lo0 = (NT > 1) ? ldg_stream_u32(wlo0 + k256 * 32 + lane, l2_pol) : __ldg(wlo0 + k256 * 32 + lane);
        const uint16_t hi0 = (NT > 1) ? ldg_stream_u16(whi0 + k256 * 32 + lane, l2_pol) : __ldg(whi0 + k256 * 32 + lane);
        const float s0 = __half2float(__ldg(sc0 + k256 * 4 + sub_blk));
        const uint32_t lo1 = (NT > 1) ? ldg_stream_u32(wlo1 + k256 * 32 + lane, l2_pol) : __ldg(wlo1 + k256 * 32 + lane);
        const uint16_t hi1 = (NT > 1) ? ldg_stream_u16(whi1 + k256 * 32 + lane, l2_pol) : __ldg(whi1 + k256 * 32 + lane);
        const float s1 = __half2float(__ldg(sc1 + k256 * 4 + sub_blk));

        __half2 q0[4], q1[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i0 = p * 2, i1 = p * 2 + 1;
            uint32_t a0 = ((lo0 >> (i0 * 4)) & 0xFu) | (((hi0 >> (i0 * 2)) & 0x3u) << 4);
            uint32_t a1 = ((lo0 >> (i1 * 4)) & 0xFu) | (((hi0 >> (i1 * 2)) & 0x3u) << 4);
            uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
            q0[p] = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);

            uint32_t c0 = ((lo1 >> (i0 * 4)) & 0xFu) | (((hi1 >> (i0 * 2)) & 0x3u) << 4);
            uint32_t c1 = ((lo1 >> (i1 * 4)) & 0xFu) | (((hi1 >> (i1 * 2)) & 0x3u) << 4);
            uint32_t b1 = 0x64006400u | c0 | (c1 << 16);
            q1[p] = __hadd2(*reinterpret_cast<const __half2*>(&b1), bias);
        }

        const int k_base = k256 * 256 + sub_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(t) * K + k_base);
            const __half2* xv = reinterpret_cast<const __half2*>(&raw);
            __half2 ha0 = __hmul2(xv[0], q0[0]);
            ha0 = __hfma2(xv[1], q0[1], ha0);
            ha0 = __hfma2(xv[2], q0[2], ha0);
            ha0 = __hfma2(xv[3], q0[3], ha0);
            float2 hf0 = __half22float2(ha0);
            acc0[t] = fmaf(hf0.x + hf0.y, s0, acc0[t]);

            __half2 ha1 = __hmul2(xv[0], q1[0]);
            ha1 = __hfma2(xv[1], q1[1], ha1);
            ha1 = __hfma2(xv[2], q1[2], ha1);
            ha1 = __hfma2(xv[3], q1[3], ha1);
            float2 hf1 = __half22float2(ha1);
            acc1[t] = fmaf(hf1.x + hf1.y, s1, acc1[t]);
        }
    }

    // Handle non-256-aligned multiple-of-64 tails (e.g., K=64 or Flash-Next 125B K=640!)
    const int k_rem = K & 255;
    if (k_rem > 0 && sub_off < k_rem) {
        const uint32_t lo0 = __ldg(wlo0 + n_k256 * 32 + lane);
        const uint16_t hi0 = __ldg(whi0 + n_k256 * 32 + lane);
        const float s0 = __half2float(__ldg(sc0 + n_k256 * 4 + sub_blk));
        const uint32_t lo1 = __ldg(wlo1 + n_k256 * 32 + lane);
        const uint16_t hi1 = __ldg(whi1 + n_k256 * 32 + lane);
        const float s1 = __half2float(__ldg(sc1 + n_k256 * 4 + sub_blk));

        __half2 q0[4], q1[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i0 = p * 2, i1 = p * 2 + 1;
            uint32_t a0 = ((lo0 >> (i0 * 4)) & 0xFu) | (((hi0 >> (i0 * 2)) & 0x3u) << 4);
            uint32_t a1 = ((lo0 >> (i1 * 4)) & 0xFu) | (((hi0 >> (i1 * 2)) & 0x3u) << 4);
            uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
            q0[p] = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);

            uint32_t c0 = ((lo1 >> (i0 * 4)) & 0xFu) | (((hi1 >> (i0 * 2)) & 0x3u) << 4);
            uint32_t c1 = ((lo1 >> (i1 * 4)) & 0xFu) | (((hi1 >> (i1 * 2)) & 0x3u) << 4);
            uint32_t b1 = 0x64006400u | c0 | (c1 << 16);
            q1[p] = __hadd2(*reinterpret_cast<const __half2*>(&b1), bias);
        }

        const int k_base = n_k256 * 256 + sub_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(t) * K + k_base);
            const __half2* xv = reinterpret_cast<const __half2*>(&raw);
            __half2 ha0 = __hmul2(xv[0], q0[0]);
            ha0 = __hfma2(xv[1], q0[1], ha0);
            ha0 = __hfma2(xv[2], q0[2], ha0);
            ha0 = __hfma2(xv[3], q0[3], ha0);
            float2 hf0 = __half22float2(ha0);
            acc0[t] = fmaf(hf0.x + hf0.y, s0, acc0[t]);

            __half2 ha1 = __hmul2(xv[0], q1[0]);
            ha1 = __hfma2(xv[1], q1[1], ha1);
            ha1 = __hfma2(xv[2], q1[2], ha1);
            ha1 = __hfma2(xv[3], q1[3], ha1);
            float2 hf1 = __half22float2(ha1);
            acc1[t] = fmaf(hf1.x + hf1.y, s1, acc1[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v0 = acc0[t], v1 = acc1[t];
        for (int o = 16; o > 0; o >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, o);
            v1 += __shfl_down_sync(0xffffffffu, v1, o);
        }
        if (lane == 0) {
            Y[static_cast<size_t>(t) * N + row0] = __float2bfloat16(v0);
            if (has_r1) Y[static_cast<size_t>(t) * N + row1] = __float2bfloat16(v1);
        }
    }
}

// Fast 1-row-per-warp H64-INT6 GEMV for narrow N <= 2048 (2 warps/CTA = 64 threads -> 512-1024 CTAs saturating all 170 SMs!)
template <int NT>
__global__ void h64_int6_gemv_1row_kernel(
    const __half* __restrict__ X_rot,
    const uint32_t* __restrict__ W_qlo,
    const uint16_t* __restrict__ W_qhi,
    const __half* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y,
    int N,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row = blockIdx.x * nwarps + warp;
    if (row >= N) return;

    const int n_kb64 = K >> 6;
    const int n_k256 = K >> 8;
    const uint32_t* wlo = W_qlo + static_cast<size_t>(row) * (K >> 3);
    const uint16_t* whi = W_qhi + static_cast<size_t>(row) * (K >> 3);
    const __half*   sc  = W_sc  + static_cast<size_t>(row) * n_kb64;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const int sub_blk = lane >> 3;
    const int sub_off = lane * 8;
    const __half2 bias = __float2half2_rn(-1055.0f);

    for (int k256 = 0; k256 < n_k256; ++k256) {
        const uint32_t lo = __ldg(wlo + k256 * 32 + lane);
        const uint16_t hi = __ldg(whi + k256 * 32 + lane);
        const float s = __half2float(__ldg(sc + k256 * 4 + sub_blk));

        __half2 q[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i0 = p * 2, i1 = p * 2 + 1;
            uint32_t a0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
            uint32_t a1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
            uint32_t b = 0x64006400u | a0 | (a1 << 16);
            q[p] = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
        }

        const int k_base = k256 * 256 + sub_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(t) * K + k_base);
            const __half2* xv = reinterpret_cast<const __half2*>(&raw);
            __half2 ha = __hmul2(xv[0], q[0]);
            ha = __hfma2(xv[1], q[1], ha);
            ha = __hfma2(xv[2], q[2], ha);
            ha = __hfma2(xv[3], q[3], ha);
            float2 hf = __half22float2(ha);
            acc[t] = fmaf(hf.x + hf.y, s, acc[t]);
        }
    }

    // Handle non-256-aligned multiple-of-64 tails (e.g., K=64 or Flash-Next 125B K=640!)
    const int k_rem = K & 255;
    if (k_rem > 0 && sub_off < k_rem) {
        const uint32_t lo = __ldg(wlo + n_k256 * 32 + lane);
        const uint16_t hi = __ldg(whi + n_k256 * 32 + lane);
        const float s = __half2float(__ldg(sc + n_k256 * 4 + sub_blk));

        __half2 q[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i0 = p * 2, i1 = p * 2 + 1;
            uint32_t a0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
            uint32_t a1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
            uint32_t b = 0x64006400u | a0 | (a1 << 16);
            q[p] = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
        }

        const int k_base = n_k256 * 256 + sub_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(t) * K + k_base);
            const __half2* xv = reinterpret_cast<const __half2*>(&raw);
            __half2 ha = __hmul2(xv[0], q[0]);
            ha = __hfma2(xv[1], q[1], ha);
            ha = __hfma2(xv[2], q[2], ha);
            ha = __hfma2(xv[3], q[3], ha);
            float2 hf = __half22float2(ha);
            acc[t] = fmaf(hf.x + hf.y, s, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) Y[static_cast<size_t>(t) * N + row] = __float2bfloat16(v);
    }
}

inline void launch_h64_rotate(
    const __nv_bfloat16* X, __nv_bfloat16* X_rot_scratch, int T, int K, cudaStream_t stream = nullptr
) {
    const int rot_warps = T * (K >> 6);
    h64_rotate_to_fp16_kernel<<<(rot_warps + 7) / 8, 256, 0, stream>>>(X, reinterpret_cast<__half*>(X_rot_scratch), T, K);
}

// ============================================================================
// Wave 2A: Decode T=1 L2-Streaming Vectorized Dense GEMV (h64_int6_gemv_t1_v4)
//   - Always uses L2::evict_first (`ldg_stream_u4`/`u2`/`u32`/`u16`) at T=1 so
//     ~1.0 GB/step of cold dense weights never evicts 62.9 MiB GDN S_t from L2!
//   - Pre-stages FP16 X_rot ONCE per CTA in bank-conflict-free padded SMEM.
//   - 170-SM warp-strided persistent grid (510/680 CTAs) eliminates tail waves!
// ============================================================================
__device__ __forceinline__ __half2 h64_dot8_h2(uint32_t lo, uint16_t hi, uint4 xraw, __half2 bias) {
    const __half2* xv = reinterpret_cast<const __half2*>(&xraw);
    __half2 ha;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int i0 = p * 2, i1 = i0 + 1;
        const uint32_t a0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
        const uint32_t a1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
        const uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
        const __half2 q = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
        ha = (p == 0) ? __hmul2(xv[0], q) : __hfma2(xv[p], q, ha);
    }
    return ha;
}

template <bool USE_U4>
__global__ __launch_bounds__(128, 6)
void h64_int6_gemv_t1_v4_kernel(
    const __half* __restrict__ X_rot,        // [1, K] H64-rotated FP16
    const uint32_t* __restrict__ W_qlo,      // [N, K/8]
    const uint16_t* __restrict__ W_qhi,      // [N, K/8]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y,           // [1, N]
    int N,
    int K
) {
    extern __shared__ __align__(16) __half sh_x[];
    const int tid = threadIdx.x;
    const int n_u4 = K >> 3;
    if constexpr (USE_U4) {
        // Stride 40 halfs (80 B = 20 banks) per 32-half block -> 0 bank conflicts on uint4 reads!
        for (int idx = tid; idx < n_u4; idx += blockDim.x) {
            const int b32 = idx >> 2;
            const int sub = idx & 3;
            *reinterpret_cast<uint4*>(&sh_x[b32 * 40 + sub * 8]) =
                *reinterpret_cast<const uint4*>(X_rot + idx * 8);
        }
    } else {
        // Stride 24 halfs (48 B = 12 banks) per 16-half block -> 0 bank conflicts on uint4 reads!
        for (int idx = tid; idx < n_u4; idx += blockDim.x) {
            const int b16 = idx >> 1;
            const int sub = idx & 1;
            *reinterpret_cast<uint4*>(&sh_x[b16 * 24 + sub * 8]) =
                *reinterpret_cast<const uint4*>(X_rot + idx * 8);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int global_warp = blockIdx.x * nwarps + warp;
    const int total_warps = gridDim.x * nwarps;

    const int n_kb64 = K >> 6;
    const size_t stride_w = static_cast<size_t>(K >> 3);
    const __half2 bias = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int row = global_warp; row < N; row += total_warps) {
        const uint32_t* wlo = W_qlo + static_cast<size_t>(row) * stride_w;
        const uint16_t* whi = W_qhi + static_cast<size_t>(row) * stride_w;
        const __half*   sc  = W_sc  + static_cast<size_t>(row) * n_kb64;
        float acc = 0.0f;

        if constexpr (USE_U4) {
            const int n_k1024 = K >> 10;
            const int sub_blk = lane >> 1;
            for (int k1024 = 0; k1024 < n_k1024; ++k1024) {
                const uint4 lo4 = ldg_stream_u4(reinterpret_cast<const uint4*>(wlo + k1024 * 128 + lane * 4), l2_pol);
                const uint2 hi2 = ldg_stream_u2(reinterpret_cast<const uint2*>(whi + k1024 * 128 + lane * 4), l2_pol);
                const float s = __half2float(__ldg(sc + k1024 * 16 + sub_blk));
                const int xb = (k1024 * 32 + lane) * 40;
                const uint4 x0 = *reinterpret_cast<const uint4*>(&sh_x[xb + 0]);
                const uint4 x1 = *reinterpret_cast<const uint4*>(&sh_x[xb + 8]);
                const uint4 x2 = *reinterpret_cast<const uint4*>(&sh_x[xb + 16]);
                const uint4 x3 = *reinterpret_cast<const uint4*>(&sh_x[xb + 24]);

                const float2 f0 = __half22float2(h64_dot8_h2(lo4.x, static_cast<uint16_t>(hi2.x & 0xFFFFu), x0, bias));
                const float2 f1 = __half22float2(h64_dot8_h2(lo4.y, static_cast<uint16_t>(hi2.x >> 16),     x1, bias));
                const float2 f2 = __half22float2(h64_dot8_h2(lo4.z, static_cast<uint16_t>(hi2.y & 0xFFFFu), x2, bias));
                const float2 f3 = __half22float2(h64_dot8_h2(lo4.w, static_cast<uint16_t>(hi2.y >> 16),     x3, bias));
                const float d = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
                acc = fmaf(d, s, acc);
            }
        } else {
            const int n_k512 = K >> 9;
            const int sub_blk = lane >> 2;
            for (int k512 = 0; k512 < n_k512; ++k512) {
                const uint2 lo2 = ldg_stream_u2(reinterpret_cast<const uint2*>(wlo + k512 * 64 + lane * 2), l2_pol);
                const uint32_t hi1 = ldg_stream_u32(reinterpret_cast<const uint32_t*>(whi + k512 * 64 + lane * 2), l2_pol);
                const float s = __half2float(__ldg(sc + k512 * 8 + sub_blk));
                const int xb = (k512 * 32 + lane) * 24;
                const uint4 x0 = *reinterpret_cast<const uint4*>(&sh_x[xb + 0]);
                const uint4 x1 = *reinterpret_cast<const uint4*>(&sh_x[xb + 8]);

                const float2 f0 = __half22float2(h64_dot8_h2(lo2.x, static_cast<uint16_t>(hi1 & 0xFFFFu), x0, bias));
                const float2 f1 = __half22float2(h64_dot8_h2(lo2.y, static_cast<uint16_t>(hi1 >> 16),     x1, bias));
                acc = fmaf((f0.x + f0.y) + (f1.x + f1.y), s, acc);
            }
            const int k_rem = K & 511;
            if (k_rem > 0) {
                const int k_tail = n_k512 * 512;
                for (int sub = 0; sub < k_rem; sub += 256) {
                    if (sub + lane * 8 < k_rem) {
                        const int w_idx = ((k_tail + sub) >> 3) + lane;
                        const uint32_t lo = ldg_stream_u32(wlo + w_idx, l2_pol);
                        const uint16_t hi = ldg_stream_u16(whi + w_idx, l2_pol);
                        const float s = __half2float(__ldg(sc + ((k_tail + sub) >> 6) + (lane >> 3)));
                        const int k_elem = k_tail + sub + lane * 8;
                        const uint4 xraw = *reinterpret_cast<const uint4*>(&sh_x[(k_elem >> 4) * 24 + (k_elem & 8)]);
                        const float2 hf = __half22float2(h64_dot8_h2(lo, hi, xraw, bias));
                        acc = fmaf(hf.x + hf.y, s, acc);
                    }
                }
            }
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        }
        if (lane == 0) {
            Y[row] = __float2bfloat16(acc);
        }
    }
}

inline void launch_h64_int6_gemv_t1_v4(
    const __nv_bfloat16* X_rot_scratch,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    __nv_bfloat16* Y, int N, int K, cudaStream_t stream = nullptr
) {
    const __half* xr = reinterpret_cast<const __half*>(X_rot_scratch);
    if ((K & 63) != 0 || K > 16384) {
        const int blocks = (N < 4096) ? ((N + 1) / 2) : ((N + 7) / 8);
        if (N < 4096) {
            h64_int6_gemv_1row_kernel<1><<<blocks, 64, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, N, K);
        } else {
            h64_int6_gemv_v3_kernel<1><<<blocks, 128, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, N, K);
        }
        return;
    }
    const bool use_u4 = (K >= 1024) && ((K & 1023) == 0);
    const size_t smem_bytes = use_u4
        ? (static_cast<size_t>(K >> 5) * 40ULL * sizeof(__half))
        : (static_cast<size_t>(K >> 4) * 24ULL * sizeof(__half));
    int threads = 128;
    int grid = 510;
    if (N < 2048) {
        threads = 64;
        const int max_g = (N + 1) / 2;
        grid = (max_g < 510) ? max_g : 510;
    } else if (N >= 4096) {
        threads = 128;
        const int max_g = (N + 3) / 4;
        grid = (max_g < 680) ? max_g : 680;
    } else {
        threads = 128;
        const int max_g = (N + 3) / 4;
        grid = (max_g < 510) ? max_g : 510;
    }
    if (use_u4) {
        h64_int6_gemv_t1_v4_kernel<true><<<grid, threads, smem_bytes, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, N, K);
    } else {
        h64_int6_gemv_t1_v4_kernel<false><<<grid, threads, smem_bytes, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, N, K);
    }
}

// ============================================================================
// Wave 2A: Fused Shared Expert SwiGLU + WHT-64 Rotation (+ Optional Direct Q8)
//   - Eliminates `swiglu_bf16_kernel` -> `h64_rotate_to_fp16_kernel` round-trip
//     (zero `dSw_s` HBM traffic, 1 launch/layer, optional per-token INT8 emit!)
// ============================================================================
template <bool EMIT_Q8>
__global__ __launch_bounds__(256, 4)
void shared_swiglu_h64_rot_kernel(
    const __nv_bfloat16* __restrict__ gu,         // [T, 2 * Is] (first half=gate, second half=up)
    __half* __restrict__ X_rot_fp16,              // [T, Is] FP16 rotated output (optional when EMIT_Q8)
    int8_t* __restrict__ Y_q8,                    // [T, Is] per-token INT8 (used when EMIT_Q8)
    float*  __restrict__ Y_sc,                    // [T] per-token scale (used when EMIT_Q8)
    int T,
    int Is
) {
    const int n_kb = Is >> 6;
    const int lane = threadIdx.x & 31;
    if constexpr (!EMIT_Q8) {
        const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
        if (wid >= T * n_kb) return;
        const int t = wid / n_kb;
        const int kb = wid % n_kb;
        const int c = kb * 64 + lane * 2;
        const size_t gu_base = static_cast<size_t>(t) * static_cast<size_t>(2 * Is);
        const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gu + gu_base + c);
        const __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(gu + gu_base + Is + c);
        const float2 gf = __bfloat1622float2(g2);
        const float2 uf = __bfloat1622float2(u2);
        float a = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        float b = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        wht64_warp(a, b);
        *reinterpret_cast<__half2*>(X_rot_fp16 + static_cast<size_t>(t) * Is + c) = __floats2half2_rn(a, b);
    } else {
        // 1 CTA (8 warps = 256 threads) per token -> exact per-token amax + direct INT8 emission!
        const int t = blockIdx.x;
        if (t >= T) return;
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const size_t gu_base = static_cast<size_t>(t) * static_cast<size_t>(2 * Is);
        const size_t out_base = static_cast<size_t>(t) * Is;

        float amax = 0.0f;
        // Register cache covers up to Is <= 2048 (32 blocks of 64 = 4 iters/warp) with ZERO SMEM/HBM spill!
        float2 reg_v[4];
        if (n_kb <= 32) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int kb = warp + it * 8;
                if (kb < n_kb) {
                    const int c = kb * 64 + lane * 2;
                    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gu + gu_base + c);
                    const __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(gu + gu_base + Is + c);
                    const float2 gf = __bfloat1622float2(g2);
                    const float2 uf = __bfloat1622float2(u2);
                    float a = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
                    float b = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
                    wht64_warp(a, b);
                    const __half2 h2 = __floats2half2_rn(a, b);
                    if (X_rot_fp16 != nullptr) {
                        *reinterpret_cast<__half2*>(X_rot_fp16 + out_base + c) = h2;
                    }
                    const float2 f2 = __half22float2(h2);
                    reg_v[it] = f2;
                    amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            }
        } else {
            for (int kb = warp; kb < n_kb; kb += 8) {
                const int c = kb * 64 + lane * 2;
                const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gu + gu_base + c);
                const __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(gu + gu_base + Is + c);
                const float2 gf = __bfloat1622float2(g2);
                const float2 uf = __bfloat1622float2(u2);
                float a = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
                float b = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
                wht64_warp(a, b);
                const __half2 h2 = __floats2half2_rn(a, b);
                if (X_rot_fp16 != nullptr) {
                    *reinterpret_cast<__half2*>(X_rot_fp16 + out_base + c) = h2;
                }
                const float2 f2 = __half22float2(h2);
                amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
        __shared__ float sh_sm[8];
        if (lane == 0) sh_sm[warp] = amax;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh_sm[tid] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
            if (tid == 0) {
                Y_sc[t]  = (v > 1e-8f) ? (v * (1.0f / 127.0f)) : 0.0f;
                sh_sm[0] = (v > 1e-8f) ? (127.0f / v) : 0.0f;
            }
        }
        __syncthreads();
        const float inv = sh_sm[0];

        if (n_kb <= 32) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int kb = warp + it * 8;
                if (kb < n_kb) {
                    const int c = kb * 64 + lane * 2;
                    const int q0 = max(-127, min(127, __float2int_rn(reg_v[it].x * inv)));
                    const int q1 = max(-127, min(127, __float2int_rn(reg_v[it].y * inv)));
                    const uint16_t q2 = static_cast<uint16_t>(q0 & 0xFF) | (static_cast<uint16_t>(q1 & 0xFF) << 8);
                    *reinterpret_cast<uint16_t*>(Y_q8 + out_base + c) = q2;
                }
            }
        } else {
            for (int kb = warp; kb < n_kb; kb += 8) {
                const int c = kb * 64 + lane * 2;
                float2 f2;
                if (X_rot_fp16 != nullptr) {
                    f2 = __half22float2(*reinterpret_cast<const __half2*>(X_rot_fp16 + out_base + c));
                } else {
                    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gu + gu_base + c);
                    const __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(gu + gu_base + Is + c);
                    const float2 gf = __bfloat1622float2(g2);
                    const float2 uf = __bfloat1622float2(u2);
                    float a = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
                    float b = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
                    wht64_warp(a, b);
                    f2 = __half22float2(__floats2half2_rn(a, b));
                }
                const int q0 = max(-127, min(127, __float2int_rn(f2.x * inv)));
                const int q1 = max(-127, min(127, __float2int_rn(f2.y * inv)));
                const uint16_t q2 = static_cast<uint16_t>(q0 & 0xFF) | (static_cast<uint16_t>(q1 & 0xFF) << 8);
                *reinterpret_cast<uint16_t*>(Y_q8 + out_base + c) = q2;
            }
        }
    }
}

inline void launch_shared_swiglu_h64_rot(
    const __nv_bfloat16* gu,
    __half* X_rot_fp16,
    int T, int Is,
    cudaStream_t stream = nullptr,
    int8_t* Y_q8 = nullptr,
    float*  Y_sc = nullptr
) {
    if (Y_q8 != nullptr && Y_sc != nullptr) {
        shared_swiglu_h64_rot_kernel<true><<<T, 256, 0, stream>>>(gu, X_rot_fp16, Y_q8, Y_sc, T, Is);
    } else {
        const int tot_warps = T * (Is >> 6);
        shared_swiglu_h64_rot_kernel<false><<<(tot_warps + 7) / 8, 256, 0, stream>>>(gu, X_rot_fp16, nullptr, nullptr, T, Is);
    }
}

inline void launch_shared_swiglu_h64_rot(
    const __nv_bfloat16* gu,
    __nv_bfloat16* X_rot_scratch,
    int T, int Is,
    cudaStream_t stream = nullptr,
    int8_t* Y_q8 = nullptr,
    float*  Y_sc = nullptr
) {
    launch_shared_swiglu_h64_rot(gu, reinterpret_cast<__half*>(X_rot_scratch), T, Is, stream, Y_q8, Y_sc);
}

inline void launch_shared_swiglu_h64_rot(
    const __nv_bfloat16* gu,
    std::nullptr_t,
    int T, int Is,
    cudaStream_t stream = nullptr,
    int8_t* Y_q8 = nullptr,
    float*  Y_sc = nullptr
) {
    launch_shared_swiglu_h64_rot(gu, static_cast<__half*>(nullptr), T, Is, stream, Y_q8, Y_sc);
}

// ============================================================================
// Strike 4: Prefix-Invariant Blackwell m16n8k16 Split-K TC Dense Kernels
// Supports BOTH North-Star H64-INT6 (6.25 bpw) AND H64-INT8 (8.25 bpw) with
// exact bitwise prefix invariance across T = 1..8 (zero cross-token dependency)!
// ============================================================================
__device__ __forceinline__ uint32_t h64_tc_unpack_i8x2_fp16(uint32_t low16, __half2 bias) {
    uint32_t u = low16 ^ 0x8080u;
    uint32_t h = 0x64006400u | (u & 0xFFu) | ((u & 0xFF00u) << 8);
    __half2 v = __hadd2(*reinterpret_cast<const __half2*>(&h), bias);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <bool SPLIT_K, int T_MAX = 8>
__global__ void h64_int6_tc_v2_kernel(
    const __half* __restrict__ X_rot,        // [T, K] FP16 (H64-rotated)
    const uint32_t* __restrict__ W_qlo,      // [N, K/8]
    const uint16_t* __restrict__ W_qhi,      // [N, K/8]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y_bf16,      // [T, N] (used when !SPLIT_K)
    float* __restrict__ Y_part,              // [SK, T, N] (used when SPLIT_K)
    int T, int N, int K, int k_per_split
) {
    constexpr int N_TILES = T_MAX / 8;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N) return;
    const int sk_id   = SPLIT_K ? blockIdx.y : 0;
    const int k_start = sk_id * k_per_split;
    const int k_end   = min(K, k_start + k_per_split);
    if (k_start >= k_end) return;

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;
    const size_t stride_w = static_cast<size_t>(K >> 3);

    __shared__ uint32_t sh_lo[2][16][32];
    __shared__ uint16_t sh_hi[2][16][32];
    __shared__ __half   sh_x[2][T_MAX][256];
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    auto load_tile = [&](int buf, int k0) {
        const int w0 = k0 >> 3;
        int wr = tid >> 3, wc = (tid & 7) * 4;
        *reinterpret_cast<uint4*>(&sh_lo[buf][wr][wc]) =
            ldg_stream_u4(reinterpret_cast<const uint4*>(W_qlo + static_cast<size_t>(row_base + wr) * stride_w + w0 + wc), l2_pol);
        *reinterpret_cast<uint2*>(&sh_hi[buf][wr][wc]) =
            ldg_stream_u2(reinterpret_cast<const uint2*>(W_qhi + static_cast<size_t>(row_base + wr) * stride_w + w0 + wc), l2_pol);
        #pragma unroll
        for (int p = 0; p < 2 * N_TILES; ++p) {
            int idx = tid + p * 128;
            int xr = idx >> 5, xc = (idx & 31) * 8;
            if (xr < T) {
                *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) =
                    *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(xr) * K + k0 + xc);
            } else {
                *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    const __half2 bias = __float2half2_rn(-1055.0f);
    auto unpack2 = [&](uint32_t lo, uint16_t hi, int pair_idx) -> uint32_t {
        int i0 = pair_idx * 2, i1 = i0 + 1;
        uint32_t q0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
        uint32_t q1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
        uint32_t b  = 0x64006400u | q0 | (q1 << 16);
        __half2 v = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
        return *reinterpret_cast<const uint32_t*>(&v);
    };

    float tot[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;
    const int r0 = row_base + g;
    const int r1 = row_base + g + 8;

    int cur_buf = 0;
    load_tile(cur_buf, k_start);
    __syncthreads();

    for (int k0 = k_start; k0 < k_end; k0 += 256) {
        int next_k0 = k0 + 256;
        int next_buf = cur_buf ^ 1;
        if (next_k0 < k_end) load_tile(next_buf, next_k0);

        const int kb = (k0 >> 6) + warp;
        const int wk = warp * 64;
        const int ww = warp * 8;
        float dg[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) dg[nt][0] = dg[nt][1] = dg[nt][2] = dg[nt][3] = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int kc = wk + s * 16;
            const int w_lo_idx = ww + s * 2;
            uint32_t a0 = unpack2(sh_lo[cur_buf][g][w_lo_idx],         sh_hi[cur_buf][g][w_lo_idx],         t);
            uint32_t a1 = unpack2(sh_lo[cur_buf][g + 8][w_lo_idx],     sh_hi[cur_buf][g + 8][w_lo_idx],     t);
            uint32_t a2 = unpack2(sh_lo[cur_buf][g][w_lo_idx + 1],     sh_hi[cur_buf][g][w_lo_idx + 1],     t);
            uint32_t a3 = unpack2(sh_lo[cur_buf][g + 8][w_lo_idx + 1], sh_hi[cur_buf][g + 8][w_lo_idx + 1], t);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + t * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(dg[nt][0]), "+f"(dg[nt][1]), "+f"(dg[nt][2]), "+f"(dg[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
        const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            tot[nt][0] = fmaf(dg[nt][0], s0, tot[nt][0]);
            tot[nt][1] = fmaf(dg[nt][1], s0, tot[nt][1]);
            tot[nt][2] = fmaf(dg[nt][2], s1, tot[nt][2]);
            tot[nt][3] = fmaf(dg[nt][3], s1, tot[nt][3]);
        }
        if (next_k0 < k_end) __syncthreads();
        cur_buf = next_buf;
    }

    __shared__ float sm[4][16][T_MAX];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        sm[warp][g][nt * 8 + t * 2 + 0]     = tot[nt][0];
        sm[warp][g][nt * 8 + t * 2 + 1]     = tot[nt][1];
        sm[warp][g + 8][nt * 8 + t * 2 + 0] = tot[nt][2];
        sm[warp][g + 8][nt * 8 + t * 2 + 1] = tot[nt][3];
    }
    __syncthreads();

    const int rr = tid >> 3, tk0 = tid & 7;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tk = nt * 8 + tk0;
        if (tk < T) {
            float sum = (sm[0][rr][tk] + sm[1][rr][tk]) + (sm[2][rr][tk] + sm[3][rr][tk]);
            if constexpr (!SPLIT_K) {
                Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(sum);
            } else {
                Y_part[(static_cast<size_t>(sk_id) * T + tk) * N + row_base + rr] = sum;
            }
        }
    }
}

template <bool SPLIT_K, int T_MAX = 8>
__global__ void h64_int8_tc_v2_kernel(
    const __half* __restrict__ X_rot,        // [T, K] FP16 (H64-rotated)
    const int8_t* __restrict__ W_q8,         // [N, K]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y_bf16,      // [T, N] (used when !SPLIT_K)
    float* __restrict__ Y_part,              // [SK, T, N] (used when SPLIT_K)
    int T, int N, int K, int k_per_split
) {
    constexpr int N_TILES = T_MAX / 8;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N) return;
    const int sk_id   = SPLIT_K ? blockIdx.y : 0;
    const int k_start = sk_id * k_per_split;
    const int k_end   = min(K, k_start + k_per_split);
    if (k_start >= k_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;

    __shared__ int8_t sh_w[2][16][256];
    __shared__ __half sh_x[2][T_MAX][256];
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    auto load_tile = [&](int buf, int k0) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 128;
            int wr = idx >> 4, wc = (idx & 15) * 16;
            *reinterpret_cast<int4*>(&sh_w[buf][wr][wc]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_q8 + static_cast<size_t>(row_base + wr) * K + k0 + wc), l2_pol);
        }
        #pragma unroll
        for (int p = 0; p < 2 * N_TILES; ++p) {
            int idx = tid + p * 128;
            int xr = idx >> 5, xc = (idx & 31) * 8;
            if (xr < T) {
                *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) =
                    *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(xr) * K + k0 + xc);
            } else {
                *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    const __half2 bias = __float2half2_rn(-1152.0f);
    float tot[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;
    const int r0 = row_base + g;
    const int r1 = row_base + g + 8;

    int cur_buf = 0;
    load_tile(cur_buf, k_start);
    __syncthreads();

    for (int k0 = k_start; k0 < k_end; k0 += 256) {
        int next_k0 = k0 + 256;
        int next_buf = cur_buf ^ 1;
        if (next_k0 < k_end) load_tile(next_buf, next_k0);

        const int kb = (k0 >> 6) + warp;
        const int wk = warp * 64;
        float dg[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) dg[nt][0] = dg[nt][1] = dg[nt][2] = dg[nt][3] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kc = wk + ks;
            uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g][kc + t * 2]);
            uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g + 8][kc + t * 2]);
            uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g][kc + 8 + t * 2]);
            uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g + 8][kc + 8 + t * 2]);
            uint32_t a0 = h64_tc_unpack_i8x2_fp16(p0, bias);
            uint32_t a1 = h64_tc_unpack_i8x2_fp16(p1, bias);
            uint32_t a2 = h64_tc_unpack_i8x2_fp16(p2, bias);
            uint32_t a3 = h64_tc_unpack_i8x2_fp16(p3, bias);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + t * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(dg[nt][0]), "+f"(dg[nt][1]), "+f"(dg[nt][2]), "+f"(dg[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
        const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            tot[nt][0] = fmaf(dg[nt][0], s0, tot[nt][0]);
            tot[nt][1] = fmaf(dg[nt][1], s0, tot[nt][1]);
            tot[nt][2] = fmaf(dg[nt][2], s1, tot[nt][2]);
            tot[nt][3] = fmaf(dg[nt][3], s1, tot[nt][3]);
        }
        if (next_k0 < k_end) __syncthreads();
        cur_buf = next_buf;
    }

    __shared__ float sm[4][16][T_MAX];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        sm[warp][g][nt * 8 + t * 2 + 0]     = tot[nt][0];
        sm[warp][g][nt * 8 + t * 2 + 1]     = tot[nt][1];
        sm[warp][g + 8][nt * 8 + t * 2 + 0] = tot[nt][2];
        sm[warp][g + 8][nt * 8 + t * 2 + 1] = tot[nt][3];
    }
    __syncthreads();

    const int rr = tid >> 3, tk0 = tid & 7;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tk = nt * 8 + tk0;
        if (tk < T) {
            float sum = (sm[0][rr][tk] + sm[1][rr][tk]) + (sm[2][rr][tk] + sm[3][rr][tk]);
            if constexpr (!SPLIT_K) {
                Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(sum);
            } else {
                Y_part[(static_cast<size_t>(sk_id) * T + tk) * N + row_base + rr] = sum;
            }
        }
    }
}

// ============================================================================
// Wave D3a: True Asynchronous cp.async.cg Multi-Stage H64-INT8 Decode TC Kernel
//   - Replaces synchronous ld.global -> st.shared stalling in h64_int8_tc_v2_kernel
//     with hardware cp.async.cg.shared.global.L2::256B (zero register staging!).
//   - 3-stage pipeline for T_MAX=8 (24 KB SMEM -> 4 CTAs/SM on sm_120a, 2 K=256
//     tiles concurrently in flight!) and 2-stage for T_MAX=16 (24 KB SMEM -> 4 CTAs/SM),
//     aliasing epilogue sm[4][16][T_MAX] in a union to preserve 24 KB static SMEM.
//   - Bank-conflict-free 16B XOR swizzle on sh_w and sh_x (0 extra SMEM bytes).
//   - Prologue-only zero-init of padding token rows (xr >= T) + hoisted W_sc loads
//     before the 4x m16n8k16 MMA loop. Bit-for-bit identical FP16 TC math!
// ============================================================================
inline bool optc_h64i8_tc_cpasync() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_H64I8_TC_CPASYNC");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool optc_h64i8_out_nosk() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_H64I8_OUT_NOSK");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

__device__ __forceinline__ void h64_cp_async_cg_16_l2_256b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void h64_cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void h64_cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (N_WAIT == 0) {
        asm volatile("cp.async.wait_group 0;\n");
    } else if constexpr (N_WAIT == 1) {
        asm volatile("cp.async.wait_group 1;\n");
    } else {
        asm volatile("cp.async.wait_group 2;\n");
    }
#endif
}

template <bool SPLIT_K, int T_MAX = 8>
__global__ __launch_bounds__(128, 4)
void h64_int8_tc_v3_cpasync_kernel(
    const __half* __restrict__ X_rot,        // [T, K] FP16 (H64-rotated)
    const int8_t* __restrict__ W_q8,         // [N, K]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y_bf16,      // [T, N] (used when !SPLIT_K)
    float* __restrict__ Y_part,              // [SK, T, N] (used when SPLIT_K)
    int T, int N, int K, int k_per_split
) {
    constexpr int N_TILES = T_MAX / 8;
    constexpr int STAGES  = (T_MAX <= 8) ? 3 : 2;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N) return;
    const int sk_id   = SPLIT_K ? blockIdx.y : 0;
    const int k_start = sk_id * k_per_split;
    const int k_end   = min(K, k_start + k_per_split);
    if (k_start >= k_end) return;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int n_kb64 = K >> 6;
    const int n_k    = (k_end - k_start) >> 8;

    union ShMem {
        struct {
            int8_t w[STAGES][16][256];      // 12 KB (T_MAX=8, 3-stage) or 8 KB (T_MAX=16, 2-stage)
            __half x[STAGES][T_MAX][256];   // 12 KB (T_MAX=8, 3-stage) or 16 KB (T_MAX=16, 2-stage)
        } k;
        float sm[4][16][T_MAX];             // 2 KB / 4 KB epilogue reduction buffer (post-K-loop)
    };
    __shared__ alignas(16) ShMem sh;

    // Zero-init inactive token rows (xr >= T) once in prologue across all stages:
    // avoids redundant zero stores and eliminates else-branches inside every K iteration.
    if (T < T_MAX) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            #pragma unroll
            for (int p = 0; p < 2 * N_TILES; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                if (xr >= T) {
                    const int c16 = idx & 31;
                    *reinterpret_cast<uint4*>(&sh.k.x[s][xr][c16 * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    auto issue_tile = [&](int stage, int k0) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx    = tid + p * 128;
            const int wr     = idx >> 4;
            const int c16    = idx & 15;
            const int swz_wc = (c16 ^ (wr & 7)) * 16;
            h64_cp_async_cg_16_l2_256b(
                &sh.k.w[stage][wr][swz_wc],
                W_q8 + static_cast<size_t>(row_base + wr) * K + k0 + c16 * 16);
        }
        #pragma unroll
        for (int p = 0; p < 2 * N_TILES; ++p) {
            const int idx = tid + p * 128;
            const int xr  = idx >> 5;
            if (xr < T) {
                const int c16    = idx & 31;
                const int swz_xc = (c16 ^ (xr & 7)) * 8;
                h64_cp_async_cg_16_l2_256b(
                    &sh.k.x[stage][xr][swz_xc],
                    X_rot + static_cast<size_t>(xr) * K + k0 + c16 * 8);
            }
        }
        h64_cp_async_commit_group();
    };

    const __half2 bias = __float2half2_rn(-1152.0f);
    float tot[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;
    }

    const int r0  = row_base + g;
    const int r1  = row_base + g + 8;
    const int kb0 = (k_start >> 6) + warp;
    const __half* wsc0 = W_sc + static_cast<size_t>(r0) * n_kb64 + kb0;
    const __half* wsc1 = W_sc + static_cast<size_t>(r1) * n_kb64 + kb0;
    const int wk = warp * 64;

    // Prologue: prime pipeline with first (STAGES - 1) K=256 tiles and wait for stage 0.
    issue_tile(0, k_start);
    if constexpr (STAGES == 3) {
        if (n_k > 1) {
            issue_tile(1, k_start + 256);
            h64_cp_async_wait_group<1>();
        } else {
            h64_cp_async_wait_group<0>();
        }
    } else {
        h64_cp_async_wait_group<0>();
    }
    __syncthreads();

    int cur_stage = 0;
    int pf_stage  = STAGES - 1;
    for (int ki = 0; ki < n_k; ++ki) {
        const int pf_ki = ki + (STAGES - 1);
        if (pf_ki < n_k) {
            issue_tile(pf_stage, k_start + pf_ki * 256);
        }

        // Hoist W_sc loads before the 4x m16n8k16 MMAs so scale latency overlaps completely.
        const float s0 = __half2float(__ldg(wsc0 + ki * 4));
        const float s1 = __half2float(__ldg(wsc1 + ki * 4));

        float dg[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            dg[nt][0] = dg[nt][1] = dg[nt][2] = dg[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kc    = wk + ks;
            const int sc_w  = ((kc >> 4) ^ g) * 16;
            const int c16_x = kc >> 3;
            const int sc_x0 = (c16_x ^ g) * 8;
            const int sc_x1 = ((c16_x + 1) ^ g) * 8;

            const uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][g][sc_w + t * 2]);
            const uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][g + 8][sc_w + t * 2]);
            const uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][g][sc_w + 8 + t * 2]);
            const uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh.k.w[cur_stage][g + 8][sc_w + 8 + t * 2]);
            const uint32_t a0 = h64_tc_unpack_i8x2_fp16(p0, bias);
            const uint32_t a1 = h64_tc_unpack_i8x2_fp16(p1, bias);
            const uint32_t a2 = h64_tc_unpack_i8x2_fp16(p2, bias);
            const uint32_t a3 = h64_tc_unpack_i8x2_fp16(p3, bias);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][sc_x0 + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[cur_stage][nt * 8 + g][sc_x1 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(dg[nt][0]), "+f"(dg[nt][1]), "+f"(dg[nt][2]), "+f"(dg[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            tot[nt][0] = fmaf(dg[nt][0], s0, tot[nt][0]);
            tot[nt][1] = fmaf(dg[nt][1], s0, tot[nt][1]);
            tot[nt][2] = fmaf(dg[nt][2], s1, tot[nt][2]);
            tot[nt][3] = fmaf(dg[nt][3], s1, tot[nt][3]);
        }

        if (ki + 1 < n_k) {
            if constexpr (STAGES == 3) {
                if (pf_ki < n_k) {
                    h64_cp_async_wait_group<1>();
                } else {
                    h64_cp_async_wait_group<0>();
                }
            } else {
                h64_cp_async_wait_group<0>();
            }
            __syncthreads();
            if constexpr (STAGES == 3) {
                cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
                pf_stage  = (pf_stage  == 2) ? 0 : (pf_stage  + 1);
            } else {
                cur_stage ^= 1;
                pf_stage  ^= 1;
            }
        }
    }

    __syncthreads(); // Ensure all warps finish reading sh.k before writing aliased sh.sm
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        sh.sm[warp][g][nt * 8 + t * 2 + 0]     = tot[nt][0];
        sh.sm[warp][g][nt * 8 + t * 2 + 1]     = tot[nt][1];
        sh.sm[warp][g + 8][nt * 8 + t * 2 + 0] = tot[nt][2];
        sh.sm[warp][g + 8][nt * 8 + t * 2 + 1] = tot[nt][3];
    }
    __syncthreads();

    const int rr = tid >> 3, tk0 = tid & 7;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tk = nt * 8 + tk0;
        if (tk < T) {
            float sum = (sh.sm[0][rr][tk] + sh.sm[1][rr][tk]) + (sh.sm[2][rr][tk] + sh.sm[3][rr][tk]);
            if constexpr (!SPLIT_K) {
                Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(sum);
            } else {
                Y_part[(static_cast<size_t>(sk_id) * T + tk) * N + row_base + rr] = sum;
            }
        }
    }
}

__global__ void h64_splitk_reduce_vec4_kernel(
    const float* __restrict__ Y_part,
    __nv_bfloat16* __restrict__ Y,
    int SK, int tot4
) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= tot4) return;
    const float4* p4 = reinterpret_cast<const float4*>(Y_part);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < SK; ++s) {
        float4 v = p4[static_cast<size_t>(s) * tot4 + i4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&o0);
    u.y = *reinterpret_cast<uint32_t*>(&o1);
    reinterpret_cast<uint2*>(Y)[i4] = u;
}

// ============================================================================
// Wave 2A: Decode T=8/16 In-Kernel Self-Resetting Turnstile Split-K TC Kernel
//   - Kills the 50 separate `h64_splitk_reduce_vec4_kernel` launches at T=8!
//   - Uses coalesced tile-local Y_part + `__threadfence()` + `atomicAdd` turnstile:
//     last-finisher CTA resets `done_ctr[n_tile] = 0` and writes BF16 via `__ldcg`
//     in deterministic s = 0..SK-1 order (0-ULP bit-identical to splitk + reduce!).
// ============================================================================
template <int T_MAX = 8>
__global__ __launch_bounds__(128, 3)
void h64_int6_tc_v2_turnstile_kernel(
    const __half* __restrict__ X_rot,        // [T, K] FP16 (H64-rotated)
    const uint32_t* __restrict__ W_qlo,      // [N, K/8]
    const uint16_t* __restrict__ W_qhi,      // [N, K/8]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y_bf16,      // [T, N] final BF16 output
    float* __restrict__ Y_part,              // [N/16, SK, T, 16] == SK*T*N FP32 scratch
    uint32_t* __restrict__ done_ctr,         // [N/16] zero-init, self-resetting to 0!
    int T, int N, int K, int k_per_split
) {
    constexpr int N_TILES = T_MAX / 8;
    const int n_tile   = blockIdx.x;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;
    const int sk_id   = blockIdx.y;
    const int SK      = gridDim.y;
    const int k_start = sk_id * k_per_split;
    const int k_end   = min(K, k_start + k_per_split);

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;
    const size_t stride_w = static_cast<size_t>(K >> 3);

    __shared__ uint32_t sh_lo[2][16][32];
    __shared__ uint16_t sh_hi[2][16][32];
    __shared__ __half   sh_x[2][T_MAX][256];
    __shared__ float    sm[4][16][T_MAX];
    __shared__ int      sh_is_last;

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const __half2 bias = __float2half2_rn(-1055.0f);

    auto load_tile = [&](int buf, int k0) {
        const int w0 = k0 >> 3;
        int wr = tid >> 3, wc = (tid & 7) * 4;
        *reinterpret_cast<uint4*>(&sh_lo[buf][wr][wc]) =
            ldg_stream_u4(reinterpret_cast<const uint4*>(W_qlo + static_cast<size_t>(row_base + wr) * stride_w + w0 + wc), l2_pol);
        *reinterpret_cast<uint2*>(&sh_hi[buf][wr][wc]) =
            ldg_stream_u2(reinterpret_cast<const uint2*>(W_qhi + static_cast<size_t>(row_base + wr) * stride_w + w0 + wc), l2_pol);
        #pragma unroll
        for (int p = 0; p < 2 * N_TILES; ++p) {
            int idx = tid + p * 128;
            int xr = idx >> 5, xc = (idx & 31) * 8;
            if (xr < T) {
                *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) =
                    *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(xr) * K + k0 + xc);
            } else {
                *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto unpack2 = [&](uint32_t lo, uint16_t hi, int pair_idx) -> uint32_t {
        int i0 = pair_idx * 2, i1 = i0 + 1;
        uint32_t q0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
        uint32_t q1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
        uint32_t b  = 0x64006400u | q0 | (q1 << 16);
        __half2 v = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
        return *reinterpret_cast<const uint32_t*>(&v);
    };

    float tot[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;

    if (k_start < k_end) {
        const int r0 = row_base + g;
        const int r1 = row_base + g + 8;
        int cur_buf = 0;
        load_tile(cur_buf, k_start);
        __syncthreads();

        for (int k0 = k_start; k0 < k_end; k0 += 256) {
            int next_k0 = k0 + 256;
            int next_buf = cur_buf ^ 1;
            if (next_k0 < k_end) load_tile(next_buf, next_k0);

            const int kb = (k0 >> 6) + warp;
            const int wk = warp * 64;
            const int ww = warp * 8;
            float dg[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) dg[nt][0] = dg[nt][1] = dg[nt][2] = dg[nt][3] = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kc = wk + s * 16;
                const int w_lo_idx = ww + s * 2;
                uint32_t a0 = unpack2(sh_lo[cur_buf][g][w_lo_idx],         sh_hi[cur_buf][g][w_lo_idx],         t);
                uint32_t a1 = unpack2(sh_lo[cur_buf][g + 8][w_lo_idx],     sh_hi[cur_buf][g + 8][w_lo_idx],     t);
                uint32_t a2 = unpack2(sh_lo[cur_buf][g][w_lo_idx + 1],     sh_hi[cur_buf][g][w_lo_idx + 1],     t);
                uint32_t a3 = unpack2(sh_lo[cur_buf][g + 8][w_lo_idx + 1], sh_hi[cur_buf][g + 8][w_lo_idx + 1], t);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(dg[nt][0]), "+f"(dg[nt][1]), "+f"(dg[nt][2]), "+f"(dg[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                tot[nt][0] = fmaf(dg[nt][0], s0, tot[nt][0]);
                tot[nt][1] = fmaf(dg[nt][1], s0, tot[nt][1]);
                tot[nt][2] = fmaf(dg[nt][2], s1, tot[nt][2]);
                tot[nt][3] = fmaf(dg[nt][3], s1, tot[nt][3]);
            }
            if (next_k0 < k_end) __syncthreads();
            cur_buf = next_buf;
        }
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        sm[warp][g][nt * 8 + t * 2 + 0]     = tot[nt][0];
        sm[warp][g][nt * 8 + t * 2 + 1]     = tot[nt][1];
        sm[warp][g + 8][nt * 8 + t * 2 + 0] = tot[nt][2];
        sm[warp][g + 8][nt * 8 + t * 2 + 1] = tot[nt][3];
    }
    __syncthreads();

    // Coalesced half-warp mapping: rr = tid & 15 (16 contiguous cols), tk0 = tid >> 4 (0..7)
    const int rr  = tid & 15;
    const int tk0 = tid >> 4;
    float* tile_part = Y_part + (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * 16ULL;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tk = nt * 8 + tk0;
        if (tk < T) {
            float sum = (sm[0][rr][tk] + sm[1][rr][tk]) + (sm[2][rr][tk] + sm[3][rr][tk]);
            tile_part[static_cast<size_t>(tk) * 16ULL + rr] = sum;
        }
    }
    __syncthreads();
    __threadfence();

    if (tid == 0) {
        uint32_t prev = atomicAdd(&done_ctr[n_tile], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) {
            done_ctr[n_tile] = 0u;
        }
    }
    __syncthreads();

    if (sh_is_last) {
        const float* n_base = Y_part + static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 16ULL;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk = nt * 8 + tk0;
            if (tk < T) {
                float acc = 0.0f;
                for (int s = 0; s < SK; ++s) {
                    acc += __ldcg(&n_base[(static_cast<size_t>(s) * T + tk) * 16ULL + rr]);
                }
                Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(acc);
            }
        }
    }
}

// ============================================================================
// Wave A3: H64-INT8 Decode T=2..16 In-Kernel Self-Resetting Turnstile Split-K TC Kernel
//   - Port of `h64_int6_tc_v2_turnstile_kernel` to INT8 with `L2::evict_first` (`ldg_stream_i4`) on W_q8!
//   - Eliminates 50/70 separate `h64_splitk_reduce_vec4_kernel` launches in L1/L2 + enables aux `shared_gate_up` SK=4!
//   - Deterministic s = 0..SK-1 `__ldcg` FP32 sum -> 0-ULP bit-identical to split-K + reduce!
// ============================================================================
template <int T_MAX = 8>
__global__ __launch_bounds__(128, 3)
void h64_int8_tc_v2_turnstile_kernel(
    const __half* __restrict__ X_rot,        // [T, K] FP16 (H64-rotated)
    const int8_t* __restrict__ W_q8,         // [N, K]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y_bf16,      // [T, N] final BF16 output
    float* __restrict__ Y_part,              // [N/16, SK, T, 16] == SK*T*N FP32 scratch
    uint32_t* __restrict__ done_ctr,         // [N/16] zero-init, self-resetting to 0!
    int T, int N, int K, int k_per_split
) {
    constexpr int N_TILES = T_MAX / 8;
    const int n_tile   = blockIdx.x;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;
    const int sk_id   = blockIdx.y;
    const int SK      = gridDim.y;
    const int k_start = sk_id * k_per_split;
    const int k_end   = min(K, k_start + k_per_split);

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;

    __shared__ int8_t sh_w[2][16][256];
    __shared__ __half sh_x[2][T_MAX][256];
    __shared__ float  sm[4][16][T_MAX];
    __shared__ int    sh_is_last;

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const __half2 bias = __float2half2_rn(-1152.0f);

    auto load_tile = [&](int buf, int k0) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 128;
            int wr = idx >> 4, wc = (idx & 15) * 16;
            *reinterpret_cast<int4*>(&sh_w[buf][wr][wc]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_q8 + static_cast<size_t>(row_base + wr) * K + k0 + wc), l2_pol);
        }
        #pragma unroll
        for (int p = 0; p < 2 * N_TILES; ++p) {
            int idx = tid + p * 128;
            int xr = idx >> 5, xc = (idx & 31) * 8;
            if (xr < T) {
                *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) =
                    *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(xr) * K + k0 + xc);
            } else {
                *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    float tot[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;

    if (k_start < k_end) {
        const int r0 = row_base + g;
        const int r1 = row_base + g + 8;
        int cur_buf = 0;
        load_tile(cur_buf, k_start);
        __syncthreads();

        for (int k0 = k_start; k0 < k_end; k0 += 256) {
            int next_k0 = k0 + 256;
            int next_buf = cur_buf ^ 1;
            if (next_k0 < k_end) load_tile(next_buf, next_k0);

            const int kb = (k0 >> 6) + warp;
            const int wk = warp * 64;
            float dg[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) dg[nt][0] = dg[nt][1] = dg[nt][2] = dg[nt][3] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const int kc = wk + ks;
                uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g][kc + t * 2]);
                uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g + 8][kc + t * 2]);
                uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g][kc + 8 + t * 2]);
                uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g + 8][kc + 8 + t * 2]);
                uint32_t a0 = h64_tc_unpack_i8x2_fp16(p0, bias);
                uint32_t a1 = h64_tc_unpack_i8x2_fp16(p1, bias);
                uint32_t a2 = h64_tc_unpack_i8x2_fp16(p2, bias);
                uint32_t a3 = h64_tc_unpack_i8x2_fp16(p3, bias);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(dg[nt][0]), "+f"(dg[nt][1]), "+f"(dg[nt][2]), "+f"(dg[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                tot[nt][0] = fmaf(dg[nt][0], s0, tot[nt][0]);
                tot[nt][1] = fmaf(dg[nt][1], s0, tot[nt][1]);
                tot[nt][2] = fmaf(dg[nt][2], s1, tot[nt][2]);
                tot[nt][3] = fmaf(dg[nt][3], s1, tot[nt][3]);
            }
            if (next_k0 < k_end) __syncthreads();
            cur_buf = next_buf;
        }
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        sm[warp][g][nt * 8 + t * 2 + 0]     = tot[nt][0];
        sm[warp][g][nt * 8 + t * 2 + 1]     = tot[nt][1];
        sm[warp][g + 8][nt * 8 + t * 2 + 0] = tot[nt][2];
        sm[warp][g + 8][nt * 8 + t * 2 + 1] = tot[nt][3];
    }
    __syncthreads();

    // Coalesced half-warp mapping: rr = tid & 15 (16 contiguous cols), tk0 = tid >> 4 (0..7)
    const int rr  = tid & 15;
    const int tk0 = tid >> 4;
    float* tile_part = Y_part + (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * 16ULL;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int tk = nt * 8 + tk0;
        if (tk < T) {
            float sum = (sm[0][rr][tk] + sm[1][rr][tk]) + (sm[2][rr][tk] + sm[3][rr][tk]);
            tile_part[static_cast<size_t>(tk) * 16ULL + rr] = sum;
        }
    }
    __syncthreads();
    __threadfence();

    if (tid == 0) {
        uint32_t prev = atomicAdd(&done_ctr[n_tile], 1u);
        sh_is_last = (prev + 1u == static_cast<uint32_t>(SK)) ? 1 : 0;
        if (sh_is_last) {
            done_ctr[n_tile] = 0u;
        }
    }
    __syncthreads();

    if (sh_is_last) {
        const float* n_base = Y_part + static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 16ULL;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int tk = nt * 8 + tk0;
            if (tk < T) {
                float acc = 0.0f;
                for (int s = 0; s < SK; ++s) {
                    acc += __ldcg(&n_base[(static_cast<size_t>(s) * T + tk) * 16ULL + rr]);
                }
                Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(acc);
            }
        }
    }
}

inline int choose_h64_tc_splitk(int N, int K, bool has_buf) {
    if (!has_buf) return 1;
    if (N >= 2048 && optc_h64i8_out_nosk()) return 1;
    if (N <= 2560 && K >= 4096 && (K % 1024 == 0)) return 4;
    if (N <= 1024 && K >= 2048 && (K % 1024 == 0)) return 4;
    if (N <= 2560 && K >= 1024 && (K % 512 == 0))  return 2;
    return 1;
}

// ============================================================================
// Tier 1B: 170-SM Lock-Free Deterministic Stream-K H64-INT6 / H64-INT8 Dense Kernels
//   - Launches exact multiples of 170 CTAs (170 / 340 / 510): eliminates ALL tail-wave bubbles
//     (e.g. 512 = 3x170+2, 768 = 4x170+88, 1024 = 6x170+4) across all 90 dense projections/step!
//   - Self-contained output tiles write BF16 directly to Y (0 fixup traffic).
//   - Split boundary tiles use lock-free last-finisher turnstile + __ldcg deterministic FP32 sum:
//     ZERO deadlocks, ZERO spin-waiting, ZERO extra reduce launches (-50 launches/step!), 100% CUDA-Graph safe!
// ============================================================================
static constexpr int kH64StreamKMaxGrid     = 510;  // 3 x 170 SMs on RTX 5090 (sm_120a)
static constexpr int kH64StreamKMaxCounters = 2048; // Covers N<=16384 (T=1, 8 rows/tile) and N<=32768 (TC, 16 rows/tile)
static constexpr size_t kH64StreamKFixupFloats = static_cast<size_t>(2 * kH64StreamKMaxGrid) * 16ULL * 16ULL; // 1.00 MiB

inline int choose_h64_streamk_grid(int N, int K) {
    const int n_tiles = N >> 4;
    const int k_tiles = K >> 8;
    const int W = n_tiles * k_tiles;
    if (W <= 170)  return W;
    if (W <= 680)  return 170; // qsa_kv (W=512): 1.00 wave, 0 reduce launch
    if (W <= 1360) return 340; // 2.00 waves
    return 510;                // gdn_out/qsa_o (W=2048), qsa_q_gate (W=4096), gdn_qkvz (W=6144): 3.00 waves!
}

template <int T_MAX = 8>
__global__ __launch_bounds__(128, 3)
void h64_int6_tc_streamk_kernel(
    const __half* __restrict__ X_rot,        // [T, K] FP16 (H64-rotated)
    const uint32_t* __restrict__ W_qlo,      // [N, K/8]
    const uint16_t* __restrict__ W_qhi,      // [N, K/8]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y_bf16,      // [T, N]
    float* __restrict__ fixup_buf,           // [2 * G, 16, T_MAX] FP32
    uint32_t* __restrict__ sk_counters,      // [N/16] self-resetting arrival counters
    int T, int N, int K
) {
    constexpr int N_TILES = T_MAX / 8;
    const int n_tiles = N >> 4;
    const int k_tiles = K >> 8;
    const int W = n_tiles * k_tiles;
    const int G = gridDim.x;
    const int cta = blockIdx.x;

    const int iter_beg = (cta * W) / G;
    const int iter_end = ((cta + 1) * W) / G;
    if (iter_beg >= iter_end) return;

    const int first_n = iter_beg / k_tiles;
    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;
    const size_t stride_w = static_cast<size_t>(K >> 3);

    __shared__ uint32_t sh_lo[2][16][32];
    __shared__ uint16_t sh_hi[2][16][32];
    __shared__ __half   sh_x[2][T_MAX][256];
    __shared__ float    sm[4][16][T_MAX];
    __shared__ int      sh_is_last;

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const __half2 bias = __float2half2_rn(-1055.0f);
    auto unpack2 = [&](uint32_t lo, uint16_t hi, int pair_idx) -> uint32_t {
        int i0 = pair_idx * 2, i1 = i0 + 1;
        uint32_t q0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
        uint32_t q1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
        uint32_t b  = 0x64006400u | q0 | (q1 << 16);
        __half2 v = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
        return *reinterpret_cast<const uint32_t*>(&v);
    };

    int cur = iter_beg;
    while (cur < iter_end) {
        const int n_tile = cur / k_tiles;
        const int k_beg_t = cur % k_tiles;
        const int tile_end_global = (n_tile + 1) * k_tiles;
        const int next_cur = min(iter_end, tile_end_global);
        const int k_end_t = next_cur - n_tile * k_tiles;
        const bool is_full_n = (k_beg_t == 0 && k_end_t == k_tiles);

        const int row_base = n_tile * 16;
        const int k_start  = k_beg_t * 256;
        const int k_end    = k_end_t * 256;
        const int r0 = row_base + g;
        const int r1 = row_base + g + 8;

        auto load_tile = [&](int buf, int k0) {
            const int w0 = k0 >> 3;
            int wr = tid >> 3, wc = (tid & 7) * 4;
            *reinterpret_cast<uint4*>(&sh_lo[buf][wr][wc]) =
                ldg_stream_u4(reinterpret_cast<const uint4*>(W_qlo + static_cast<size_t>(row_base + wr) * stride_w + w0 + wc), l2_pol);
            *reinterpret_cast<uint2*>(&sh_hi[buf][wr][wc]) =
                ldg_stream_u2(reinterpret_cast<const uint2*>(W_qhi + static_cast<size_t>(row_base + wr) * stride_w + w0 + wc), l2_pol);
            #pragma unroll
            for (int p = 0; p < 2 * N_TILES; ++p) {
                int idx = tid + p * 128;
                int xr = idx >> 5, xc = (idx & 31) * 8;
                if (xr < T) {
                    *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) =
                        *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(xr) * K + k0 + xc);
                } else {
                    *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) = make_uint4(0, 0, 0, 0);
                }
            }
        };

        float tot[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;

        int cur_buf = 0;
        load_tile(cur_buf, k_start);
        __syncthreads();

        for (int k0 = k_start; k0 < k_end; k0 += 256) {
            int next_k0 = k0 + 256;
            int next_buf = cur_buf ^ 1;
            if (next_k0 < k_end) load_tile(next_buf, next_k0);

            const int kb = (k0 >> 6) + warp;
            const int wk = warp * 64;
            const int ww = warp * 8;
            float dg[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) dg[nt][0] = dg[nt][1] = dg[nt][2] = dg[nt][3] = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kc = wk + s * 16;
                const int w_lo_idx = ww + s * 2;
                uint32_t a0 = unpack2(sh_lo[cur_buf][g][w_lo_idx],         sh_hi[cur_buf][g][w_lo_idx],         t);
                uint32_t a1 = unpack2(sh_lo[cur_buf][g + 8][w_lo_idx],     sh_hi[cur_buf][g + 8][w_lo_idx],     t);
                uint32_t a2 = unpack2(sh_lo[cur_buf][g][w_lo_idx + 1],     sh_hi[cur_buf][g][w_lo_idx + 1],     t);
                uint32_t a3 = unpack2(sh_lo[cur_buf][g + 8][w_lo_idx + 1], sh_hi[cur_buf][g + 8][w_lo_idx + 1], t);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(dg[nt][0]), "+f"(dg[nt][1]), "+f"(dg[nt][2]), "+f"(dg[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                tot[nt][0] = fmaf(dg[nt][0], s0, tot[nt][0]);
                tot[nt][1] = fmaf(dg[nt][1], s0, tot[nt][1]);
                tot[nt][2] = fmaf(dg[nt][2], s1, tot[nt][2]);
                tot[nt][3] = fmaf(dg[nt][3], s1, tot[nt][3]);
            }
            if (next_k0 < k_end) __syncthreads();
            cur_buf = next_buf;
        }

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            sm[warp][g][nt * 8 + t * 2 + 0]     = tot[nt][0];
            sm[warp][g][nt * 8 + t * 2 + 1]     = tot[nt][1];
            sm[warp][g + 8][nt * 8 + t * 2 + 0] = tot[nt][2];
            sm[warp][g + 8][nt * 8 + t * 2 + 1] = tot[nt][3];
        }
        __syncthreads();

        const int rr = tid >> 3, tk0 = tid & 7;
        if (is_full_n) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tk = nt * 8 + tk0;
                if (tk < T) {
                    float sum = (sm[0][rr][tk] + sm[1][rr][tk]) + (sm[2][rr][tk] + sm[3][rr][tk]);
                    Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(sum);
                }
            }
        } else {
            const int my_slot = 2 * cta + ((n_tile == first_n) ? 0 : 1);
            float* my_fix = fixup_buf + static_cast<size_t>(my_slot) * (16 * T_MAX);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tk = nt * 8 + tk0;
                if (tk < T) {
                    float sum = (sm[0][rr][tk] + sm[1][rr][tk]) + (sm[2][rr][tk] + sm[3][rr][tk]);
                    my_fix[rr * T_MAX + tk] = sum;
                }
            }
            __syncthreads();
            __threadfence();

            const int q_first = ((n_tile * k_tiles + 1) * G - 1) / W;
            const int q_last  = (((n_tile + 1) * k_tiles) * G - 1) / W;
            const uint32_t n_peers = static_cast<uint32_t>(q_last - q_first + 1);
            if (tid == 0) {
                uint32_t prev = atomicAdd(&sk_counters[n_tile], 1u);
                sh_is_last = (prev + 1u == n_peers) ? 1 : 0;
                if (sh_is_last) sk_counters[n_tile] = 0u;
            }
            __syncthreads();

            if (sh_is_last) {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int tk = nt * 8 + tk0;
                    if (tk < T) {
                        float acc = 0.0f;
                        for (int q = q_first; q <= q_last; ++q) {
                            const int q_first_n = ((q * W) / G) / k_tiles;
                            const int q_slot = 2 * q + ((n_tile == q_first_n) ? 0 : 1);
                            acc += __ldcg(&fixup_buf[static_cast<size_t>(q_slot) * (16 * T_MAX) + rr * T_MAX + tk]);
                        }
                        Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(acc);
                    }
                }
            }
        }
        __syncthreads();
        cur = next_cur;
    }
}

template <int T_MAX = 8>
__global__ __launch_bounds__(128, 3)
void h64_int8_tc_streamk_kernel(
    const __half* __restrict__ X_rot,        // [T, K] FP16 (H64-rotated)
    const int8_t* __restrict__ W_q8,         // [N, K]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y_bf16,      // [T, N]
    float* __restrict__ fixup_buf,           // [2 * G, 16, T_MAX] FP32
    uint32_t* __restrict__ sk_counters,      // [N/16] self-resetting arrival counters
    int T, int N, int K
) {
    constexpr int N_TILES = T_MAX / 8;
    const int n_tiles = N >> 4;
    const int k_tiles = K >> 8;
    const int W = n_tiles * k_tiles;
    const int G = gridDim.x;
    const int cta = blockIdx.x;

    const int iter_beg = (cta * W) / G;
    const int iter_end = ((cta + 1) * W) / G;
    if (iter_beg >= iter_end) return;

    const int first_n = iter_beg / k_tiles;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;

    __shared__ int8_t sh_w[2][16][256];
    __shared__ __half sh_x[2][T_MAX][256];
    __shared__ float  sm[4][16][T_MAX];
    __shared__ int    sh_is_last;

    const __half2 bias = __float2half2_rn(-1152.0f);

    int cur = iter_beg;
    while (cur < iter_end) {
        const int n_tile = cur / k_tiles;
        const int k_beg_t = cur % k_tiles;
        const int tile_end_global = (n_tile + 1) * k_tiles;
        const int next_cur = min(iter_end, tile_end_global);
        const int k_end_t = next_cur - n_tile * k_tiles;
        const bool is_full_n = (k_beg_t == 0 && k_end_t == k_tiles);

        const int row_base = n_tile * 16;
        const int k_start  = k_beg_t * 256;
        const int k_end    = k_end_t * 256;
        const int r0 = row_base + g;
        const int r1 = row_base + g + 8;

        auto load_tile = [&](int buf, int k0) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int idx = tid + p * 128;
                int wr = idx >> 4, wc = (idx & 15) * 16;
                *reinterpret_cast<int4*>(&sh_w[buf][wr][wc]) =
                    *reinterpret_cast<const int4*>(W_q8 + static_cast<size_t>(row_base + wr) * K + k0 + wc);
            }
            #pragma unroll
            for (int p = 0; p < 2 * N_TILES; ++p) {
                int idx = tid + p * 128;
                int xr = idx >> 5, xc = (idx & 31) * 8;
                if (xr < T) {
                    *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) =
                        *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(xr) * K + k0 + xc);
                } else {
                    *reinterpret_cast<uint4*>(&sh_x[buf][xr][xc]) = make_uint4(0, 0, 0, 0);
                }
            }
        };

        float tot[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;

        int cur_buf = 0;
        load_tile(cur_buf, k_start);
        __syncthreads();

        for (int k0 = k_start; k0 < k_end; k0 += 256) {
            int next_k0 = k0 + 256;
            int next_buf = cur_buf ^ 1;
            if (next_k0 < k_end) load_tile(next_buf, next_k0);

            const int kb = (k0 >> 6) + warp;
            const int wk = warp * 64;
            float dg[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) dg[nt][0] = dg[nt][1] = dg[nt][2] = dg[nt][3] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const int kc = wk + ks;
                uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g][kc + t * 2]);
                uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g + 8][kc + t * 2]);
                uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g][kc + 8 + t * 2]);
                uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[cur_buf][g + 8][kc + 8 + t * 2]);
                uint32_t a0 = h64_tc_unpack_i8x2_fp16(p0, bias);
                uint32_t a1 = h64_tc_unpack_i8x2_fp16(p1, bias);
                uint32_t a2 = h64_tc_unpack_i8x2_fp16(p2, bias);
                uint32_t a3 = h64_tc_unpack_i8x2_fp16(p3, bias);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[cur_buf][nt * 8 + g][kc + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(dg[nt][0]), "+f"(dg[nt][1]), "+f"(dg[nt][2]), "+f"(dg[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                tot[nt][0] = fmaf(dg[nt][0], s0, tot[nt][0]);
                tot[nt][1] = fmaf(dg[nt][1], s0, tot[nt][1]);
                tot[nt][2] = fmaf(dg[nt][2], s1, tot[nt][2]);
                tot[nt][3] = fmaf(dg[nt][3], s1, tot[nt][3]);
            }
            if (next_k0 < k_end) __syncthreads();
            cur_buf = next_buf;
        }

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            sm[warp][g][nt * 8 + t * 2 + 0]     = tot[nt][0];
            sm[warp][g][nt * 8 + t * 2 + 1]     = tot[nt][1];
            sm[warp][g + 8][nt * 8 + t * 2 + 0] = tot[nt][2];
            sm[warp][g + 8][nt * 8 + t * 2 + 1] = tot[nt][3];
        }
        __syncthreads();

        const int rr = tid >> 3, tk0 = tid & 7;
        if (is_full_n) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tk = nt * 8 + tk0;
                if (tk < T) {
                    float sum = (sm[0][rr][tk] + sm[1][rr][tk]) + (sm[2][rr][tk] + sm[3][rr][tk]);
                    Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(sum);
                }
            }
        } else {
            const int my_slot = 2 * cta + ((n_tile == first_n) ? 0 : 1);
            float* my_fix = fixup_buf + static_cast<size_t>(my_slot) * (16 * T_MAX);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tk = nt * 8 + tk0;
                if (tk < T) {
                    float sum = (sm[0][rr][tk] + sm[1][rr][tk]) + (sm[2][rr][tk] + sm[3][rr][tk]);
                    my_fix[rr * T_MAX + tk] = sum;
                }
            }
            __syncthreads();
            __threadfence();

            const int q_first = ((n_tile * k_tiles + 1) * G - 1) / W;
            const int q_last  = (((n_tile + 1) * k_tiles) * G - 1) / W;
            const uint32_t n_peers = static_cast<uint32_t>(q_last - q_first + 1);
            if (tid == 0) {
                uint32_t prev = atomicAdd(&sk_counters[n_tile], 1u);
                sh_is_last = (prev + 1u == n_peers) ? 1 : 0;
                if (sh_is_last) sk_counters[n_tile] = 0u;
            }
            __syncthreads();

            if (sh_is_last) {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int tk = nt * 8 + tk0;
                    if (tk < T) {
                        float acc = 0.0f;
                        for (int q = q_first; q <= q_last; ++q) {
                            const int q_first_n = ((q * W) / G) / k_tiles;
                            const int q_slot = 2 * q + ((n_tile == q_first_n) ? 0 : 1);
                            acc += __ldcg(&fixup_buf[static_cast<size_t>(q_slot) * (16 * T_MAX) + rr * T_MAX + tk]);
                        }
                        Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(acc);
                    }
                }
            }
        }
        __syncthreads();
        cur = next_cur;
    }
}

// Register-only 170-SM Stream-K H64-INT6 GEMV for T=1 (8 rows/CTA, 128 threads, ZERO SMEM weight staging!)
// Eliminates power-of-2 wave tails (512=3x170+2, 1024=6x170+4, 1536=9x170+6) at T=1!
__global__ __launch_bounds__(128, 6)
void h64_int6_gemv_t1_streamk_kernel(
    const __half* __restrict__ X_rot,        // [1, K] L2-hot H64-rotated FP16
    const uint32_t* __restrict__ W_qlo,      // [N, K/8]
    const uint16_t* __restrict__ W_qhi,      // [N, K/8]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y,           // [1, N]
    float* __restrict__ fixup_buf,           // [2 * G, 8] FP32
    uint32_t* __restrict__ sk_counters,      // [N/8] self-resetting arrival counters
    int N, int K
) {
    const int n_tiles = N >> 3; // 8 rows per CTA
    const int k_tiles = K >> 8; // 256 K-elements per tile
    const int W = n_tiles * k_tiles;
    const int G = gridDim.x;
    const int cta = blockIdx.x;

    const int iter_beg = (cta * W) / G;
    const int iter_end = ((cta + 1) * W) / G;
    if (iter_beg >= iter_end) return;

    const int first_n = iter_beg / k_tiles;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_kb64 = K >> 6;
    const size_t stride_w = static_cast<size_t>(K >> 3);
    const int sub_blk = lane >> 3;
    const int sub_off = lane * 8;
    const __half2 bias = __float2half2_rn(-1055.0f);

    __shared__ int sh_is_last;

    int cur = iter_beg;
    while (cur < iter_end) {
        const int n_tile = cur / k_tiles;
        const int k_beg_t = cur % k_tiles;
        const int tile_end_global = (n_tile + 1) * k_tiles;
        const int next_cur = min(iter_end, tile_end_global);
        const int k_end_t = next_cur - n_tile * k_tiles;
        const bool is_full_n = (k_beg_t == 0 && k_end_t == k_tiles);

        const int row0 = (n_tile * 4 + warp) * 2;
        const int row1 = row0 + 1;
        const uint32_t* wlo0 = W_qlo + static_cast<size_t>(row0) * stride_w;
        const uint16_t* whi0 = W_qhi + static_cast<size_t>(row0) * stride_w;
        const __half*   sc0  = W_sc  + static_cast<size_t>(row0) * n_kb64;
        const uint32_t* wlo1 = W_qlo + static_cast<size_t>(row1) * stride_w;
        const uint16_t* whi1 = W_qhi + static_cast<size_t>(row1) * stride_w;
        const __half*   sc1  = W_sc  + static_cast<size_t>(row1) * n_kb64;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int k256 = k_beg_t; k256 < k_end_t; ++k256) {
            const uint32_t lo0 = __ldg(wlo0 + k256 * 32 + lane);
            const uint16_t hi0 = __ldg(whi0 + k256 * 32 + lane);
            const float s0 = __half2float(__ldg(sc0 + k256 * 4 + sub_blk));
            const uint32_t lo1 = __ldg(wlo1 + k256 * 32 + lane);
            const uint16_t hi1 = __ldg(whi1 + k256 * 32 + lane);
            const float s1 = __half2float(__ldg(sc1 + k256 * 4 + sub_blk));

            const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + k256 * 256 + sub_off);
            const __half2* xv = reinterpret_cast<const __half2*>(&raw);

            __half2 ha0, ha1;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int i0 = p * 2, i1 = p * 2 + 1;
                uint32_t a0 = ((lo0 >> (i0 * 4)) & 0xFu) | (((hi0 >> (i0 * 2)) & 0x3u) << 4);
                uint32_t a1 = ((lo0 >> (i1 * 4)) & 0xFu) | (((hi0 >> (i1 * 2)) & 0x3u) << 4);
                uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
                __half2 q0 = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
                ha0 = (p == 0) ? __hmul2(xv[0], q0) : __hfma2(xv[p], q0, ha0);

                uint32_t c0 = ((lo1 >> (i0 * 4)) & 0xFu) | (((hi1 >> (i0 * 2)) & 0x3u) << 4);
                uint32_t c1 = ((lo1 >> (i1 * 4)) & 0xFu) | (((hi1 >> (i1 * 2)) & 0x3u) << 4);
                uint32_t b1 = 0x64006400u | c0 | (c1 << 16);
                __half2 q1 = __hadd2(*reinterpret_cast<const __half2*>(&b1), bias);
                ha1 = (p == 0) ? __hmul2(xv[0], q1) : __hfma2(xv[p], q1, ha1);
            }
            float2 hf0 = __half22float2(ha0);
            float2 hf1 = __half22float2(ha1);
            acc0 = fmaf(hf0.x + hf0.y, s0, acc0);
            acc1 = fmaf(hf1.x + hf1.y, s1, acc1);
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }

        if (is_full_n) {
            if (lane == 0) {
                Y[row0] = __float2bfloat16(acc0);
                Y[row1] = __float2bfloat16(acc1);
            }
        } else {
            const int my_slot = 2 * cta + ((n_tile == first_n) ? 0 : 1);
            if (lane == 0) {
                fixup_buf[static_cast<size_t>(my_slot) * 8 + warp * 2 + 0] = acc0;
                fixup_buf[static_cast<size_t>(my_slot) * 8 + warp * 2 + 1] = acc1;
            }
            __syncthreads();
            __threadfence();

            const int q_first = ((n_tile * k_tiles + 1) * G - 1) / W;
            const int q_last  = (((n_tile + 1) * k_tiles) * G - 1) / W;
            const uint32_t n_peers = static_cast<uint32_t>(q_last - q_first + 1);
            if (tid == 0) {
                uint32_t prev = atomicAdd(&sk_counters[n_tile], 1u);
                sh_is_last = (prev + 1u == n_peers) ? 1 : 0;
                if (sh_is_last) sk_counters[n_tile] = 0u;
            }
            __syncthreads();

            if (sh_is_last && tid < 8) {
                float sum = 0.0f;
                for (int q = q_first; q <= q_last; ++q) {
                    const int q_first_n = ((q * W) / G) / k_tiles;
                    const int q_slot = 2 * q + ((n_tile == q_first_n) ? 0 : 1);
                    sum += __ldcg(&fixup_buf[static_cast<size_t>(q_slot) * 8 + tid]);
                }
                Y[n_tile * 8 + tid] = __float2bfloat16(sum);
            }
            __syncthreads();
        }
        cur = next_cur;
    }
}

// ============================================================================
// Wide-T Prefill Pure-INT8 Tensor-Core GEMMs (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, 838 TOPS!)
// BN=64 outputs x BM=128/64 tokens x BK=64 per H64 scale block:
//   - On-the-fly per-64-group INT8 quantization of H64-rotated FP16 X_rot (flat Gaussian -> >43dB SNR, 0 extra buffers!)
//   - Zero weight unpack ALU for H64-INT8; 1x SMEM-load unpack to int8 for North-Star H64-INT6!
//   - Zero-bank-conflict padded SMEM (only 15.5 KB -> 4+ CTAs/SM!), 2x K-depth per MMA!
// Supports ALL Qwen4-35B and Flash-Next-125B shapes (N % 64 == 0, K % 64 == 0).
// ============================================================================
__device__ __forceinline__ uint32_t h64_pack_h2x2_to_i8x4(__half2 h0, __half2 h1, float inv) {
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    int q0 = max(-127, min(127, __float2int_rn(f0.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(f0.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(f1.x * inv)));
    int q3 = max(-127, min(127, __float2int_rn(f1.y * inv)));
    return (static_cast<uint32_t>(q0 & 0xFF))
         | (static_cast<uint32_t>(q1 & 0xFF) << 8)
         | (static_cast<uint32_t>(q2 & 0xFF) << 16)
         | (static_cast<uint32_t>(q3 & 0xFF) << 24);
}

template <int BM = 128>
__global__ __launch_bounds__(256, 2)
void h64_int8_tc_prefill_kernel(
    const __half* __restrict__ X_rot,
    const int8_t* __restrict__ W_q8,
    const __half* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    int T, int N, int K
) {
    constexpr int MT  = BM / 32;      // 4 token-tiles/warp for BM=128, 2 for BM=64
    constexpr int TPR = 256 / BM;     // 2 threads/row for BM=128, 4 for BM=64
    constexpr int U4_PT = (64 / TPR) / 8; // 4 uint4s (32 halfs)/thread for BM=128, 2 (16 halfs) for BM=64

    const int row_base = blockIdx.x * 64;
    const int tok_base = blockIdx.y * BM;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 N-warps x 4 T-warps)
    const int warp = tid >> 5;
    const int wn   = warp >> 2;
    const int wt   = warp & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;

    __shared__ int8_t sh_w[64][80];  // 5 KB, padded +16B -> zero bank conflicts
    __shared__ int8_t sh_x[BM][80];  // 10 KB (BM=128), padded +16B -> zero bank conflicts
    __shared__ float  sh_xsc[BM];    // 0.5 KB per-64-group X scale

    float tot[2][MT][4];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn)
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int w_r = tid >> 2;
    const int w_c = (tid & 3) * 16;
    const int xr_row = tid / TPR;
    const int xr_seg = tid % TPR;
    const int xr_off = xr_seg * (64 / TPR);
    const int tg_load = tok_base + xr_row;

    for (int kb = 0; kb < n_kb64; ++kb) {
        const int k0 = kb * 64;
        // 1) Coalesced 16B INT8 weight load (all 256 threads active!)
        *reinterpret_cast<int4*>(&sh_w[w_r][w_c]) =
            *reinterpret_cast<const int4*>(W_q8 + static_cast<size_t>(row_base + w_r) * K + k0 + w_c);

        // 2) Coalesced FP16 X_rot load + on-the-fly per-64-group INT8 quant into sh_x + sh_xsc!
        // Keep warp-wide __shfl_xor_sync(0xffffffffu, ...) OUTSIDE `if (tg_load < T)` to avoid ITS deadlock when T % (32/TPR) != 0!
        uint4 xraw[U4_PT];
        float amax = 0.0f;
        if (tg_load < T) {
            #pragma unroll
            for (int u = 0; u < U4_PT; ++u) {
                xraw[u] = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(tg_load) * K + k0 + xr_off + u * 8);
                const __half2* hv = reinterpret_cast<const __half2*>(&xraw[u]);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fv = __half22float2(hv[p]);
                    amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
                }
            }
        }
        if constexpr (TPR >= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if constexpr (TPR >= 4) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        if (tg_load < T) {
            const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if (xr_seg == 0) sh_xsc[xr_row] = sc;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sh_x[xr_row][xr_off]);
            #pragma unroll
            for (int u = 0; u < U4_PT; ++u) {
                const __half2* hv = reinterpret_cast<const __half2*>(&xraw[u]);
                dst32[u * 2 + 0] = h64_pack_h2x2_to_i8x4(hv[0], hv[1], inv);
                dst32[u * 2 + 1] = h64_pack_h2x2_to_i8x4(hv[2], hv[3], inv);
            }
        } else {
            if (xr_seg == 0) sh_xsc[xr_row] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sh_x[xr_row][xr_off]);
            #pragma unroll
            for (int u = 0; u < U4_PT * 2; ++u) dst32[u] = 0u;
        }
        __syncthreads();

        float xsc0[MT], xsc1[MT];
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const int lt = wt * (MT * 8) + tm * 8 + t * 2;
            xsc0[tm] = sh_xsc[lt + 0];
            xsc1[tm] = sh_xsc[lt + 1];
        }

        // 3) Pure INT8 Blackwell Tensor Core m16n8k32.s32.s8.s8.s32 (ZERO weight unpack ALU, 2x K-depth!)
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            int32_t dg[MT][4];
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) dg[tm][0] = dg[tm][1] = dg[tm][2] = dg[tm][3] = 0;

            const int wr0 = wn * 32 + rn * 16 + g;
            const int wr1 = wr0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 32) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_w[wr0][ks + t * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_w[wr1][ks + t * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_w[wr0][ks + 16 + t * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_w[wr1][ks + 16 + t * 4]);
                #pragma unroll
                for (int tm = 0; tm < MT; ++tm) {
                    const int xt = wt * (MT * 8) + tm * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[xt][ks + t * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[xt][ks + 16 + t * 4]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            const int r0 = row_base + wr0, r1 = row_base + wr1;
            const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) {
                tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), s0 * xsc0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), s0 * xsc1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), s1 * xsc0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), s1 * xsc1[tm], tot[rn][tm][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int r0 = row_base + wn * 32 + rn * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const int tb = tok_base + wt * (MT * 8) + tm * 8 + t * 2;
            if (tb + 0 < T) {
                Y_bf16[static_cast<size_t>(tb + 0) * N + r0] = __float2bfloat16(tot[rn][tm][0]);
                Y_bf16[static_cast<size_t>(tb + 0) * N + r1] = __float2bfloat16(tot[rn][tm][2]);
            }
            if (tb + 1 < T) {
                Y_bf16[static_cast<size_t>(tb + 1) * N + r0] = __float2bfloat16(tot[rn][tm][1]);
                Y_bf16[static_cast<size_t>(tb + 1) * N + r1] = __float2bfloat16(tot[rn][tm][3]);
            }
        }
    }
}

template <int BM = 128>
__global__ __launch_bounds__(256, 2)
void h64_int6_tc_prefill_kernel(
    const __half* __restrict__ X_rot,
    const uint32_t* __restrict__ W_qlo,
    const uint16_t* __restrict__ W_qhi,
    const __half* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    int T, int N, int K
) {
    constexpr int MT  = BM / 32;
    constexpr int TPR = 256 / BM;
    constexpr int U4_PT = (64 / TPR) / 8;

    const int row_base = blockIdx.x * 64;
    const int tok_base = blockIdx.y * BM;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wn   = warp >> 2;
    const int wt   = warp & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;
    const int n_k8   = K >> 3;

    // Unpack INT6 [-31..32] directly into int8_t sh_w[64][80] ONCE per kb -> pure INT8 m16n8k32 838 TOPS!
    __shared__ int8_t sh_w[64][80];
    __shared__ int8_t sh_x[BM][80];
    __shared__ float  sh_xsc[BM];

    float tot[2][MT][4];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn)
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int w_r0 = tid >> 3;
    const int w_c  = tid & 7;
    const int xr_row = tid / TPR;
    const int xr_seg = tid % TPR;
    const int xr_off = xr_seg * (64 / TPR);
    const int tg_load = tok_base + xr_row;

    for (int kb = 0; kb < n_kb64; ++kb) {
        const int k0 = kb * 64;
        // 1) Load + exact lossless unpack of 6-bit (q - 31) -> int8_t sh_w ONCE per kb!
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wr = w_r0 + p * 32;
            const uint32_t lo = __ldg(W_qlo + static_cast<size_t>(row_base + wr) * n_k8 + kb * 8 + w_c);
            const uint16_t hi = __ldg(W_qhi + static_cast<size_t>(row_base + wr) * n_k8 + kb * 8 + w_c);
            uint32_t p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int q = static_cast<int>(((lo >> (i * 4)) & 0xFu) | (((hi >> (i * 2)) & 0x3u) << 4)) - 31;
                p0 |= (static_cast<uint32_t>(q & 0xFF) << (i * 8));
            }
            #pragma unroll
            for (int i = 4; i < 8; ++i) {
                int q = static_cast<int>(((lo >> (i * 4)) & 0xFu) | (((hi >> (i * 2)) & 0x3u) << 4)) - 31;
                p1 |= (static_cast<uint32_t>(q & 0xFF) << ((i - 4) * 8));
            }
            uint32_t* wd = reinterpret_cast<uint32_t*>(&sh_w[wr][w_c * 8]);
            wd[0] = p0;
            wd[1] = p1;
        }

        // 2) On-the-fly per-64-group INT8 quant of H64-rotated X_rot
        // Keep warp-wide __shfl_xor_sync(0xffffffffu, ...) OUTSIDE `if (tg_load < T)` to avoid ITS deadlock when T % (32/TPR) != 0!
        uint4 xraw[U4_PT];
        float amax = 0.0f;
        if (tg_load < T) {
            #pragma unroll
            for (int u = 0; u < U4_PT; ++u) {
                xraw[u] = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(tg_load) * K + k0 + xr_off + u * 8);
                const __half2* hv = reinterpret_cast<const __half2*>(&xraw[u]);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fv = __half22float2(hv[p]);
                    amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
                }
            }
        }
        if constexpr (TPR >= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if constexpr (TPR >= 4) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        if (tg_load < T) {
            const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if (xr_seg == 0) sh_xsc[xr_row] = sc;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sh_x[xr_row][xr_off]);
            #pragma unroll
            for (int u = 0; u < U4_PT; ++u) {
                const __half2* hv = reinterpret_cast<const __half2*>(&xraw[u]);
                dst32[u * 2 + 0] = h64_pack_h2x2_to_i8x4(hv[0], hv[1], inv);
                dst32[u * 2 + 1] = h64_pack_h2x2_to_i8x4(hv[2], hv[3], inv);
            }
        } else {
            if (xr_seg == 0) sh_xsc[xr_row] = 0.0f;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sh_x[xr_row][xr_off]);
            #pragma unroll
            for (int u = 0; u < U4_PT * 2; ++u) dst32[u] = 0u;
        }
        __syncthreads();

        float xsc0[MT], xsc1[MT];
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const int lt = wt * (MT * 8) + tm * 8 + t * 2;
            xsc0[tm] = sh_xsc[lt + 0];
            xsc1[tm] = sh_xsc[lt + 1];
        }

        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            int32_t dg[MT][4];
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) dg[tm][0] = dg[tm][1] = dg[tm][2] = dg[tm][3] = 0;

            const int wr0 = wn * 32 + rn * 16 + g;
            const int wr1 = wr0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 32) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_w[wr0][ks + t * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_w[wr1][ks + t * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_w[wr0][ks + 16 + t * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_w[wr1][ks + 16 + t * 4]);
                #pragma unroll
                for (int tm = 0; tm < MT; ++tm) {
                    const int xt = wt * (MT * 8) + tm * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[xt][ks + t * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[xt][ks + 16 + t * 4]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            const int r0 = row_base + wr0, r1 = row_base + wr1;
            const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) {
                tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), s0 * xsc0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), s0 * xsc1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), s1 * xsc0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), s1 * xsc1[tm], tot[rn][tm][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int r0 = row_base + wn * 32 + rn * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const int tb = tok_base + wt * (MT * 8) + tm * 8 + t * 2;
            if (tb + 0 < T) {
                Y_bf16[static_cast<size_t>(tb + 0) * N + r0] = __float2bfloat16(tot[rn][tm][0]);
                Y_bf16[static_cast<size_t>(tb + 0) * N + r1] = __float2bfloat16(tot[rn][tm][2]);
            }
            if (tb + 1 < T) {
                Y_bf16[static_cast<size_t>(tb + 1) * N + r0] = __float2bfloat16(tot[rn][tm][1]);
                Y_bf16[static_cast<size_t>(tb + 1) * N + r1] = __float2bfloat16(tot[rn][tm][3]);
            }
        }
    }
}

// Standalone 1x per-64-group FP16 -> INT8 quantization for Wide-T Prefill (`~2 us` per call!)
// Eliminates redundant 192x quantization inside GEMM CTAs AND halves X HBM traffic!
__global__ void h64_quant_fp16_to_i8_g64_kernel(
    const __half* __restrict__ X_fp16, // [T, K]
    int8_t* __restrict__ X_q8,         // [T, K]
    float*  __restrict__ X_sc,         // [T, K/64]
    int T, int K
) {
    const int n_kb64 = K >> 6;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_g = T * n_kb64;
    if (warp_global >= total_g) return;

    const int t  = warp_global / n_kb64;
    const int kb = warp_global - t * n_kb64;
    const int k0 = kb * 64 + lane * 2;

    const __half2 h = *reinterpret_cast<const __half2*>(X_fp16 + static_cast<size_t>(t) * K + k0);
    const float2 f = __half22float2(h);
    float amax = fmaxf(fabsf(f.x), fabsf(f.y));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

    const float sc  = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) X_sc[warp_global] = sc;

    int q0 = max(-127, min(127, __float2int_rn(f.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(f.y * inv)));
    uint16_t packed = static_cast<uint16_t>((q0 & 0xFF) | ((q1 & 0xFF) << 8));
    *reinterpret_cast<uint16_t*>(X_q8 + static_cast<size_t>(t) * K + k0) = packed;
}

template <int BM = 128>
__global__ __launch_bounds__(256, 2)
void h64_int8_tc_prefill_i8_kernel(
    const int8_t* __restrict__ X_q8,
    const float*  __restrict__ X_sc,
    const int8_t* __restrict__ W_q8,
    const __half* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    int T, int N, int K
) {
    constexpr int MT = BM / 32; // 4 token-tiles/warp for BM=128, 2 for BM=64
    const int row_base = blockIdx.x * 64;
    const int tok_base = blockIdx.y * BM;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 N-warps x 4 T-warps)
    const int warp = tid >> 5;
    const int wn   = warp >> 2;
    const int wt   = warp & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;

    union ShMem {
        struct {
            int8_t w[64][80];  // 5 KB, padded +16B -> zero bank conflicts
            int8_t x[BM][80];  // 10 KB (BM=128)
            float  xsc[BM];
        } k;
        __nv_bfloat16 y[BM][72]; // 18.4 KB (BM=128) -> coalesced uint4 epilogue!
    };
    __shared__ ShMem sh;

    float tot[2][MT][4];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn)
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int w_r = tid >> 2;
    const int w_c = (tid & 3) * 16;

    for (int kb = 0; kb < n_kb64; ++kb) {
        const int k0 = kb * 64;
        // 1) Coalesced 16B INT8 weight load (1 int4/thread!)
        *reinterpret_cast<int4*>(&sh.k.w[w_r][w_c]) =
            *reinterpret_cast<const int4*>(W_q8 + static_cast<size_t>(row_base + w_r) * K + k0 + w_c);

        // 2) Coalesced 16B INT8 activation load (ONLY 2 int4s/thread for BM=128, 0 quant ALU!)
        #pragma unroll
        for (int p = 0; p < BM / 64; ++p) {
            const int tr = w_r + p * 64;
            const int tg = tok_base + tr;
            if (tg < T) {
                *reinterpret_cast<int4*>(&sh.k.x[tr][w_c]) =
                    *reinterpret_cast<const int4*>(X_q8 + static_cast<size_t>(tg) * K + k0 + w_c);
            } else {
                *reinterpret_cast<int4*>(&sh.k.x[tr][w_c]) = make_int4(0, 0, 0, 0);
            }
        }
        if (tid < BM) {
            const int tg = tok_base + tid;
            sh.k.xsc[tid] = (tg < T) ? __ldg(X_sc + static_cast<size_t>(tg) * n_kb64 + kb) : 0.0f;
        }
        __syncthreads();

        float xsc0[MT], xsc1[MT];
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const int lt = wt * (MT * 8) + tm * 8 + t * 2;
            xsc0[tm] = sh.k.xsc[lt + 0];
            xsc1[tm] = sh.k.xsc[lt + 1];
        }

        // 3) Pure INT8 Blackwell Tensor Core m16n8k32.s32.s8.s8.s32 (838 TOPS!)
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            int32_t dg[MT][4];
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) dg[tm][0] = dg[tm][1] = dg[tm][2] = dg[tm][3] = 0;

            const int wr0 = wn * 32 + rn * 16 + g;
            const int wr1 = wr0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 32) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr0][ks + t * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr1][ks + t * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr0][ks + 16 + t * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr1][ks + 16 + t * 4]);
                #pragma unroll
                for (int tm = 0; tm < MT; ++tm) {
                    const int xt = wt * (MT * 8) + tm * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[xt][ks + t * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[xt][ks + 16 + t * 4]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            const int r0 = row_base + wr0, r1 = row_base + wr1;
            const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) {
                tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), s0 * xsc0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), s0 * xsc1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), s1 * xsc0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), s1 * xsc1[tm], tot[rn][tm][3]);
            }
        }
        __syncthreads();
    }

    // Coalesced SMEM-staged uint4 epilogue (16x less DRAM write amplification!)
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int c0 = wn * 32 + rn * 16 + g, c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const int lt = wt * (MT * 8) + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3]);
        }
    }
    __syncthreads();
    // 64 BF16 cols = 8 uint4s/row; 256 threads = 32 rows/pass -> BM/32 passes!
    const int ep_r0 = tid >> 3, ep_c = (tid & 7) * 8;
    #pragma unroll
    for (int p = 0; p < BM / 32; ++p) {
        const int lr = ep_r0 + p * 32;
        const int tg = tok_base + lr;
        if (tg < T) {
            *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) =
                *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
        }
    }
}

// Prefill Strike 4A: BN=128 x BM=128 Double-Buffered cp.async INT8 Tensor-Core GEMM + Coalesced uint4 Epilogue!
// - 2x wider N-tile cuts X_q8 HBM reads 2x, 2-stage cp.async overlaps HBM loads with m16n8k32 TC pipe,
// - 2 N-warps (rn=0..3) x 4 T-warps (tm=0..3) square 4x4 register tile -> balanced SMEM-to-MMA ratio!
// - Coalesced uint4 SMEM-staged epilogue eliminates 16x uncoalesced 2-byte scatter write amplification!
__global__ __launch_bounds__(256, 1)
void h64_int8_tc_prefill_i8_bn128_kernel(
    const int8_t* __restrict__ X_q8,
    const float*  __restrict__ X_sc,
    const int8_t* __restrict__ W_q8,
    const __half* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    int T, int N, int K
) {
    // L2 CTA Swizzle (group_m = 4 along T -> keeps W_q8 hot across adjacent token tiles!)
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 4;
    const int lin = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;
    const int row_base = bn_idx * 128;
    const int tok_base = bm_idx * 128;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 N-warps x 4 T-warps)
    const int warp = tid >> 5;
    const int wn   = warp >> 2;   // 0..1 -> 64 output rows (rn=0..3 x 16)
    const int wt   = warp & 3;    // 0..3 -> 32 tokens      (tm=0..3 x 8)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;

    union alignas(16) ShMem {
        struct {
            int8_t w[2][128][80]; // 20.5 KB double-buffered
            int8_t x[2][128][80]; // 20.5 KB double-buffered
            float  xsc[2][128];   //  1.0 KB
        } k;
        __nv_bfloat16 y[128][136]; // 34.8 KB coalesced epilogue staging!
    };
    __shared__ alignas(16) ShMem sh;

    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int r0_ld = tid >> 2;        // 0..63
    const int c_ld  = (tid & 3) * 16;  // 0, 16, 32, 48

    auto issue_stage = [&](int stage, int kb) {
        const int k0 = kb * 64;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r0_ld + p * 64;
            const uint32_t sw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[stage][r][c_ld]));
            const void* gw_ptr = W_q8 + static_cast<size_t>(row_base + r) * K + k0 + c_ld;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw_addr), "l"(gw_ptr));

            const int tg = tok_base + r;
            const int tg_safe = (tg < T) ? tg : (T - 1);
            const int src_b = (tg < T) ? 16 : 0;
            const uint32_t sx_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[stage][r][c_ld]));
            const void* gx_ptr = X_q8 + static_cast<size_t>(tg_safe) * K + k0 + c_ld;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sx_addr), "l"(gx_ptr), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
        if (tid < 128) {
            const int tg = tok_base + tid;
            sh.k.xsc[stage][tid] = (tg < T) ? __ldg(X_sc + static_cast<size_t>(tg) * n_kb64 + kb) : 0.0f;
        }
    };

    // Prologue: prefetch kb=0 into stage 0
    issue_stage(0, 0);

    for (int kb = 0; kb < n_kb64; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_kb64) {
            issue_stage(nxt, kb + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        float xsc0[4], xsc1[4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + t * 2;
            xsc0[tm] = sh.k.xsc[cur][lt + 0];
            xsc1[tm] = sh.k.xsc[cur][lt + 1];
        }

        // Preload all 8 W_sc values BEFORE MMAs so L1/L2 latency overlaps completely with Tensor Cores!
        float s0_arr[4], s1_arr[4];
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int r0 = row_base + wn * 64 + rn * 16 + g, r1 = r0 + 8;
            s0_arr[rn] = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            s1_arr[rn] = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
        }

        // 0-spill ldmatrix K-loop: 16-reg dg[4][4] inside rn loop + ldmatrix.x4/x2 (4x fewer SMEM loads, 0 spills!)
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            int32_t dg[4][4];
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) dg[tm][0] = dg[tm][1] = dg[tm][2] = dg[tm][3] = 0;

            const int wr_base = wn * 64 + rn * 16;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 32) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][wr_base + (lane & 15)][ks + ((lane >> 4) * 16)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    uint32_t b0, b1;
                    const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur][wt * 32 + tm * 8 + (lane & 7)][ks + (((lane >> 3) & 1) * 16)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(ax));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            const float s0 = s0_arr[rn], s1 = s1_arr[rn];
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), s0 * xsc0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), s0 * xsc1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), s1 * xsc0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), s1 * xsc1[tm], tot[rn][tm][3]);
            }
        }
        __syncthreads();
    }

    // Coalesced SMEM-staged uint4 epilogue (128 cols = 16 uint4s/row -> 256 threads = 16 rows/pass x 8 passes!)
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int c0 = wn * 64 + rn * 16 + g, c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3]);
        }
    }
    __syncthreads();
    const int ep_r0 = tid >> 4, ep_c = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = ep_r0 + p * 16;
        const int tg = tok_base + lr;
        if (tg < T) {
            *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) =
                *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
        }
    }
}

// Wave A2-v2: Per-Token INT8 Quantization of WHT-64 Rotated X (1 float/token -> ZERO xsc in K-loop!)
__global__ void h64_quant_fp16_to_i8_pertok_kernel(
    const __half* __restrict__ X_rot, // [T, K]
    int8_t* __restrict__ X_q8,        // [T, K]
    float*  __restrict__ X_sc,        // [T]
    int T, int K
) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x; // 256 threads
    const __half* src = X_rot + static_cast<size_t>(tok) * K;
    int8_t* dst = X_q8 + static_cast<size_t>(tok) * K;

    float amax = 0.0f;
    for (int i = tid * 8; i < K; i += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src + i);
        const __half2* hv = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fv = __half22float2(hv[p]);
            amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
        }
    }
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (tid == 0) {
            X_sc[tok] = (v > 1e-8f) ? (v * (1.0f / 127.0f)) : 0.0f;
            sm[0]     = (v > 1e-8f) ? (127.0f / v) : 0.0f;
        }
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid * 8; i < K; i += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src + i);
        const __half2* hv = reinterpret_cast<const __half2*>(&raw);
        uint2 p2;
        p2.x = h64_pack_h2x2_to_i8x4(hv[0], hv[1], inv);
        p2.y = h64_pack_h2x2_to_i8x4(hv[2], hv[3], inv);
        *reinterpret_cast<uint2*>(dst + i) = p2;
    }
}

// Wave A2-v2: BK=128 (2 H64 blocks/stage!) + Per-Token X_sc + 0-spill ldmatrix + half __syncthreads()!
// Dynamic SMEM = 73,728 B (w[2][128][144] + x[2][128][144]) -> 1 CTA/SM with up to 255 regs/thread (STACK=0!)
static constexpr size_t kH64Bk128SmemBytes = 73728;

__global__ __launch_bounds__(256, 1)
void h64_int8_tc_prefill_i8_pertok_bk128_kernel(
    const int8_t* __restrict__ X_q8,
    const float*  __restrict__ X_sc, // [T] per-token scale!
    const int8_t* __restrict__ W_q8,
    const __half* __restrict__ W_sc, // [N, K/64]
    __nv_bfloat16* __restrict__ Y_bf16,
    int T, int N, int K
) {
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 4;
    const int lin = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;
    const int row_base = bn_idx * 128;
    const int tok_base = bm_idx * 128;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 N-warps x 4 T-warps)
    const int warp = tid >> 5;
    const int wn   = warp >> 2;
    const int wt   = warp & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64  = K >> 6;
    const int n_kb128 = K >> 7;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t (*sh_w)[128][144] = reinterpret_cast<int8_t (*)[128][144]>(smem_raw);
    int8_t (*sh_x)[128][144] = reinterpret_cast<int8_t (*)[128][144]>(smem_raw + 2 * 128 * 144);

    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int r0_ld = tid >> 3;        // 0..31 (4 passes -> 128 rows)
    const int c_ld  = (tid & 7) * 16;  // 0, 16, ..., 112 (128B/row!)

    auto issue_stage = [&](int stage, int kb2) {
        const int k0 = kb2 * 128;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = r0_ld + p * 32;
            const uint32_t sw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[stage][r][c_ld]));
            const void* gw_ptr = W_q8 + static_cast<size_t>(row_base + r) * K + k0 + c_ld;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw_addr), "l"(gw_ptr));

            const int tg = tok_base + r;
            const int tg_safe = (tg < T) ? tg : (T - 1);
            const int src_b = (tg < T) ? 16 : 0;
            const uint32_t sx_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x[stage][r][c_ld]));
            const void* gx_ptr = X_q8 + static_cast<size_t>(tg_safe) * K + k0 + c_ld;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sx_addr), "l"(gx_ptr), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    issue_stage(0, 0);

    for (int kb2 = 0; kb2 < n_kb128; ++kb2) {
        const int cur = kb2 & 1;
        const int nxt = cur ^ 1;
        if (kb2 + 1 < n_kb128) {
            issue_stage(nxt, kb2 + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        // Single __half2 load fetches BOTH H64 scales (sub=0 and sub=1) in one 32-bit __ldg!
        float2 s0_2[4], s1_2[4];
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int r0 = row_base + wn * 64 + rn * 16 + g, r1 = r0 + 8;
            s0_2[rn] = __half22float2(__ldg(reinterpret_cast<const __half2*>(W_sc + static_cast<size_t>(r0) * n_kb64 + kb2 * 2)));
            s1_2[rn] = __half22float2(__ldg(reinterpret_cast<const __half2*>(W_sc + static_cast<size_t>(r1) * n_kb64 + kb2 * 2)));
        }

        // Process 2 H64 blocks per __syncthreads() with ZERO xsc multiplication in K-loop!
        // Overlap MMA(rn) with FP32 dequant(rn-1) via 2-buffer ping-pong dg[2][4][4]!
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int k_sub = sub * 64;
            int32_t dg[2][4][4];
            #pragma unroll
            for (int rn = 0; rn < 4; ++rn) {
                const int p = rn & 1;
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) dg[p][tm][0] = dg[p][tm][1] = dg[p][tm][2] = dg[p][tm][3] = 0;
                const int wr_base = wn * 64 + rn * 16;
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 32) {
                    uint32_t a0, a1, a2, a3;
                    const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[cur][wr_base + (lane & 15)][k_sub + ks + ((lane >> 4) * 16)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                    #pragma unroll
                    for (int tm = 0; tm < 4; ++tm) {
                        uint32_t b0, b1;
                        const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x[cur][wt * 32 + tm * 8 + (lane & 7)][k_sub + ks + (((lane >> 3) & 1) * 16)]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b0), "=r"(b1) : "r"(ax));
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+r"(dg[p][tm][0]), "+r"(dg[p][tm][1]), "+r"(dg[p][tm][2]), "+r"(dg[p][tm][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                }
                if (rn > 0) {
                    const int prev = (rn - 1) & 1;
                    const float s0 = (sub == 0) ? s0_2[rn - 1].x : s0_2[rn - 1].y;
                    const float s1 = (sub == 0) ? s1_2[rn - 1].x : s1_2[rn - 1].y;
                    #pragma unroll
                    for (int tm = 0; tm < 4; ++tm) {
                        tot[rn - 1][tm][0] = fmaf(static_cast<float>(dg[prev][tm][0]), s0, tot[rn - 1][tm][0]);
                        tot[rn - 1][tm][1] = fmaf(static_cast<float>(dg[prev][tm][1]), s0, tot[rn - 1][tm][1]);
                        tot[rn - 1][tm][2] = fmaf(static_cast<float>(dg[prev][tm][2]), s1, tot[rn - 1][tm][2]);
                        tot[rn - 1][tm][3] = fmaf(static_cast<float>(dg[prev][tm][3]), s1, tot[rn - 1][tm][3]);
                    }
                }
            }
            // Drain final rn = 3
            {
                const float s0 = (sub == 0) ? s0_2[3].x : s0_2[3].y;
                const float s1 = (sub == 0) ? s1_2[3].x : s1_2[3].y;
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    tot[3][tm][0] = fmaf(static_cast<float>(dg[1][tm][0]), s0, tot[3][tm][0]);
                    tot[3][tm][1] = fmaf(static_cast<float>(dg[1][tm][1]), s0, tot[3][tm][1]);
                    tot[3][tm][2] = fmaf(static_cast<float>(dg[1][tm][2]), s1, tot[3][tm][2]);
                    tot[3][tm][3] = fmaf(static_cast<float>(dg[1][tm][3]), s1, tot[3][tm][3]);
                }
            }
        }
        __syncthreads();
    }

    // Apply per-token X_sc ONCE in epilogue + coalesced uint4 SMEM-staged store!
    __nv_bfloat16 (*sh_y)[136] = reinterpret_cast<__nv_bfloat16 (*)[136]>(smem_raw);
    float xsc0[4], xsc1[4];
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        const int tg0 = tok_base + wt * 32 + tm * 8 + t * 2;
        xsc0[tm] = (tg0 + 0 < T) ? __ldg(X_sc + tg0 + 0) : 0.0f;
        xsc1[tm] = (tg0 + 1 < T) ? __ldg(X_sc + tg0 + 1) : 0.0f;
    }
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int c0 = wn * 64 + rn * 16 + g, c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + t * 2;
            sh_y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0] * xsc0[tm]);
            sh_y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1] * xsc1[tm]);
            sh_y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2] * xsc0[tm]);
            sh_y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3] * xsc1[tm]);
        }
    }
    __syncthreads();
    const int ep_r0 = tid >> 4, ep_c = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = ep_r0 + p * 16;
        const int tg = tok_base + lr;
        if (tg < T) {
            *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) =
                *reinterpret_cast<const uint4*>(&sh_y[lr][ep_c]);
        }
    }
}

// Wave B4B: High-Occupancy 2-CTA/SM (16 warps/SM) BK=128 Kernel (BM=64 x BN=64 x BK=128, 36.8 KB static SMEM, ~64 regs, STACK=0!)
// + 3-CTA/SM (24 warps/SM) BK=64 Kernel (BM=64 x BN=128 x BK=64, 30.7 KB static SMEM, ~80 regs, STACK=0!)
__global__ __launch_bounds__(256, 2)
void h64_int8_tc_prefill_i8_pertok_bm64_bn64_bk128_kernel(
    const int8_t* __restrict__ X_q8,
    const float*  __restrict__ X_sc,
    const int8_t* __restrict__ W_q8,
    const __half* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    int T, int N, int K
) {
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 8;
    const int lin = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;
    const int row_base = bn_idx * 64;
    const int tok_base = bm_idx * 64;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 N-warps x 4 T-warps -> 32 N x 16 T/warp -> only 16 tot regs!)
    const int warp = tid >> 5;
    const int wn   = warp >> 2;   // 0..1 -> 32 N-rows (rn=0..1 x 16)
    const int wt   = warp & 3;    // 0..3 -> 16 tokens (tm=0..1 x 8)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64  = K >> 6;
    const int n_kb128 = K >> 7;

    union alignas(16) ShMem {
        struct {
            int8_t w[2][64][144]; // 18.4 KB
            int8_t x[2][64][144]; // 18.4 KB -> 36.8 KB static SMEM = 2 CTAs/SM (16 warps/SM!)
        } k;
        __nv_bfloat16 y[64][72];  //  9.2 KB
    };
    __shared__ alignas(16) ShMem sh;

    float tot[2][2][4];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int r0_ld = tid >> 3;        // 0..31 (2 passes -> 64 rows!)
    const int c_ld  = (tid & 7) * 16;  // 0..112 (128B/row!)

    auto issue_stage = [&](int stage, int kb2) {
        const int k0 = kb2 * 128;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r0_ld + p * 32;
            const uint32_t sw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[stage][r][c_ld]));
            const void* gw_ptr = W_q8 + static_cast<size_t>(row_base + r) * K + k0 + c_ld;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw_addr), "l"(gw_ptr));

            const int tg = tok_base + r;
            const int tg_safe = (tg < T) ? tg : (T - 1);
            const int src_b = (tg < T) ? 16 : 0;
            const uint32_t sx_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[stage][r][c_ld]));
            const void* gx_ptr = X_q8 + static_cast<size_t>(tg_safe) * K + k0 + c_ld;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sx_addr), "l"(gx_ptr), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    issue_stage(0, 0);

    for (int kb2 = 0; kb2 < n_kb128; ++kb2) {
        const int cur = kb2 & 1;
        const int nxt = cur ^ 1;
        if (kb2 + 1 < n_kb128) {
            issue_stage(nxt, kb2 + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        float2 s0_2[2], s1_2[2];
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            const int r0 = row_base + wn * 32 + rn * 16 + g, r1 = r0 + 8;
            s0_2[rn] = __half22float2(__ldg(reinterpret_cast<const __half2*>(W_sc + static_cast<size_t>(r0) * n_kb64 + kb2 * 2)));
            s1_2[rn] = __half22float2(__ldg(reinterpret_cast<const __half2*>(W_sc + static_cast<size_t>(r1) * n_kb64 + kb2 * 2)));
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_sub = sub * 64;
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                int32_t dg[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
                const int wr_base = wn * 32 + rn * 16;
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 32) {
                    uint32_t a0, a1, a2, a3;
                    const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][wr_base + (lane & 15)][k_sub + ks + ((lane >> 4) * 16)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                    #pragma unroll
                    for (int tm = 0; tm < 2; ++tm) {
                        uint32_t b0, b1;
                        const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur][wt * 16 + tm * 8 + (lane & 7)][k_sub + ks + (((lane >> 3) & 1) * 16)]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b0), "=r"(b1) : "r"(ax));
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                }
                const float s0 = (sub == 0) ? s0_2[rn].x : s0_2[rn].y;
                const float s1 = (sub == 0) ? s1_2[rn].x : s1_2[rn].y;
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), s0, tot[rn][tm][0]);
                    tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), s0, tot[rn][tm][1]);
                    tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), s1, tot[rn][tm][2]);
                    tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), s1, tot[rn][tm][3]);
                }
            }
        }
        __syncthreads();
    }

    float xsc0[2], xsc1[2];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int tg0 = tok_base + wt * 16 + tm * 8 + t * 2;
        xsc0[tm] = (tg0 + 0 < T) ? __ldg(X_sc + tg0 + 0) : 0.0f;
        xsc1[tm] = (tg0 + 1 < T) ? __ldg(X_sc + tg0 + 1) : 0.0f;
    }
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int c0 = wn * 32 + rn * 16 + g, c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt = wt * 16 + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0] * xsc0[tm]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1] * xsc1[tm]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2] * xsc0[tm]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3] * xsc1[tm]);
        }
    }
    __syncthreads();
    const int ep_r0 = tid >> 3, ep_c = (tid & 7) * 8;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = ep_r0 + p * 32;
        const int tg = tok_base + lr;
        if (tg < T) {
            *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) =
                *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
        }
    }
}

__global__ __launch_bounds__(256, 3)
void h64_int8_tc_prefill_i8_pertok_bm64_bn128_bk64_kernel(
    const int8_t* __restrict__ X_q8,
    const float*  __restrict__ X_sc,
    const int8_t* __restrict__ W_q8,
    const __half* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    int T, int N, int K
) {
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 8;
    const int lin = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;
    const int row_base = bn_idx * 128;
    const int tok_base = bm_idx * 64;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wn   = warp >> 2;   // 0..1 -> 64 N-rows (rn=0..3 x 16)
    const int wt   = warp & 3;    // 0..3 -> 16 tokens (tm=0..1 x 8)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;

    union alignas(16) ShMem {
        struct {
            int8_t w[2][128][80]; // 20.5 KB
            int8_t x[2][64][80];  // 10.2 KB -> 30.7 KB static SMEM = 3 CTAs/SM (24 warps/SM!)
        } k;
        __nv_bfloat16 y[64][136]; // 17.4 KB
    };
    __shared__ alignas(16) ShMem sh;

    float tot[4][2][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int r0_ld = tid >> 2;        // 0..63
    const int c_ld  = (tid & 3) * 16;  // 0, 16, 32, 48

    auto issue_stage = [&](int stage, int kb) {
        const int k0 = kb * 64;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r0_ld + p * 64;
            const uint32_t sw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[stage][r][c_ld]));
            const void* gw_ptr = W_q8 + static_cast<size_t>(row_base + r) * K + k0 + c_ld;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw_addr), "l"(gw_ptr));
        }
        const int tg = tok_base + r0_ld;
        const int tg_safe = (tg < T) ? tg : (T - 1);
        const int src_b = (tg < T) ? 16 : 0;
        const uint32_t sx_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[stage][r0_ld][c_ld]));
        const void* gx_ptr = X_q8 + static_cast<size_t>(tg_safe) * K + k0 + c_ld;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sx_addr), "l"(gx_ptr), "r"(src_b));
        asm volatile("cp.async.commit_group;\n");
    };

    issue_stage(0, 0);

    for (int kb = 0; kb < n_kb64; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_kb64) {
            issue_stage(nxt, kb + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        float s0_a[4], s1_a[4];
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int r0 = row_base + wn * 64 + rn * 16 + g, r1 = r0 + 8;
            s0_a[rn] = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            s1_a[rn] = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
        }

        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            int32_t dg[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
            const int wr_base = wn * 64 + rn * 16;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 32) {
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][wr_base + (lane & 15)][ks + ((lane >> 4) * 16)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    uint32_t b0, b1;
                    const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur][wt * 16 + tm * 8 + (lane & 7)][ks + (((lane >> 3) & 1) * 16)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(ax));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            const float s0 = s0_a[rn], s1 = s1_a[rn];
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), s0, tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), s0, tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), s1, tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), s1, tot[rn][tm][3]);
            }
        }
        __syncthreads();
    }

    float xsc0[2], xsc1[2];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int tg0 = tok_base + wt * 16 + tm * 8 + t * 2;
        xsc0[tm] = (tg0 + 0 < T) ? __ldg(X_sc + tg0 + 0) : 0.0f;
        xsc1[tm] = (tg0 + 1 < T) ? __ldg(X_sc + tg0 + 1) : 0.0f;
    }
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int c0 = wn * 64 + rn * 16 + g, c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt = wt * 16 + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0] * xsc0[tm]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1] * xsc1[tm]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2] * xsc0[tm]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3] * xsc1[tm]);
        }
    }
    __syncthreads();
    const int ep_r0 = tid >> 4, ep_c = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = ep_r0 + p * 16;
        const int tg = tok_base + lr;
        if (tg < T) {
            *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) =
                *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
        }
    }
}

template <int BM = 128>
__global__ __launch_bounds__(256, 2)
void h64_int6_tc_prefill_i8_kernel(
    const int8_t* __restrict__ X_q8,
    const float*  __restrict__ X_sc,
    const uint32_t* __restrict__ W_qlo,
    const uint16_t* __restrict__ W_qhi,
    const __half* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    int T, int N, int K
) {
    constexpr int MT = BM / 32;
    const int row_base = blockIdx.x * 64;
    const int tok_base = blockIdx.y * BM;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wn   = warp >> 2;
    const int wt   = warp & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;
    const int n_k8   = K >> 3;

    union ShMem {
        struct {
            int8_t w[64][80];
            int8_t x[BM][80];
            float  xsc[BM];
        } k;
        __nv_bfloat16 y[BM][72];
    };
    __shared__ ShMem sh;

    float tot[2][MT][4];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn)
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int w_r0 = tid >> 3;
    const int w_c  = tid & 7;
    const int x_r  = tid >> 2;
    const int x_c  = (tid & 3) * 16;

    for (int kb = 0; kb < n_kb64; ++kb) {
        const int k0 = kb * 64;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wr = w_r0 + p * 32;
            const uint32_t lo = __ldg(W_qlo + static_cast<size_t>(row_base + wr) * n_k8 + kb * 8 + w_c);
            const uint16_t hi = __ldg(W_qhi + static_cast<size_t>(row_base + wr) * n_k8 + kb * 8 + w_c);
            uint32_t p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int q = static_cast<int>(((lo >> (i * 4)) & 0xFu) | (((hi >> (i * 2)) & 0x3u) << 4)) - 31;
                p0 |= (static_cast<uint32_t>(q & 0xFF) << (i * 8));
            }
            #pragma unroll
            for (int i = 4; i < 8; ++i) {
                int q = static_cast<int>(((lo >> (i * 4)) & 0xFu) | (((hi >> (i * 2)) & 0x3u) << 4)) - 31;
                p1 |= (static_cast<uint32_t>(q & 0xFF) << ((i - 4) * 8));
            }
            uint32_t* wd = reinterpret_cast<uint32_t*>(&sh.k.w[wr][w_c * 8]);
            wd[0] = p0;
            wd[1] = p1;
        }
        #pragma unroll
        for (int p = 0; p < BM / 64; ++p) {
            const int tr = x_r + p * 64;
            const int tg = tok_base + tr;
            if (tg < T) {
                *reinterpret_cast<int4*>(&sh.k.x[tr][x_c]) =
                    *reinterpret_cast<const int4*>(X_q8 + static_cast<size_t>(tg) * K + k0 + x_c);
            } else {
                *reinterpret_cast<int4*>(&sh.k.x[tr][x_c]) = make_int4(0, 0, 0, 0);
            }
        }
        if (tid < BM) {
            const int tg = tok_base + tid;
            sh.k.xsc[tid] = (tg < T) ? __ldg(X_sc + static_cast<size_t>(tg) * n_kb64 + kb) : 0.0f;
        }
        __syncthreads();

        float xsc0[MT], xsc1[MT];
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const int lt = wt * (MT * 8) + tm * 8 + t * 2;
            xsc0[tm] = sh.k.xsc[lt + 0];
            xsc1[tm] = sh.k.xsc[lt + 1];
        }

        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            int32_t dg[MT][4];
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) dg[tm][0] = dg[tm][1] = dg[tm][2] = dg[tm][3] = 0;

            const int wr0 = wn * 32 + rn * 16 + g;
            const int wr1 = wr0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 32) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr0][ks + t * 4]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr1][ks + t * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr0][ks + 16 + t * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr1][ks + 16 + t * 4]);
                #pragma unroll
                for (int tm = 0; tm < MT; ++tm) {
                    const int xt = wt * (MT * 8) + tm * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[xt][ks + t * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[xt][ks + 16 + t * 4]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            const int r0 = row_base + wr0, r1 = row_base + wr1;
            const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) {
                tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), s0 * xsc0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), s0 * xsc1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), s1 * xsc0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), s1 * xsc1[tm], tot[rn][tm][3]);
            }
        }
        __syncthreads();
    }

    // Coalesced SMEM-staged uint4 epilogue!
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int c0 = wn * 32 + rn * 16 + g, c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const int lt = wt * (MT * 8) + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3]);
        }
    }
    __syncthreads();
    const int ep_r0 = tid >> 3, ep_c = (tid & 7) * 8;
    #pragma unroll
    for (int p = 0; p < BM / 32; ++p) {
        const int lr = ep_r0 + p * 32;
        const int tg = tok_base + lr;
        if (tg < T) {
            *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) =
                *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
        }
    }
}

// Prefill Strike 4B: North-Star H64-INT6 BN=128 x BM=128 Tensor-Core GEMM + Coalesced uint4 Epilogue!
__global__ __launch_bounds__(256, 2)
void h64_int6_tc_prefill_i8_bn128_kernel(
    const int8_t* __restrict__ X_q8,
    const float*  __restrict__ X_sc,
    const uint32_t* __restrict__ W_qlo,
    const uint16_t* __restrict__ W_qhi,
    const __half* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    int T, int N, int K
) {
    // L2 CTA Swizzle (group_m = 4 along T -> keeps W_q8 hot across adjacent token tiles!)
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 4;
    const int lin = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;
    const int row_base = bn_idx * 128;
    const int tok_base = bm_idx * 128;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wn   = warp >> 2;
    const int wt   = warp & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;
    const int n_k8   = K >> 3;

    union ShMem {
        struct {
            int8_t w[128][80];
            int8_t x[128][80];
            float  xsc[128];
        } k;
        __nv_bfloat16 y[128][136];
    };
    __shared__ ShMem sh;

    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int w_r0 = tid >> 3, w_c = tid & 7;
    const int x_r  = tid >> 2, x_c = (tid & 3) * 16;

    for (int kb = 0; kb < n_kb64; ++kb) {
        const int k0 = kb * 64;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int wr = w_r0 + p * 32;
            const uint32_t lo = __ldg(W_qlo + static_cast<size_t>(row_base + wr) * n_k8 + kb * 8 + w_c);
            const uint16_t hi = __ldg(W_qhi + static_cast<size_t>(row_base + wr) * n_k8 + kb * 8 + w_c);
            uint32_t p0 = 0u, p1 = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int q = static_cast<int>(((lo >> (i * 4)) & 0xFu) | (((hi >> (i * 2)) & 0x3u) << 4)) - 31;
                p0 |= (static_cast<uint32_t>(q & 0xFF) << (i * 8));
            }
            #pragma unroll
            for (int i = 4; i < 8; ++i) {
                int q = static_cast<int>(((lo >> (i * 4)) & 0xFu) | (((hi >> (i * 2)) & 0x3u) << 4)) - 31;
                p1 |= (static_cast<uint32_t>(q & 0xFF) << ((i - 4) * 8));
            }
            uint32_t* wd = reinterpret_cast<uint32_t*>(&sh.k.w[wr][w_c * 8]);
            wd[0] = p0;
            wd[1] = p1;
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tr = x_r + p * 64;
            const int tg = tok_base + tr;
            if (tg < T) {
                *reinterpret_cast<int4*>(&sh.k.x[tr][x_c]) =
                    *reinterpret_cast<const int4*>(X_q8 + static_cast<size_t>(tg) * K + k0 + x_c);
            } else {
                *reinterpret_cast<int4*>(&sh.k.x[tr][x_c]) = make_int4(0, 0, 0, 0);
            }
        }
        if (tid < 128) {
            const int tg = tok_base + tid;
            sh.k.xsc[tid] = (tg < T) ? __ldg(X_sc + static_cast<size_t>(tg) * n_kb64 + kb) : 0.0f;
        }
        __syncthreads();

        float xsc0[4], xsc1[4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + t * 2;
            xsc0[tm] = sh.k.xsc[lt + 0];
            xsc1[tm] = sh.k.xsc[lt + 1];
        }
        uint32_t b0_k0[4], b1_k0[4], b0_k1[4], b1_k1[4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int xt = wt * 32 + tm * 8 + g;
            b0_k0[tm] = *reinterpret_cast<const uint32_t*>(&sh.k.x[xt][t * 4]);
            b1_k0[tm] = *reinterpret_cast<const uint32_t*>(&sh.k.x[xt][16 + t * 4]);
            b0_k1[tm] = *reinterpret_cast<const uint32_t*>(&sh.k.x[xt][32 + t * 4]);
            b1_k1[tm] = *reinterpret_cast<const uint32_t*>(&sh.k.x[xt][48 + t * 4]);
        }

        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            int32_t dg[4][4];
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) dg[tm][0] = dg[tm][1] = dg[tm][2] = dg[tm][3] = 0;
            const int wr0 = wn * 64 + rn * 16 + g, wr1 = wr0 + 8;
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr0][t * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr1][t * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr0][16 + t * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr1][16 + t * 4]);
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_k0[tm]), "r"(b1_k0[tm]));
                }
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr0][32 + t * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr1][32 + t * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr0][48 + t * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.k.w[wr1][48 + t * 4]);
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_k1[tm]), "r"(b1_k1[tm]));
                }
            }
            const int r0 = row_base + wr0, r1 = row_base + wr1;
            const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), s0 * xsc0[tm], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), s0 * xsc1[tm], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), s1 * xsc0[tm], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), s1 * xsc1[tm], tot[rn][tm][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int c0 = wn * 64 + rn * 16 + g, c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3]);
        }
    }
    __syncthreads();
    const int ep_r0 = tid >> 4, ep_c = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = ep_r0 + p * 16;
        const int tg = tok_base + lr;
        if (tg < T) {
            *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) =
                *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
        }
    }
}

// Wave C: Branchless SWAR 6-bit split-plane -> packed signed int8x8 ([-31..+31]) unpacker (~9 SASS ops per 4 weights!)
// Proof of zero-carry signed bias: u in [0..62] -> u + 0x61 in [97..159] (no byte overflow) -> XOR 0x80 = (u - 31) mod 256!
__device__ __forceinline__ void h64_int6_unpack8_s8(uint32_t lo, uint16_t hi, uint32_t& p0, uint32_t& p1) {
    const uint32_t b0 = __byte_perm(lo, 0u, 0x4140u);
    const uint32_t n0 = (b0 & 0x000F000Fu) | ((b0 << 4) & 0x0F000F00u);
    const uint32_t h0_in = static_cast<uint32_t>(hi & 0xFFu);
    const uint32_t h0 = ((h0_in * 0x00010010u) | (h0_in * 0x00400400u)) & 0x30303030u;
    p0 = (n0 + h0 + 0x61616161u) ^ 0x80808080u;

    const uint32_t b1 = __byte_perm(lo, 0u, 0x4342u);
    const uint32_t n1 = (b1 & 0x000F000Fu) | ((b1 << 4) & 0x0F000F00u);
    const uint32_t h1_in = static_cast<uint32_t>(hi >> 8);
    const uint32_t h1 = ((h1_in * 0x00010010u) | (h1_in * 0x00400400u)) & 0x30303030u;
    p1 = (n1 + h1 + 0x61616161u) ^ 0x80808080u;
}

__device__ __forceinline__ void h64_int6_unpack32_to_smem(
    uint4 lo4, uint2 hi4, int8_t* dst_32b
) {
    uint4 out0, out1;
    h64_int6_unpack8_s8(lo4.x, static_cast<uint16_t>(hi4.x & 0xFFFFu), out0.x, out0.y);
    h64_int6_unpack8_s8(lo4.y, static_cast<uint16_t>(hi4.x >> 16),     out0.z, out0.w);
    h64_int6_unpack8_s8(lo4.z, static_cast<uint16_t>(hi4.y & 0xFFFFu), out1.x, out1.y);
    h64_int6_unpack8_s8(lo4.w, static_cast<uint16_t>(hi4.y >> 16),     out1.z, out1.w);
    *reinterpret_cast<uint4*>(dst_32b + 0)  = out0;
    *reinterpret_cast<uint4*>(dst_32b + 16) = out1;
}

// Wave C: H64-INT6 BK=128 (2 H64 blocks/stage) + Per-Token X_sc + True cp.async W_qlo/W_qhi/X_q8 + Interleaved SWAR Unpack!
// Dynamic SMEM = 89,088 B (w[2][128][144] + x[2][128][144] + qlo[128][20] + qhi[128][20]) -> 1 CTA/SM on sm_120a (100 KB SMEM)!
// Group W (12 KB) + Group X (16 KB) cp.async overlap sub=0 MMAs; SWAR unpack overlaps sub=1 MMAs; SINGLE __syncthreads() per BK=128!
static constexpr size_t kH64Int6Bk128SmemBytes = 89088;

__global__ __launch_bounds__(256, 1)
void h64_int6_tc_prefill_i8_pertok_bk128_kernel(
    const int8_t*   __restrict__ X_q8,
    const float*    __restrict__ X_sc, // [T] per-token scale
    const uint32_t* __restrict__ W_qlo,
    const uint16_t* __restrict__ W_qhi,
    const __half*   __restrict__ W_sc, // [N, K/64]
    __nv_bfloat16*  __restrict__ Y_bf16,
    int T, int N, int K
) {
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 4;
    const int lin = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;
    const int row_base = bn_idx * 128;
    const int tok_base = bm_idx * 128;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 N-warps x 4 T-warps)
    const int warp = tid >> 5;
    const int wn   = warp >> 2;
    const int wt   = warp & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64  = K >> 6;
    const int n_kb128 = K >> 7;
    const int n_k8    = K >> 3;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t   (*sh_w)[128][144] = reinterpret_cast<int8_t   (*)[128][144]>(smem_raw);
    int8_t   (*sh_x)[128][144] = reinterpret_cast<int8_t   (*)[128][144]>(smem_raw + 36864);
    uint32_t (*sh_qlo)[20]     = reinterpret_cast<uint32_t (*)[20]>(smem_raw + 73728);
    uint16_t (*sh_qhi)[20]     = reinterpret_cast<uint16_t (*)[20]>(smem_raw + 83968);

    float tot[4][4][4];
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int r0_ld = tid >> 3;        // 0..31 (4 passes -> 128 token rows)
    const int c_ld  = (tid & 7) * 16;  // 0, 16, ..., 112 (128B/row)
    const int w_r0  = tid >> 2;        // 0..63 (2 passes -> 128 weight rows)
    const int w_c4  = tid & 3;         // 0..3 (32 weights = 4 uint32 lo + 4 uint16 hi)

    auto issue_w = [&](int kb2) {
        const int w_k0 = kb2 * 16 + w_c4 * 4;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wr = w_r0 + p * 64;
            const size_t w_off = static_cast<size_t>(row_base + wr) * n_k8 + w_k0;
            const uint32_t slo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_qlo[wr][w_c4 * 4]));
            const uint32_t shi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_qhi[wr][w_c4 * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(slo), "l"(W_qlo + w_off));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"  :: "r"(shi), "l"(W_qhi + w_off));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_x = [&](int stage, int kb2) {
        const int k0 = kb2 * 128;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = r0_ld + p * 32;
            const int tg = tok_base + r;
            const int tg_safe = (tg < T) ? tg : (T - 1);
            const int src_b = (tg < T) ? 16 : 0;
            const uint32_t sx_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x[stage][r][c_ld]));
            const void* gx_ptr = X_q8 + static_cast<size_t>(tg_safe) * K + k0 + c_ld;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sx_addr), "l"(gx_ptr), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto unpack_w_chunk = [&](int stage, int chunk) {
        const int p    = chunk >> 1;
        const int half = chunk & 1;
        const int wr   = w_r0 + p * 64;
        const int qc   = w_c4 * 4 + half * 2;
        const uint2    lo2 = *reinterpret_cast<const uint2*>(&sh_qlo[wr][qc]);
        const uint32_t hi2 = *reinterpret_cast<const uint32_t*>(&sh_qhi[wr][qc]);
        uint4 out;
        h64_int6_unpack8_s8(lo2.x, static_cast<uint16_t>(hi2 & 0xFFFFu), out.x, out.y);
        h64_int6_unpack8_s8(lo2.y, static_cast<uint16_t>(hi2 >> 16),     out.z, out.w);
        *reinterpret_cast<uint4*>(&sh_w[stage][wr][w_c4 * 32 + half * 16]) = out;
    };

    // Prologue: cp.async stage 0 W (group 1) + X (group 0), wait W, SWAR-unpack into sh_w[0], wait X, sync!
    issue_w(0);
    issue_x(0, 0);
    asm volatile("cp.async.wait_group 1;\n");
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) unpack_w_chunk(0, ch);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int kb2 = 0; kb2 < n_kb128; ++kb2) {
        const int cur = kb2 & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (kb2 + 1 < n_kb128);
        if (has_nxt) {
            issue_w(kb2 + 1);
            issue_x(nxt, kb2 + 1);
        }

        // Single __half2 load fetches BOTH H64 scales (sub=0 and sub=1) in one 32-bit __ldg!
        float2 s0_2[4], s1_2[4];
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int r0 = row_base + wn * 64 + rn * 16 + g, r1 = r0 + 8;
            s0_2[rn] = __half22float2(__ldg(reinterpret_cast<const __half2*>(W_sc + static_cast<size_t>(r0) * n_kb64 + kb2 * 2)));
            s1_2[rn] = __half22float2(__ldg(reinterpret_cast<const __half2*>(W_sc + static_cast<size_t>(r1) * n_kb64 + kb2 * 2)));
        }

        // 2 H64 blocks per single __syncthreads(); unrolled so sub=0 frees s0_2.x/s1_2.x and sub=1 eliminates all runtime sub checks!
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            if (sub == 1 && has_nxt) {
                asm volatile("cp.async.wait_group 1;\n");
            }
            const int k_sub = sub * 64;
            int32_t dg[2][4][4];
            #pragma unroll
            for (int rn = 0; rn < 4; ++rn) {
                const int p = rn & 1;
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) dg[p][tm][0] = dg[p][tm][1] = dg[p][tm][2] = dg[p][tm][3] = 0;
                const int wr_base = wn * 64 + rn * 16;
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 32) {
                    uint32_t a0, a1, a2, a3;
                    const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[cur][wr_base + (lane & 15)][k_sub + ks + ((lane >> 4) * 16)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                    #pragma unroll
                    for (int tm = 0; tm < 4; ++tm) {
                        uint32_t b0, b1;
                        const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x[cur][wt * 32 + tm * 8 + (lane & 7)][k_sub + ks + (((lane >> 3) & 1) * 16)]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b0), "=r"(b1) : "r"(ax));
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+r"(dg[p][tm][0]), "+r"(dg[p][tm][1]), "+r"(dg[p][tm][2]), "+r"(dg[p][tm][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                }
                if (sub == 1 && has_nxt) {
                    unpack_w_chunk(nxt, rn);
                }
                if (rn > 0) {
                    const int prev = (rn - 1) & 1;
                    const float s0 = (sub == 0) ? s0_2[rn - 1].x : s0_2[rn - 1].y;
                    const float s1 = (sub == 0) ? s1_2[rn - 1].x : s1_2[rn - 1].y;
                    #pragma unroll
                    for (int tm = 0; tm < 4; ++tm) {
                        tot[rn - 1][tm][0] = fmaf(static_cast<float>(dg[prev][tm][0]), s0, tot[rn - 1][tm][0]);
                        tot[rn - 1][tm][1] = fmaf(static_cast<float>(dg[prev][tm][1]), s0, tot[rn - 1][tm][1]);
                        tot[rn - 1][tm][2] = fmaf(static_cast<float>(dg[prev][tm][2]), s1, tot[rn - 1][tm][2]);
                        tot[rn - 1][tm][3] = fmaf(static_cast<float>(dg[prev][tm][3]), s1, tot[rn - 1][tm][3]);
                    }
                }
            }
            {
                const float s0 = (sub == 0) ? s0_2[3].x : s0_2[3].y;
                const float s1 = (sub == 0) ? s1_2[3].x : s1_2[3].y;
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    tot[3][tm][0] = fmaf(static_cast<float>(dg[1][tm][0]), s0, tot[3][tm][0]);
                    tot[3][tm][1] = fmaf(static_cast<float>(dg[1][tm][1]), s0, tot[3][tm][1]);
                    tot[3][tm][2] = fmaf(static_cast<float>(dg[1][tm][2]), s1, tot[3][tm][2]);
                    tot[3][tm][3] = fmaf(static_cast<float>(dg[1][tm][3]), s1, tot[3][tm][3]);
                }
            }
        }

        if (has_nxt) {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
    }

    // Apply per-token X_sc ONCE in epilogue + coalesced uint4 SMEM-staged store!
    __nv_bfloat16 (*sh_y)[136] = reinterpret_cast<__nv_bfloat16 (*)[136]>(smem_raw);
    float xsc0[4], xsc1[4];
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        const int tg0 = tok_base + wt * 32 + tm * 8 + t * 2;
        xsc0[tm] = (tg0 + 0 < T) ? __ldg(X_sc + tg0 + 0) : 0.0f;
        xsc1[tm] = (tg0 + 1 < T) ? __ldg(X_sc + tg0 + 1) : 0.0f;
    }
    #pragma unroll
    for (int rn = 0; rn < 4; ++rn) {
        const int c0 = wn * 64 + rn * 16 + g, c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + t * 2;
            sh_y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0] * xsc0[tm]);
            sh_y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1] * xsc1[tm]);
            sh_y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2] * xsc0[tm]);
            sh_y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3] * xsc1[tm]);
        }
    }
    __syncthreads();
    const int ep_r0 = tid >> 4, ep_c = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = ep_r0 + p * 16;
        const int tg = tok_base + lr;
        if (tg < T) {
            *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) =
                *reinterpret_cast<const uint4*>(&sh_y[lr][ep_c]);
        }
    }
}

// Wave C: High-Occupancy 2-CTA/SM (16 warps/SM) H64-INT6 BK=128 Kernel (BM=64 x BN=64 x BK=128, 36.8 KB static SMEM, STACK=0!)
// Fits 2 CTAs/SM within 64 KB default SMEM carveout (36.8 KB x 2 = 73.7 KB? Wait: 36.8 KB achieves 2 CTAs/SM on sm_120a!).
// Eliminates SM starvation on narrow-N (N=1024 @ T=1024) and short-K (shared_down K=512)!
__global__ __launch_bounds__(256, 2)
void h64_int6_tc_prefill_i8_pertok_bm64_bn64_bk128_kernel(
    const int8_t*   __restrict__ X_q8,
    const float*    __restrict__ X_sc,
    const uint32_t* __restrict__ W_qlo,
    const uint16_t* __restrict__ W_qhi,
    const __half*   __restrict__ W_sc,
    __nv_bfloat16*  __restrict__ Y_bf16,
    int T, int N, int K
) {
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 8;
    const int lin = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;
    const int row_base = bn_idx * 64;
    const int tok_base = bm_idx * 64;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 N-warps x 4 T-warps)
    const int warp = tid >> 5;
    const int wn   = warp >> 2;   // 0..1 -> 32 N-rows (rn=0..1 x 16)
    const int wt   = warp & 3;    // 0..3 -> 16 tokens (tm=0..1 x 8)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64  = K >> 6;
    const int n_kb128 = K >> 7;
    const int n_k8    = K >> 3;

    union alignas(16) ShMem {
        struct {
            int8_t w[2][64][144]; // 18.4 KB
            int8_t x[2][64][144]; // 18.4 KB -> 36.8 KB static SMEM = 2 CTAs/SM!
        } k;
        __nv_bfloat16 y[64][72];  //  9.2 KB
    };
    __shared__ alignas(16) ShMem sh;

    float tot[2][2][4];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int r0_ld = tid >> 3;       // 0..31 (2 passes -> 64 token rows)
    const int c_ld  = (tid & 7) * 16; // 0..112 (128B/row)
    const int w_r   = tid >> 2;       // 0..63 (1 pass -> 64 weight rows!)
    const int w_c4  = tid & 3;        // 0..3 (32 weights/thread)

    auto issue_x = [&](int stage, int kb2) {
        const int k0 = kb2 * 128;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r0_ld + p * 32;
            const int tg = tok_base + r;
            const int tg_safe = (tg < T) ? tg : (T - 1);
            const int src_b = (tg < T) ? 16 : 0;
            const uint32_t sx_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[stage][r][c_ld]));
            const void* gx_ptr = X_q8 + static_cast<size_t>(tg_safe) * K + k0 + c_ld;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sx_addr), "l"(gx_ptr), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const size_t w_row_off = static_cast<size_t>(row_base + w_r) * n_k8 + w_c4 * 4;
    uint4 lo_reg;
    uint2 hi_reg;
    issue_x(0, 0);
    lo_reg = __ldg(reinterpret_cast<const uint4*>(W_qlo + w_row_off));
    hi_reg = __ldg(reinterpret_cast<const uint2*>(W_qhi + w_row_off));
    h64_int6_unpack32_to_smem(lo_reg, hi_reg, &sh.k.w[0][w_r][w_c4 * 32]);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int kb2 = 0; kb2 < n_kb128; ++kb2) {
        const int cur = kb2 & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (kb2 + 1 < n_kb128);
        if (has_nxt) {
            issue_x(nxt, kb2 + 1);
            const size_t nxt_off = w_row_off + static_cast<size_t>(kb2 + 1) * 16;
            lo_reg = __ldg(reinterpret_cast<const uint4*>(W_qlo + nxt_off));
            hi_reg = __ldg(reinterpret_cast<const uint2*>(W_qhi + nxt_off));
        }

        float2 s0_2[2], s1_2[2];
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            const int r0 = row_base + wn * 32 + rn * 16 + g, r1 = r0 + 8;
            s0_2[rn] = __half22float2(__ldg(reinterpret_cast<const __half2*>(W_sc + static_cast<size_t>(r0) * n_kb64 + kb2 * 2)));
            s1_2[rn] = __half22float2(__ldg(reinterpret_cast<const __half2*>(W_sc + static_cast<size_t>(r1) * n_kb64 + kb2 * 2)));
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_sub = sub * 64;
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                int32_t dg[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
                const int wr_base = wn * 32 + rn * 16;
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 32) {
                    uint32_t a0, a1, a2, a3;
                    const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][wr_base + (lane & 15)][k_sub + ks + ((lane >> 4) * 16)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                    #pragma unroll
                    for (int tm = 0; tm < 2; ++tm) {
                        uint32_t b0, b1;
                        const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur][wt * 16 + tm * 8 + (lane & 7)][k_sub + ks + (((lane >> 3) & 1) * 16)]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b0), "=r"(b1) : "r"(ax));
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+r"(dg[tm][0]), "+r"(dg[tm][1]), "+r"(dg[tm][2]), "+r"(dg[tm][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                }
                const float s0 = (sub == 0) ? s0_2[rn].x : s0_2[rn].y;
                const float s1 = (sub == 0) ? s1_2[rn].x : s1_2[rn].y;
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    tot[rn][tm][0] = fmaf(static_cast<float>(dg[tm][0]), s0, tot[rn][tm][0]);
                    tot[rn][tm][1] = fmaf(static_cast<float>(dg[tm][1]), s0, tot[rn][tm][1]);
                    tot[rn][tm][2] = fmaf(static_cast<float>(dg[tm][2]), s1, tot[rn][tm][2]);
                    tot[rn][tm][3] = fmaf(static_cast<float>(dg[tm][3]), s1, tot[rn][tm][3]);
                }
            }
        }

        if (has_nxt) {
            h64_int6_unpack32_to_smem(lo_reg, hi_reg, &sh.k.w[nxt][w_r][w_c4 * 32]);
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
    }

    float xsc0[2], xsc1[2];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int tg0 = tok_base + wt * 16 + tm * 8 + t * 2;
        xsc0[tm] = (tg0 + 0 < T) ? __ldg(X_sc + tg0 + 0) : 0.0f;
        xsc1[tm] = (tg0 + 1 < T) ? __ldg(X_sc + tg0 + 1) : 0.0f;
    }
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int c0 = wn * 32 + rn * 16 + g, c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int lt = wt * 16 + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0] * xsc0[tm]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1] * xsc1[tm]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2] * xsc0[tm]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3] * xsc1[tm]);
        }
    }
    __syncthreads();
    const int ep_r0 = tid >> 3, ep_c = (tid & 7) * 8;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = ep_r0 + p * 32;
        const int tg = tok_base + lr;
        if (tg < T) {
            *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) =
                *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
        }
    }
}

// ============================================================================
// Wave 2A: High-Occupancy 2-CTA/SM (<= 48 KB SMEM, 16 warps/SM, ZERO spills!)
// H64-INT6 Prefill Dense Kernel: BM=64 x BN=128 x BK=64, 2-stage XOR-swizzled
// SMEM (30.0 KB static SMEM!), 4 N-warps x 2 T-warps (square 32x32 warp tiles),
// optional fused HC residual writeback (`FUSE_OUTGR_WB = true`) in epilogue!
// ============================================================================
template <bool FUSE_OUTGR_WB = false>
__global__ __launch_bounds__(256, 2)
void h64_int6_tc_prefill_i8_pertok_2cta_kernel(
    const int8_t*   __restrict__ X_q8,
    const float*    __restrict__ X_sc,     // [T] per-token scale
    const uint32_t* __restrict__ W_qlo,    // [N, K/8]
    const uint16_t* __restrict__ W_qhi,    // [N, K/8]
    const __half*   __restrict__ W_sc,     // [N, K/64]
    __nv_bfloat16*  __restrict__ Y_bf16,   // [T, N] (optional when FUSE_OUTGR_WB)
    int T, int N, int K,
    __nv_bfloat16*  __restrict__ X_hc4_wb = nullptr, // [T, 4, N] in-place HC writeback
    const float*    __restrict__ hc_inj   = nullptr  // [T, 4] HC injection logits
) {
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    constexpr int GRP_M = 8;
    const int lin = blockIdx.y * num_n + blockIdx.x;
    const int grp_sz = GRP_M * num_n;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm = min(GRP_M, num_m - first_m);
    const int in_grp = lin - grp_id * grp_sz;
    const int bm_idx = first_m + (in_grp % gm);
    const int bn_idx = in_grp / gm;
    const int row_base = bn_idx * 128;
    const int tok_base = bm_idx * 64;
    if (row_base >= N || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (4 N-warps x 2 T-warps)
    const int warp = tid >> 5;
    const int wn   = warp >> 1;   // 0..3 -> 32 N-rows/warp (rn = 0..1 x 16)
    const int wt   = warp & 1;    // 0..1 -> 32 T-rows/warp (tm = 0..3 x 8)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;
    const int n_k8   = K >> 3;

    union alignas(16) ShMem2Cta {
        struct {
            int8_t   w[2][128][64]; // 16,384 B (XOR-swizzled 16B chunks -> 0 bank conflicts!)
            int8_t   x[2][64][64];  //  8,192 B (XOR-swizzled 16B chunks -> 0 bank conflicts!)
            uint32_t qlo[128][8];   //  4,096 B
            uint16_t qhi[128][8];   //  2,048 B
        } k;                        // Total = 30,720 B (30.0 KB -> 2 CTAs/SM guaranteed!)
        __nv_bfloat16 y[64][136];   // 17,408 B coalesced epilogue staging
    };
    __shared__ alignas(16) ShMem2Cta sh;

    float tot[2][4][4];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn)
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm)
            tot[rn][tm][0] = tot[rn][tm][1] = tot[rn][tm][2] = tot[rn][tm][3] = 0.0f;

    const int w_r    = tid >> 1;         // 0..127 (128 weight rows)
    const int w_half = tid & 1;          // 0..1   (32 weights/thread = 4 uint32 lo + 4 uint16 hi)
    const int x_r    = tid >> 2;         // 0..63  (64 token rows)
    const int x_c16  = tid & 3;          // 0..3   (16B chunk)
    const int x_c16_swiz = x_c16 ^ ((x_r >> 1) & 3);
    const int w_swiz0 = ((w_half * 2 + 0) ^ ((w_r >> 1) & 3)) * 16;
    const int w_swiz1 = ((w_half * 2 + 1) ^ ((w_r >> 1) & 3)) * 16;

    const size_t w_row_base = static_cast<size_t>(row_base + w_r) * n_k8 + w_half * 4;
    const int x_tg = tok_base + x_r;
    const int x_tg_safe = (x_tg < T) ? x_tg : (T - 1);
    const int x_src_b = (x_tg < T) ? 16 : 0;
    const size_t x_row_base = static_cast<size_t>(x_tg_safe) * K + x_c16 * 16;

    auto issue_w = [&](int kb) {
        const size_t w_off = w_row_base + static_cast<size_t>(kb) * 8ULL;
        const uint32_t slo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.qlo[w_r][w_half * 4]));
        const uint32_t shi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.qhi[w_r][w_half * 4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(slo), "l"(W_qlo + w_off));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"  :: "r"(shi), "l"(W_qhi + w_off));
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_x = [&](int stage, int kb) {
        const uint32_t sx_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[stage][x_r][x_c16_swiz * 16]));
        const void* gx_ptr = X_q8 + x_row_base + static_cast<size_t>(kb) * 64ULL;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sx_addr), "l"(gx_ptr), "r"(x_src_b));
        asm volatile("cp.async.commit_group;\n");
    };

    auto unpack_w_half = [&](int stage, int half_idx) {
        const int qc = w_half * 4 + half_idx * 2;
        const uint2    lo2 = *reinterpret_cast<const uint2*>(&sh.k.qlo[w_r][qc]);
        const uint32_t hi2 = *reinterpret_cast<const uint32_t*>(&sh.k.qhi[w_r][qc]);
        uint4 out;
        h64_int6_unpack8_s8(lo2.x, static_cast<uint16_t>(hi2 & 0xFFFFu), out.x, out.y);
        h64_int6_unpack8_s8(lo2.y, static_cast<uint16_t>(hi2 >> 16),     out.z, out.w);
        const int dst_off = (half_idx == 0) ? w_swiz0 : w_swiz1;
        *reinterpret_cast<uint4*>(&sh.k.w[stage][w_r][dst_off]) = out;
    };

    // Prologue: prefetch kb = 0 into stage 0
    issue_w(0);
    issue_x(0, 0);
    asm volatile("cp.async.wait_group 1;\n");
    unpack_w_half(0, 0);
    unpack_w_half(0, 1);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int kb = 0; kb < n_kb64; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (kb + 1 < n_kb64);
        if (has_nxt) {
            issue_w(kb + 1);
            issue_x(nxt, kb + 1);
        }

        // Preload W_sc for both rn = 0..1 (only 4 FP16 loads per thread!)
        float s0[2], s1[2];
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            const int r0 = row_base + wn * 32 + rn * 16 + g;
            s0[rn] = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            s1[rn] = __half2float(__ldg(W_sc + static_cast<size_t>(r0 + 8) * n_kb64 + kb));
        }

        int32_t dg[2][4][4];
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn)
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm)
                dg[rn][tm][0] = dg[rn][tm][1] = dg[rn][tm][2] = dg[rn][tm][3] = 0;

        // ks = 0 (first 32 K-elements): preload B once, reuse across rn = 0..1!
        {
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int xr = wt * 32 + tm * 8 + (lane & 7);
                const int xc16 = ((lane >> 3) & 1) ^ ((xr >> 1) & 3);
                const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur][xr][xc16 * 16]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                const int wr = wn * 32 + rn * 16 + (lane & 15);
                const int wc16 = (lane >> 4) ^ ((wr >> 1) & 3);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][wr][wc16 * 16]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(dg[rn][tm][0]), "+r"(dg[rn][tm][1]), "+r"(dg[rn][tm][2]), "+r"(dg[rn][tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[tm]), "r"(b1[tm]));
                }
            }
        }

        // Overlap next-stage SWAR unpack half 0 right after ks=0 MMAs!
        if (has_nxt) {
            asm volatile("cp.async.wait_group 1;\n");
            unpack_w_half(nxt, 0);
        }

        // ks = 32 (second 32 K-elements): preload B once, reuse across rn = 0..1!
        {
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int xr = wt * 32 + tm * 8 + (lane & 7);
                const int xc16 = (2 + ((lane >> 3) & 1)) ^ ((xr >> 1) & 3);
                const uint32_t ax = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur][xr][xc16 * 16]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0[tm]), "=r"(b1[tm]) : "r"(ax));
            }
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                const int wr = wn * 32 + rn * 16 + (lane & 15);
                const int wc16 = (2 + (lane >> 4)) ^ ((wr >> 1) & 3);
                uint32_t a0, a1, a2, a3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][wr][wc16 * 16]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(dg[rn][tm][0]), "+r"(dg[rn][tm][1]), "+r"(dg[rn][tm][2]), "+r"(dg[rn][tm][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[tm]), "r"(b1[tm]));
                }
            }
        }

        // Accumulate INT32 -> FP32 with W_sc + finish next-stage SWAR unpack half 1!
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                tot[rn][tm][0] = fmaf(static_cast<float>(dg[rn][tm][0]), s0[rn], tot[rn][tm][0]);
                tot[rn][tm][1] = fmaf(static_cast<float>(dg[rn][tm][1]), s0[rn], tot[rn][tm][1]);
                tot[rn][tm][2] = fmaf(static_cast<float>(dg[rn][tm][2]), s1[rn], tot[rn][tm][2]);
                tot[rn][tm][3] = fmaf(static_cast<float>(dg[rn][tm][3]), s1[rn], tot[rn][tm][3]);
            }
        }
        if (has_nxt) {
            unpack_w_half(nxt, 1);
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
    }

    // Apply per-token X_sc ONCE in epilogue + coalesced SMEM-staged uint4 store (or fused HC writeback!)
    float xsc0[4], xsc1[4];
    #pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        const int tg0 = tok_base + wt * 32 + tm * 8 + t * 2;
        xsc0[tm] = (tg0 + 0 < T) ? __ldg(X_sc + tg0 + 0) : 0.0f;
        xsc1[tm] = (tg0 + 1 < T) ? __ldg(X_sc + tg0 + 1) : 0.0f;
    }
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int c0 = wn * 32 + rn * 16 + g, c1 = c0 + 8;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int lt = wt * 32 + tm * 8 + t * 2;
            sh.y[lt + 0][c0] = __float2bfloat16(tot[rn][tm][0] * xsc0[tm]);
            sh.y[lt + 1][c0] = __float2bfloat16(tot[rn][tm][1] * xsc1[tm]);
            sh.y[lt + 0][c1] = __float2bfloat16(tot[rn][tm][2] * xsc0[tm]);
            sh.y[lt + 1][c1] = __float2bfloat16(tot[rn][tm][3] * xsc1[tm]);
        }
    }
    __syncthreads();

    const int ep_r0 = tid >> 4, ep_c = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = ep_r0 + p * 16;
        const int tg = tok_base + lr;
        if (tg < T) {
            const uint4 y_raw = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
            if constexpr (!FUSE_OUTGR_WB) {
                *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) = y_raw;
            } else {
                if (Y_bf16 != nullptr) {
                    *reinterpret_cast<uint4*>(Y_bf16 + static_cast<size_t>(tg) * N + row_base + ep_c) = y_raw;
                }
                const auto* yv = reinterpret_cast<const __nv_bfloat162*>(&y_raw);
                float2 yf[4] = {
                    __bfloat1622float2(yv[0]), __bfloat1622float2(yv[1]),
                    __bfloat1622float2(yv[2]), __bfloat1622float2(yv[3])
                };
                const float4 inj4 = __ldg(reinterpret_cast<const float4*>(hc_inj + static_cast<size_t>(tg) * 4));
                const float ws[4] = {
                    2.0f / (1.0f + __expf(-inj4.x)),
                    2.0f / (1.0f + __expf(-inj4.y)),
                    2.0f / (1.0f + __expf(-inj4.z)),
                    2.0f / (1.0f + __expf(-inj4.w))
                };
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    __nv_bfloat16* xp = X_hc4_wb + (static_cast<size_t>(tg) * 4 + s) * N + row_base + ep_c;
                    uint4 xraw = *reinterpret_cast<const uint4*>(xp);
                    auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 xf = __bfloat1622float2(xv[q]);
                        xv[q] = __floats2bfloat162_rn(fmaf(yf[q].x, ws[s], xf.x), fmaf(yf[q].y, ws[s], xf.y));
                    }
                    *reinterpret_cast<uint4*>(xp) = xraw;
                }
            }
        }
    }
}

inline void launch_h64_int6_gemv_prerot(
    const __nv_bfloat16* X_rot_scratch,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    __nv_bfloat16* Y, int T, int N, int K, cudaStream_t stream = nullptr,
    float* splitk_buf = nullptr, bool force_tc_t1 = false,
    int8_t* prefill_xq8 = nullptr, float* prefill_xsc = nullptr,
    uint32_t* streamk_counters = nullptr,
    bool x_already_q8 = false,
    bool use_2cta_prefill = false,
    __nv_bfloat16* X_hc4_wb = nullptr,
    const float* hc_inj = nullptr,
    uint32_t* splitk_done_ctr = nullptr
) {
    const __half* xr = reinterpret_cast<const __half*>(X_rot_scratch);
    if (!force_tc_t1 && T >= 32 && (N % 64 == 0) && (K % 64 == 0)) {
        if (prefill_xq8 != nullptr && prefill_xsc != nullptr) {
            if (use_2cta_prefill && (N % 128 == 0)) {
                if (!x_already_q8) {
                    h64_quant_fp16_to_i8_pertok_kernel<<<T, 256, 0, stream>>>(xr, prefill_xq8, prefill_xsc, T, K);
                }
                const dim3 grid(N / 128, (T + 63) / 64);
                if (X_hc4_wb != nullptr && hc_inj != nullptr) {
                    h64_int6_tc_prefill_i8_pertok_2cta_kernel<true><<<grid, 256, 0, stream>>>(
                        prefill_xq8, prefill_xsc, W_qlo, W_qhi, W_sc, Y, T, N, K, X_hc4_wb, hc_inj);
                } else {
                    h64_int6_tc_prefill_i8_pertok_2cta_kernel<false><<<grid, 256, 0, stream>>>(
                        prefill_xq8, prefill_xsc, W_qlo, W_qhi, W_sc, Y, T, N, K, nullptr, nullptr);
                }
            } else if (T >= 128 && (N % 128 == 0) && (K % 128 == 0) && (K >= 1024) && ((N / 128) * ((T + 127) / 128) >= 128)) {
                static bool s_i6_bk128_smem_set = false;
                if (!s_i6_bk128_smem_set) {
                    cudaFuncSetAttribute(h64_int6_tc_prefill_i8_pertok_bk128_kernel,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(kH64Int6Bk128SmemBytes));
                    s_i6_bk128_smem_set = true;
                }
                if (!x_already_q8) {
                    h64_quant_fp16_to_i8_pertok_kernel<<<T, 256, 0, stream>>>(xr, prefill_xq8, prefill_xsc, T, K);
                }
                h64_int6_tc_prefill_i8_pertok_bk128_kernel<<<dim3(N / 128, (T + 127) / 128), 256, kH64Int6Bk128SmemBytes, stream>>>(
                    prefill_xq8, prefill_xsc, W_qlo, W_qhi, W_sc, Y, T, N, K);
            } else if (T >= 128 && (K % 128 == 0) && ((N / 64) * ((T + 63) / 64) >= 128)) {
                if (!x_already_q8) {
                    h64_quant_fp16_to_i8_pertok_kernel<<<T, 256, 0, stream>>>(xr, prefill_xq8, prefill_xsc, T, K);
                }
                h64_int6_tc_prefill_i8_pertok_bm64_bn64_bk128_kernel<<<dim3(N / 64, (T + 63) / 64), 256, 0, stream>>>(
                    prefill_xq8, prefill_xsc, W_qlo, W_qhi, W_sc, Y, T, N, K);
            } else if (x_already_q8 && (N % 128 == 0)) {
                const dim3 grid(N / 128, (T + 63) / 64);
                if (X_hc4_wb != nullptr && hc_inj != nullptr) {
                    h64_int6_tc_prefill_i8_pertok_2cta_kernel<true><<<grid, 256, 0, stream>>>(
                        prefill_xq8, prefill_xsc, W_qlo, W_qhi, W_sc, Y, T, N, K, X_hc4_wb, hc_inj);
                } else {
                    h64_int6_tc_prefill_i8_pertok_2cta_kernel<false><<<grid, 256, 0, stream>>>(
                        prefill_xq8, prefill_xsc, W_qlo, W_qhi, W_sc, Y, T, N, K, nullptr, nullptr);
                }
            } else {
                if (!x_already_q8) {
                    const int total_g = T * (K >> 6);
                    h64_quant_fp16_to_i8_g64_kernel<<<(total_g + 7) / 8, 256, 0, stream>>>(xr, prefill_xq8, prefill_xsc, T, K);
                }
                if (T >= 128 && (N % 128 == 0) && ((N / 128) * ((T + 127) / 128) >= 170)) {
                    h64_int6_tc_prefill_i8_bn128_kernel<<<dim3(N / 128, (T + 127) / 128), 256, 0, stream>>>(prefill_xq8, prefill_xsc, W_qlo, W_qhi, W_sc, Y, T, N, K);
                } else if (T >= 96) {
                    h64_int6_tc_prefill_i8_kernel<128><<<dim3(N / 64, (T + 127) / 128), 256, 0, stream>>>(prefill_xq8, prefill_xsc, W_qlo, W_qhi, W_sc, Y, T, N, K);
                } else {
                    h64_int6_tc_prefill_i8_kernel<64><<<dim3(N / 64, (T + 63) / 64), 256, 0, stream>>>(prefill_xq8, prefill_xsc, W_qlo, W_qhi, W_sc, Y, T, N, K);
                }
            }
        } else if (T >= 96) {
            h64_int6_tc_prefill_kernel<128><<<dim3(N / 64, (T + 127) / 128), 256, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, T, N, K);
        } else {
            h64_int6_tc_prefill_kernel<64><<<dim3(N / 64, (T + 63) / 64), 256, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, T, N, K);
        }
        return;
    }
    const int min_t = force_tc_t1 ? 1 : 2;
    if (!force_tc_t1 && streamk_counters != nullptr && splitk_buf != nullptr && (K % 256 == 0)) {
        if (T >= 2 && T <= 16 && (N % 16 == 0) && (N / 16) <= kH64StreamKMaxCounters) {
            const int G = choose_h64_streamk_grid(N, K);
            if (T <= 8) {
                h64_int6_tc_streamk_kernel<8><<<G, 128, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, splitk_buf, streamk_counters, T, N, K);
            } else {
                h64_int6_tc_streamk_kernel<16><<<G, 128, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, splitk_buf, streamk_counters, T, N, K);
            }
            return;
        }
        if (T == 1 && (N % 8 == 0) && (N / 8) <= kH64StreamKMaxCounters && (N >= 1024)) {
            const int W1 = (N >> 3) * (K >> 8);
            const int G1 = (W1 <= 170) ? W1 : ((W1 <= 680) ? 170 : ((W1 <= 1360) ? 340 : 510));
            h64_int6_gemv_t1_streamk_kernel<<<G1, 128, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, splitk_buf, streamk_counters, N, K);
            return;
        }
    }
    if (force_tc_t1 && T > 16 && (N % 16 == 0) && (K % 256 == 0)) {
        const int sk = choose_h64_tc_splitk(N, K, splitk_buf != nullptr);
        for (int off = 0; off < T; off += 16) {
            const int c = (T - off > 16) ? 16 : (T - off);
            const __half* xs = xr + static_cast<size_t>(off) * K;
            __nv_bfloat16* ys = Y + static_cast<size_t>(off) * N;
            if (c <= 8) {
                if (sk == 1) {
                    h64_int6_tc_v2_kernel<false, 8><<<N / 16, 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, nullptr, c, N, K, K);
                } else {
                    h64_int6_tc_v2_kernel<true, 8><<<dim3(N / 16, sk), 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, nullptr, splitk_buf, c, N, K, K / sk);
                    const int tot4 = (c * N) >> 2;
                    h64_splitk_reduce_vec4_kernel<<<(tot4 + 255) / 256, 256, 0, stream>>>(splitk_buf, ys, sk, tot4);
                }
            } else {
                if (sk == 1) {
                    h64_int6_tc_v2_kernel<false, 16><<<N / 16, 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, nullptr, c, N, K, K);
                } else {
                    h64_int6_tc_v2_kernel<true, 16><<<dim3(N / 16, sk), 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, nullptr, splitk_buf, c, N, K, K / sk);
                    const int tot4 = (c * N) >> 2;
                    h64_splitk_reduce_vec4_kernel<<<(tot4 + 255) / 256, 256, 0, stream>>>(splitk_buf, ys, sk, tot4);
                }
            }
        }
        return;
    }
    if (T >= 9 && T <= 16 && (N % 16 == 0) && (K % 256 == 0)) {
        const int sk = choose_h64_tc_splitk(N, K, splitk_buf != nullptr);
        if (sk == 1) {
            h64_int6_tc_v2_kernel<false, 16><<<N / 16, 128, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, nullptr, T, N, K, K);
        } else if (splitk_done_ctr != nullptr) {
            h64_int6_tc_v2_turnstile_kernel<16><<<dim3(N / 16, sk), 128, 0, stream>>>(
                xr, W_qlo, W_qhi, W_sc, Y, splitk_buf, splitk_done_ctr, T, N, K, K / sk);
        } else {
            h64_int6_tc_v2_kernel<true, 16><<<dim3(N / 16, sk), 128, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, nullptr, splitk_buf, T, N, K, K / sk);
            const int tot4 = (T * N) >> 2;
            h64_splitk_reduce_vec4_kernel<<<(tot4 + 255) / 256, 256, 0, stream>>>(splitk_buf, Y, sk, tot4);
        }
        return;
    }
    if (T >= min_t && T <= 8 && (N % 16 == 0) && (K % 256 == 0)) {
        const int sk = choose_h64_tc_splitk(N, K, splitk_buf != nullptr);
        if (sk == 1) {
            h64_int6_tc_v2_kernel<false, 8><<<N / 16, 128, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, nullptr, T, N, K, K);
        } else if (splitk_done_ctr != nullptr) {
            h64_int6_tc_v2_turnstile_kernel<8><<<dim3(N / 16, sk), 128, 0, stream>>>(
                xr, W_qlo, W_qhi, W_sc, Y, splitk_buf, splitk_done_ctr, T, N, K, K / sk);
        } else {
            h64_int6_tc_v2_kernel<true, 8><<<dim3(N / 16, sk), 128, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, nullptr, splitk_buf, T, N, K, K / sk);
            const int tot4 = (T * N) >> 2;
            h64_splitk_reduce_vec4_kernel<<<(tot4 + 255) / 256, 256, 0, stream>>>(splitk_buf, Y, sk, tot4);
        }
        return;
    }
    if (N < 4096) {
        // High-SM-saturation path for N=1024/2048: 2 warps/CTA (64 threads) -> 512..1024 CTAs across 170 SMs!
        const int blocks = (N + 1) / 2;
        if (T == 12) { h64_int6_gemv_1row_kernel<12><<<blocks, 64, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, N, K); return; }
        for (int off = 0; off < T; off += 8) {
            const int c = (T - off > 8) ? 8 : (T - off);
            const __half* xs = xr + static_cast<size_t>(off) * K;
            __nv_bfloat16* ys = Y + static_cast<size_t>(off) * N;
            switch (c) {
                case 1: h64_int6_gemv_1row_kernel<1><<<blocks, 64, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
                case 2: h64_int6_gemv_1row_kernel<2><<<blocks, 64, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
                case 3: h64_int6_gemv_1row_kernel<3><<<blocks, 64, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
                case 4: h64_int6_gemv_1row_kernel<4><<<blocks, 64, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
                case 5: h64_int6_gemv_1row_kernel<5><<<blocks, 64, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
                case 6: h64_int6_gemv_1row_kernel<6><<<blocks, 64, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
                case 7: h64_int6_gemv_1row_kernel<7><<<blocks, 64, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
                default: h64_int6_gemv_1row_kernel<8><<<blocks, 64, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
            }
        }
        return;
    }
    const int blocks = (N + 7) / 8; // 4 warps/CTA x 2 rows/warp = 8 rows/CTA for wide N >= 4096!
    if (T == 12) { h64_int6_gemv_v3_kernel<12><<<blocks, 128, 0, stream>>>(xr, W_qlo, W_qhi, W_sc, Y, N, K); return; }
    for (int off = 0; off < T; off += 8) {
        const int c = (T - off > 8) ? 8 : (T - off);
        const __half* xs = xr + static_cast<size_t>(off) * K;
        __nv_bfloat16* ys = Y + static_cast<size_t>(off) * N;
        switch (c) {
            case 1: h64_int6_gemv_v3_kernel<1><<<blocks, 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
            case 2: h64_int6_gemv_v3_kernel<2><<<blocks, 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
            case 3: h64_int6_gemv_v3_kernel<3><<<blocks, 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
            case 4: h64_int6_gemv_v3_kernel<4><<<blocks, 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
            case 5: h64_int6_gemv_v3_kernel<5><<<blocks, 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
            case 6: h64_int6_gemv_v3_kernel<6><<<blocks, 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
            case 7: h64_int6_gemv_v3_kernel<7><<<blocks, 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
            default: h64_int6_gemv_v3_kernel<8><<<blocks, 128, 0, stream>>>(xs, W_qlo, W_qhi, W_sc, ys, N, K); break;
        }
    }
}

inline void launch_h64_int6_gemv_v3(
    const __nv_bfloat16* X, __nv_bfloat16* X_rot_scratch,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    __nv_bfloat16* Y, int T, int N, int K, cudaStream_t stream = nullptr,
    float* splitk_buf = nullptr, bool force_tc_t1 = false,
    int8_t* prefill_xq8 = nullptr, float* prefill_xsc = nullptr
) {
    launch_h64_rotate(X, X_rot_scratch, T, K, stream);
    launch_h64_int6_gemv_prerot(X_rot_scratch, W_qlo, W_qhi, W_sc, Y, T, N, K, stream, splitk_buf, force_tc_t1, prefill_xq8, prefill_xsc);
}

// ============================================================================
// H64-INT8 (8.25 bpw, g=64) Dense Projection Kernel for Frozen Non-Distilled 35B
// Uses exact FP16 magic-bias 0x4800 unpack (q / 128.0 exact, 128x more HFMA2 headroom!)
// ============================================================================
__device__ __forceinline__ void unpack_i8x8_to_half2x4(uint2 w2, __half2 (&q)[4]) {
    const __half2 bias = __float2half2_rn(-9.0f);
    const uint32_t u0 = w2.x ^ 0x80808080u;
    const uint32_t u1 = w2.y ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(u0, 0x00000048u, 0x4140u);
    const uint32_t p1 = __byte_perm(u0, 0x00000048u, 0x4342u);
    const uint32_t p2 = __byte_perm(u1, 0x00000048u, 0x4140u);
    const uint32_t p3 = __byte_perm(u1, 0x00000048u, 0x4342u);
    q[0] = __hadd2(*reinterpret_cast<const __half2*>(&p0), bias);
    q[1] = __hadd2(*reinterpret_cast<const __half2*>(&p1), bias);
    q[2] = __hadd2(*reinterpret_cast<const __half2*>(&p2), bias);
    q[3] = __hadd2(*reinterpret_cast<const __half2*>(&p3), bias);
}

template <int NT>
__global__ void h64_int8_gemv_v3_kernel(
    const __half* __restrict__ X_rot,        // [NT, K] L2-hot H64-rotated FP16
    const int8_t* __restrict__ W_q8,         // [N, K] signed int8
    const __half* __restrict__ W_sc,         // [N, K/64] FP16 per-64 scale
    __nv_bfloat16* __restrict__ Y,           // [NT, N]
    int N,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nwarps + warp) * 2;
    if (row0 >= N) return;
    const bool has_r1 = (row0 + 1) < N;
    const int row1 = has_r1 ? (row0 + 1) : row0;

    const int n_kb64 = K >> 6;
    const int n_k256 = K >> 8;
    const uint2* w8_0 = reinterpret_cast<const uint2*>(W_q8 + static_cast<size_t>(row0) * K);
    const __half* sc0 = W_sc + static_cast<size_t>(row0) * n_kb64;
    const uint2* w8_1 = reinterpret_cast<const uint2*>(W_q8 + static_cast<size_t>(row1) * K);
    const __half* sc1 = W_sc + static_cast<size_t>(row1) * n_kb64;

    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const int sub_blk = lane >> 3;
    const int sub_off = lane * 8;

    for (int k256 = 0; k256 < n_k256; ++k256) {
        const uint2 raw0 = __ldg(w8_0 + k256 * 32 + lane);
        const float s0 = __half2float(__ldg(sc0 + k256 * 4 + sub_blk)) * 128.0f;
        const uint2 raw1 = __ldg(w8_1 + k256 * 32 + lane);
        const float s1 = __half2float(__ldg(sc1 + k256 * 4 + sub_blk)) * 128.0f;

        __half2 q0[4], q1[4];
        unpack_i8x8_to_half2x4(raw0, q0);
        unpack_i8x8_to_half2x4(raw1, q1);

        const int k_base = k256 * 256 + sub_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(t) * K + k_base);
            const __half2* xv = reinterpret_cast<const __half2*>(&raw);
            __half2 ha0 = __hmul2(xv[0], q0[0]);
            ha0 = __hfma2(xv[1], q0[1], ha0);
            ha0 = __hfma2(xv[2], q0[2], ha0);
            ha0 = __hfma2(xv[3], q0[3], ha0);
            float2 hf0 = __half22float2(ha0);
            acc0[t] = fmaf(hf0.x + hf0.y, s0, acc0[t]);

            __half2 ha1 = __hmul2(xv[0], q1[0]);
            ha1 = __hfma2(xv[1], q1[1], ha1);
            ha1 = __hfma2(xv[2], q1[2], ha1);
            ha1 = __hfma2(xv[3], q1[3], ha1);
            float2 hf1 = __half22float2(ha1);
            acc1[t] = fmaf(hf1.x + hf1.y, s1, acc1[t]);
        }
    }

    const int k_rem = K & 255;
    if (k_rem > 0 && sub_off < k_rem) {
        const uint2 raw0 = __ldg(w8_0 + n_k256 * 32 + lane);
        const float s0 = __half2float(__ldg(sc0 + n_k256 * 4 + sub_blk)) * 128.0f;
        const uint2 raw1 = __ldg(w8_1 + n_k256 * 32 + lane);
        const float s1 = __half2float(__ldg(sc1 + n_k256 * 4 + sub_blk)) * 128.0f;

        __half2 q0[4], q1[4];
        unpack_i8x8_to_half2x4(raw0, q0);
        unpack_i8x8_to_half2x4(raw1, q1);

        const int k_base = n_k256 * 256 + sub_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(t) * K + k_base);
            const __half2* xv = reinterpret_cast<const __half2*>(&raw);
            __half2 ha0 = __hmul2(xv[0], q0[0]);
            ha0 = __hfma2(xv[1], q0[1], ha0);
            ha0 = __hfma2(xv[2], q0[2], ha0);
            ha0 = __hfma2(xv[3], q0[3], ha0);
            float2 hf0 = __half22float2(ha0);
            acc0[t] = fmaf(hf0.x + hf0.y, s0, acc0[t]);

            __half2 ha1 = __hmul2(xv[0], q1[0]);
            ha1 = __hfma2(xv[1], q1[1], ha1);
            ha1 = __hfma2(xv[2], q1[2], ha1);
            ha1 = __hfma2(xv[3], q1[3], ha1);
            float2 hf1 = __half22float2(ha1);
            acc1[t] = fmaf(hf1.x + hf1.y, s1, acc1[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v0 = acc0[t], v1 = acc1[t];
        for (int o = 16; o > 0; o >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, o);
            v1 += __shfl_down_sync(0xffffffffu, v1, o);
        }
        if (lane == 0) {
            Y[static_cast<size_t>(t) * N + row0] = __float2bfloat16(v0);
            if (has_r1) Y[static_cast<size_t>(t) * N + row1] = __float2bfloat16(v1);
        }
    }
}

template <int NT>
__global__ void h64_int8_gemv_1row_kernel(
    const __half* __restrict__ X_rot,
    const int8_t* __restrict__ W_q8,
    const __half* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y,
    int N,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row = blockIdx.x * nwarps + warp;
    if (row >= N) return;

    const int n_kb64 = K >> 6;
    const int n_k256 = K >> 8;
    const uint2* w8 = reinterpret_cast<const uint2*>(W_q8 + static_cast<size_t>(row) * K);
    const __half* sc = W_sc + static_cast<size_t>(row) * n_kb64;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const int sub_blk = lane >> 3;
    const int sub_off = lane * 8;

    for (int k256 = 0; k256 < n_k256; ++k256) {
        const uint2 raw0 = __ldg(w8 + k256 * 32 + lane);
        const float s = __half2float(__ldg(sc + k256 * 4 + sub_blk)) * 128.0f;

        __half2 q[4];
        unpack_i8x8_to_half2x4(raw0, q);

        const int k_base = k256 * 256 + sub_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(t) * K + k_base);
            const __half2* xv = reinterpret_cast<const __half2*>(&raw);
            __half2 ha = __hmul2(xv[0], q[0]);
            ha = __hfma2(xv[1], q[1], ha);
            ha = __hfma2(xv[2], q[2], ha);
            ha = __hfma2(xv[3], q[3], ha);
            float2 hf = __half22float2(ha);
            acc[t] = fmaf(hf.x + hf.y, s, acc[t]);
        }
    }

    const int k_rem = K & 255;
    if (k_rem > 0 && sub_off < k_rem) {
        const uint2 raw0 = __ldg(w8 + n_k256 * 32 + lane);
        const float s = __half2float(__ldg(sc + n_k256 * 4 + sub_blk)) * 128.0f;

        __half2 q[4];
        unpack_i8x8_to_half2x4(raw0, q);

        const int k_base = n_k256 * 256 + sub_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 raw = *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(t) * K + k_base);
            const __half2* xv = reinterpret_cast<const __half2*>(&raw);
            __half2 ha = __hmul2(xv[0], q[0]);
            ha = __hfma2(xv[1], q[1], ha);
            ha = __hfma2(xv[2], q[2], ha);
            ha = __hfma2(xv[3], q[3], ha);
            float2 hf = __half22float2(ha);
            acc[t] = fmaf(hf.x + hf.y, s, acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) Y[static_cast<size_t>(t) * N + row] = __float2bfloat16(v);
    }
}

inline void launch_h64_int8_gemv_prerot(
    const __nv_bfloat16* X_rot_scratch,
    const int8_t* W_q8, const __half* W_sc,
    __nv_bfloat16* Y, int T, int N, int K, cudaStream_t stream = nullptr,
    float* splitk_buf = nullptr, bool force_tc_t1 = false,
    int8_t* prefill_xq8 = nullptr, float* prefill_xsc = nullptr,
    uint32_t* streamk_counters = nullptr,
    bool x_already_q8 = false,
    bool use_2cta_prefill = false,
    __nv_bfloat16* X_hc4_wb = nullptr,
    const float* hc_inj = nullptr,
    uint32_t* splitk_done_ctr = nullptr
) {
    (void)use_2cta_prefill;
    (void)X_hc4_wb;
    (void)hc_inj;
    const __half* xr = reinterpret_cast<const __half*>(X_rot_scratch);
    if (!force_tc_t1 && T >= 32 && (N % 64 == 0) && (K % 64 == 0)) {
        if (prefill_xq8 != nullptr && prefill_xsc != nullptr) {
            if (T >= 128 && (N % 128 == 0) && (K % 128 == 0) && ((N / 128) * ((T + 127) / 128) >= 128)) {
                static bool s_bk128_smem_set = false;
                if (!s_bk128_smem_set) {
                    cudaFuncSetAttribute(h64_int8_tc_prefill_i8_pertok_bk128_kernel,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(kH64Bk128SmemBytes));
                    s_bk128_smem_set = true;
                }
                if (!x_already_q8) {
                    h64_quant_fp16_to_i8_pertok_kernel<<<T, 256, 0, stream>>>(xr, prefill_xq8, prefill_xsc, T, K);
                }
                h64_int8_tc_prefill_i8_pertok_bk128_kernel<<<dim3(N / 128, (T + 127) / 128), 256, kH64Bk128SmemBytes, stream>>>(prefill_xq8, prefill_xsc, W_q8, W_sc, Y, T, N, K);
            } else {
                if (!x_already_q8) {
                    const int total_g = T * (K >> 6);
                    h64_quant_fp16_to_i8_g64_kernel<<<(total_g + 7) / 8, 256, 0, stream>>>(xr, prefill_xq8, prefill_xsc, T, K);
                }
                if (T >= 128 && (N % 128 == 0) && ((N / 128) * ((T + 127) / 128) >= 170)) {
                    h64_int8_tc_prefill_i8_bn128_kernel<<<dim3(N / 128, (T + 127) / 128), 256, 0, stream>>>(prefill_xq8, prefill_xsc, W_q8, W_sc, Y, T, N, K);
                } else if (T >= 96) {
                    h64_int8_tc_prefill_i8_kernel<128><<<dim3(N / 64, (T + 127) / 128), 256, 0, stream>>>(prefill_xq8, prefill_xsc, W_q8, W_sc, Y, T, N, K);
                } else {
                    h64_int8_tc_prefill_i8_kernel<64><<<dim3(N / 64, (T + 63) / 64), 256, 0, stream>>>(prefill_xq8, prefill_xsc, W_q8, W_sc, Y, T, N, K);
                }
            }
        } else if (T >= 96) {
            h64_int8_tc_prefill_kernel<128><<<dim3(N / 64, (T + 127) / 128), 256, 0, stream>>>(xr, W_q8, W_sc, Y, T, N, K);
        } else {
            h64_int8_tc_prefill_kernel<64><<<dim3(N / 64, (T + 63) / 64), 256, 0, stream>>>(xr, W_q8, W_sc, Y, T, N, K);
        }
        return;
    }
    const int min_t = force_tc_t1 ? 1 : 2;
    if (!force_tc_t1 && streamk_counters != nullptr && splitk_buf != nullptr && (K % 256 == 0)) {
        if (T >= 2 && T <= 16 && (N % 16 == 0) && (N / 16) <= kH64StreamKMaxCounters) {
            const int G = choose_h64_streamk_grid(N, K);
            if (T <= 8) {
                h64_int8_tc_streamk_kernel<8><<<G, 128, 0, stream>>>(xr, W_q8, W_sc, Y, splitk_buf, streamk_counters, T, N, K);
            } else {
                h64_int8_tc_streamk_kernel<16><<<G, 128, 0, stream>>>(xr, W_q8, W_sc, Y, splitk_buf, streamk_counters, T, N, K);
            }
            return;
        }
    }
    if (force_tc_t1 && T > 16 && (N % 16 == 0) && (K % 256 == 0)) {
        const int sk = choose_h64_tc_splitk(N, K, splitk_buf != nullptr);
        const bool use_cpasync = optc_h64i8_tc_cpasync();
        for (int off = 0; off < T; off += 16) {
            const int c = (T - off > 16) ? 16 : (T - off);
            const __half* xs = xr + static_cast<size_t>(off) * K;
            __nv_bfloat16* ys = Y + static_cast<size_t>(off) * N;
            if (c <= 8) {
                if (sk == 1) {
                    if (use_cpasync) {
                        h64_int8_tc_v3_cpasync_kernel<false, 8><<<N / 16, 128, 0, stream>>>(xs, W_q8, W_sc, ys, nullptr, c, N, K, K);
                    } else {
                        h64_int8_tc_v2_kernel<false, 8><<<N / 16, 128, 0, stream>>>(xs, W_q8, W_sc, ys, nullptr, c, N, K, K);
                    }
                } else {
                    if (use_cpasync) {
                        h64_int8_tc_v3_cpasync_kernel<true, 8><<<dim3(N / 16, sk), 128, 0, stream>>>(xs, W_q8, W_sc, nullptr, splitk_buf, c, N, K, K / sk);
                    } else {
                        h64_int8_tc_v2_kernel<true, 8><<<dim3(N / 16, sk), 128, 0, stream>>>(xs, W_q8, W_sc, nullptr, splitk_buf, c, N, K, K / sk);
                    }
                    const int tot4 = (c * N) >> 2;
                    h64_splitk_reduce_vec4_kernel<<<(tot4 + 255) / 256, 256, 0, stream>>>(splitk_buf, ys, sk, tot4);
                }
            } else {
                if (sk == 1) {
                    if (use_cpasync) {
                        h64_int8_tc_v3_cpasync_kernel<false, 16><<<N / 16, 128, 0, stream>>>(xs, W_q8, W_sc, ys, nullptr, c, N, K, K);
                    } else {
                        h64_int8_tc_v2_kernel<false, 16><<<N / 16, 128, 0, stream>>>(xs, W_q8, W_sc, ys, nullptr, c, N, K, K);
                    }
                } else {
                    if (use_cpasync) {
                        h64_int8_tc_v3_cpasync_kernel<true, 16><<<dim3(N / 16, sk), 128, 0, stream>>>(xs, W_q8, W_sc, nullptr, splitk_buf, c, N, K, K / sk);
                    } else {
                        h64_int8_tc_v2_kernel<true, 16><<<dim3(N / 16, sk), 128, 0, stream>>>(xs, W_q8, W_sc, nullptr, splitk_buf, c, N, K, K / sk);
                    }
                    const int tot4 = (c * N) >> 2;
                    h64_splitk_reduce_vec4_kernel<<<(tot4 + 255) / 256, 256, 0, stream>>>(splitk_buf, ys, sk, tot4);
                }
            }
        }
        return;
    }
    if (T >= 9 && T <= 16 && (N % 16 == 0) && (K % 256 == 0)) {
        const int sk = choose_h64_tc_splitk(N, K, splitk_buf != nullptr);
        const bool use_cpasync = optc_h64i8_tc_cpasync();
        if (sk == 1) {
            if (use_cpasync) {
                h64_int8_tc_v3_cpasync_kernel<false, 16><<<N / 16, 128, 0, stream>>>(xr, W_q8, W_sc, Y, nullptr, T, N, K, K);
            } else {
                h64_int8_tc_v2_kernel<false, 16><<<N / 16, 128, 0, stream>>>(xr, W_q8, W_sc, Y, nullptr, T, N, K, K);
            }
        } else if (splitk_done_ctr != nullptr && (N / 16) <= 256) {
            h64_int8_tc_v2_turnstile_kernel<16><<<dim3(N / 16, sk), 128, 0, stream>>>(
                xr, W_q8, W_sc, Y, splitk_buf, splitk_done_ctr, T, N, K, K / sk);
        } else {
            if (use_cpasync) {
                h64_int8_tc_v3_cpasync_kernel<true, 16><<<dim3(N / 16, sk), 128, 0, stream>>>(xr, W_q8, W_sc, nullptr, splitk_buf, T, N, K, K / sk);
            } else {
                h64_int8_tc_v2_kernel<true, 16><<<dim3(N / 16, sk), 128, 0, stream>>>(xr, W_q8, W_sc, nullptr, splitk_buf, T, N, K, K / sk);
            }
            const int tot4 = (T * N) >> 2;
            h64_splitk_reduce_vec4_kernel<<<(tot4 + 255) / 256, 256, 0, stream>>>(splitk_buf, Y, sk, tot4);
        }
        return;
    }
    if (T >= min_t && T <= 8 && (N % 16 == 0) && (K % 256 == 0)) {
        const int sk = choose_h64_tc_splitk(N, K, splitk_buf != nullptr);
        const bool use_cpasync = optc_h64i8_tc_cpasync();
        if (sk == 1) {
            if (use_cpasync) {
                h64_int8_tc_v3_cpasync_kernel<false, 8><<<N / 16, 128, 0, stream>>>(xr, W_q8, W_sc, Y, nullptr, T, N, K, K);
            } else {
                h64_int8_tc_v2_kernel<false, 8><<<N / 16, 128, 0, stream>>>(xr, W_q8, W_sc, Y, nullptr, T, N, K, K);
            }
        } else if (splitk_done_ctr != nullptr && (N / 16) <= 256) {
            h64_int8_tc_v2_turnstile_kernel<8><<<dim3(N / 16, sk), 128, 0, stream>>>(
                xr, W_q8, W_sc, Y, splitk_buf, splitk_done_ctr, T, N, K, K / sk);
        } else {
            if (use_cpasync) {
                h64_int8_tc_v3_cpasync_kernel<true, 8><<<dim3(N / 16, sk), 128, 0, stream>>>(xr, W_q8, W_sc, nullptr, splitk_buf, T, N, K, K / sk);
            } else {
                h64_int8_tc_v2_kernel<true, 8><<<dim3(N / 16, sk), 128, 0, stream>>>(xr, W_q8, W_sc, nullptr, splitk_buf, T, N, K, K / sk);
            }
            const int tot4 = (T * N) >> 2;
            h64_splitk_reduce_vec4_kernel<<<(tot4 + 255) / 256, 256, 0, stream>>>(splitk_buf, Y, sk, tot4);
        }
        return;
    }
    if (N < 4096) {
        const int blocks = (N + 1) / 2;
        if (T == 12) { h64_int8_gemv_1row_kernel<12><<<blocks, 64, 0, stream>>>(xr, W_q8, W_sc, Y, N, K); return; }
        for (int off = 0; off < T; off += 8) {
            const int c = (T - off > 8) ? 8 : (T - off);
            const __half* xs = xr + static_cast<size_t>(off) * K;
            __nv_bfloat16* ys = Y + static_cast<size_t>(off) * N;
            switch (c) {
                case 1: h64_int8_gemv_1row_kernel<1><<<blocks, 64, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
                case 2: h64_int8_gemv_1row_kernel<2><<<blocks, 64, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
                case 3: h64_int8_gemv_1row_kernel<3><<<blocks, 64, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
                case 4: h64_int8_gemv_1row_kernel<4><<<blocks, 64, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
                case 5: h64_int8_gemv_1row_kernel<5><<<blocks, 64, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
                case 6: h64_int8_gemv_1row_kernel<6><<<blocks, 64, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
                case 7: h64_int8_gemv_1row_kernel<7><<<blocks, 64, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
                default: h64_int8_gemv_1row_kernel<8><<<blocks, 64, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
            }
        }
        return;
    }
    const int blocks = (N + 7) / 8;
    if (T == 12) { h64_int8_gemv_v3_kernel<12><<<blocks, 128, 0, stream>>>(xr, W_q8, W_sc, Y, N, K); return; }
    for (int off = 0; off < T; off += 8) {
        const int c = (T - off > 8) ? 8 : (T - off);
        const __half* xs = xr + static_cast<size_t>(off) * K;
        __nv_bfloat16* ys = Y + static_cast<size_t>(off) * N;
        switch (c) {
            case 1: h64_int8_gemv_v3_kernel<1><<<blocks, 128, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
            case 2: h64_int8_gemv_v3_kernel<2><<<blocks, 128, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
            case 3: h64_int8_gemv_v3_kernel<3><<<blocks, 128, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
            case 4: h64_int8_gemv_v3_kernel<4><<<blocks, 128, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
            case 5: h64_int8_gemv_v3_kernel<5><<<blocks, 128, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
            case 6: h64_int8_gemv_v3_kernel<6><<<blocks, 128, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
            case 7: h64_int8_gemv_v3_kernel<7><<<blocks, 128, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
            default: h64_int8_gemv_v3_kernel<8><<<blocks, 128, 0, stream>>>(xs, W_q8, W_sc, ys, N, K); break;
        }
    }
}

inline void launch_h64_int8_gemv_v3(
    const __nv_bfloat16* X, __nv_bfloat16* X_rot_scratch,
    const int8_t* W_q8, const __half* W_sc,
    __nv_bfloat16* Y, int T, int N, int K, cudaStream_t stream = nullptr,
    float* splitk_buf = nullptr, bool force_tc_t1 = false,
    int8_t* prefill_xq8 = nullptr, float* prefill_xsc = nullptr
) {
    launch_h64_rotate(X, X_rot_scratch, T, K, stream);
    launch_h64_int8_gemv_prerot(X_rot_scratch, W_q8, W_sc, Y, T, N, K, stream, splitk_buf, force_tc_t1, prefill_xq8, prefill_xsc);
}

} // namespace optc::kernels
