#pragma once
// Option C Kernel #6 — `INT6-g32` 248,320-Vocab LM Head Kernel (q4dmtp-44 locked: beats FP8 KLD!)
//
// Packed split-plane 4b + 2b group-32 layout (zero unaligned bit shifts, 100% 128B/64B warp-coalesced):
//   - W_qlo: [V, H/8]  uint32_t (8 x 4-bit low nibbles; 32 lanes x 4B = 128B = 256 weights = 8 groups of 32!)
//   - W_qhi: [V, H/8]  uint16_t (8 x 2-bit high bits;   32 lanes x 2B =  64B = 256 weights)
//   - W_sc:  [V, H/32] __half   (FP16 scale per 32-weight group; 8 scales per 256 weights -> lane uses sc[lane >> 2])
//   - Total storage for V=248,320, H=2048: 412.6 MiB (6.50 bpw vs 1,017 MiB BF16 = 2.46x smaller & faster!)
//   - Works for BOTH Qwen4-35B (H=2048) AND Flash-Next-125B (H=2560 non-pow2!).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include "ptx_cache_hints.cuh"
#include "sampler.cuh"

namespace optc::kernels {

#ifndef OPTC_LMHEAD_R2_TOGGLE_DEFINED
#define OPTC_LMHEAD_R2_TOGGLE_DEFINED
// Wave R2 Blackwell sm_120a LM Head optimization toggle (default true; set OPTC_LMHEAD_R2=0 for baseline A/B)
inline bool& optc_lmhead_r2_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_LMHEAD_R2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_lmhead_r2() { return optc_lmhead_r2_state(); }
inline void optc_set_lmhead_r2(bool en) { optc_lmhead_r2_state() = en; }
#endif

#ifndef OPTC_LMHEAD_T16_V3_TOGGLE_DEFINED
#define OPTC_LMHEAD_T16_V3_TOGGLE_DEFINED
// Wave V3 Blackwell sm_120a BK=256 LDG.256 Persistent LM-Head (T=2..16, argmax & logits) toggle (default true)
inline bool& optc_lmhead_t16_v3_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_LMHEAD_T16_V3");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_lmhead_t16_v3() { return optc_lmhead_t16_v3_state(); }
inline void optc_set_lmhead_t16_v3(bool en) { optc_lmhead_t16_v3_state() = en; }
#endif

#ifndef OPTC_LM_HEAD_TAIL_Y4_TOGGLE_DEFINED
#define OPTC_LM_HEAD_TAIL_Y4_TOGGLE_DEFINED
// Wave Y4b Blackwell sm_120a LM-Head Tile-Tail Balance & Prefetch toggle (`OPTC_LM_HEAD_TAIL_Y4`, default ON = 1).
// Verified on RTX 5090 Cold-L2 (100% bit-exact vs V3, 0B spills, 10x Graph diff=0B):
//   V4_PREFETCH + balanced 1-wave grid (`lmh_y4_balanced_grid_1wave`, 162 CTAs for 1940 tiles):
//   - arg_only:    -10.21 us (T=8, 260.74 us, 99.2% roof), -8.22 us (T=16, 264.80 us, 97.7% roof)
//   - logits_only:  -4.16..-6.05 us (T=8, 98.0% roof),    -10.24 us (T=16, 277.12 us, 96.9% roof)
// Mode values:
//   0 = off (exact Wave V3 baseline)
//   1 = auto (default: V4_PREFETCH + balanced 1-wave grid across all paths & any H % 256 == 0)
//   2 = V4_PREFETCH (same as 1, explicit)
//   3 = V4_WARPBAL  (opt-in full-H pre-staged SMEM, zero K-loop sync, 16-row warp-balanced)
inline int& optc_lmhead_tail_y4_mode_state() {
    static int mode = []() -> int {
        const char* v = std::getenv("OPTC_LM_HEAD_TAIL_Y4");
        if (!v || !*v) return 1;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '3' && v[1] == '\0') return 3;
        return 1;
    }();
    return mode;
}
inline int  optc_lmhead_tail_y4_mode() { return optc_lmhead_tail_y4_mode_state(); }
inline bool optc_use_lmhead_tail_y4() { return optc_lmhead_tail_y4_mode_state() != 0; }
inline void optc_set_lmhead_tail_y4_mode(int m) { optc_lmhead_tail_y4_mode_state() = m; }
inline void optc_set_lmhead_tail_y4(bool en) { optc_lmhead_tail_y4_mode_state() = en ? 1 : 0; }
#endif

// Blackwell sm_120a L1::no_allocate + L2::evict_first streaming weight loads for INT6-g32 LM Head
// Ensures 413 MB of LM Head weights (W_qlo + W_qhi + W_sc) NEVER pollute L1 or the 96 MiB L2 cache!
// Note: deliberately omits L2::256B prefetch hint on strided row loads to avoid 2-4x over-fetch amplification.
__device__ __forceinline__ void lmh_r2_ldg_stream_256b_nopf(
    const void* ptr, uint64_t pol, uint4& lo_a, uint4& lo_b
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    (void)pol;
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    lo_a.x = static_cast<uint32_t>(r0);
    lo_a.y = static_cast<uint32_t>(r0 >> 32);
    lo_a.z = static_cast<uint32_t>(r1);
    lo_a.w = static_cast<uint32_t>(r1 >> 32);
    lo_b.x = static_cast<uint32_t>(r2);
    lo_b.y = static_cast<uint32_t>(r2 >> 32);
    lo_b.z = static_cast<uint32_t>(r3);
    lo_b.w = static_cast<uint32_t>(r3 >> 32);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    (void)pol;
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L1::no_allocate.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    lo_a.x = static_cast<uint32_t>(r0);
    lo_a.y = static_cast<uint32_t>(r0 >> 32);
    lo_a.z = static_cast<uint32_t>(r1);
    lo_a.w = static_cast<uint32_t>(r1 >> 32);
    lo_b.x = static_cast<uint32_t>(r2);
    lo_b.y = static_cast<uint32_t>(r2 >> 32);
    lo_b.z = static_cast<uint32_t>(r3);
    lo_b.w = static_cast<uint32_t>(r3 >> 32);
#else
    const auto* p = reinterpret_cast<const uint4*>(ptr);
    lo_a = ldg_stream_u4(p, pol);
    lo_b = ldg_stream_u4(p + 1, pol);
#endif
}

__device__ __forceinline__ uint4 lmh_r2_ldg_stream_na_u4(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return ldg_stream_u4(reinterpret_cast<const uint4*>(ptr), pol);
#endif
}

__device__ __forceinline__ uint32_t lmh_r2_ldg_stream_na_u32(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;\n"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return ldg_stream_u32(reinterpret_cast<const uint32_t*>(ptr), pol);
#endif
}

__device__ __forceinline__ uint16_t lmh_r2_ldg_stream_na_u16(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;\n"
                 : "=h"(v) : "l"(ptr), "l"(pol));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return v;
#else
    return ldg_stream_u16(reinterpret_cast<const uint16_t*>(ptr), pol);
#endif
}

__device__ __forceinline__ void lmh_r2_unpack8_int6_fp16(
    uint32_t lo, uint16_t hi, __half2 bias, __half2 (&q)[4]
) {
    {
        const uint32_t a0 = (lo & 0xFu) | ((hi & 0x3u) << 4);
        const uint32_t a1 = ((lo >> 4) & 0xFu) | (((hi >> 2) & 0x3u) << 4);
        const uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
        q[0] = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
    }
    {
        const uint32_t a0 = ((lo >> 8) & 0xFu) | (((hi >> 4) & 0x3u) << 4);
        const uint32_t a1 = ((lo >> 12) & 0xFu) | (((hi >> 6) & 0x3u) << 4);
        const uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
        q[1] = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
    }
    {
        const uint32_t a0 = ((lo >> 16) & 0xFu) | (((hi >> 8) & 0x3u) << 4);
        const uint32_t a1 = ((lo >> 20) & 0xFu) | (((hi >> 10) & 0x3u) << 4);
        const uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
        q[2] = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
    }
    {
        const uint32_t a0 = ((lo >> 24) & 0xFu) | (((hi >> 12) & 0x3u) << 4);
        const uint32_t a1 = ((lo >> 28) & 0xFu) | (((hi >> 14) & 0x3u) << 4);
        const uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
        q[3] = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
    }
}

// v2 Blackwell Roofline: 2-ROW-PER-WARP + FP16 magic-bias 0x6400 unpack + native FP16x2 __hfma2!
// Cuts L2 activation traffic in HALF & eliminates all scalar int->float / bf16->float2 conversions in inner loop!
template <int NT, bool CHECK_T = false>
__global__ void lm_head_int6_g32_kernel(
    const __nv_bfloat16* __restrict__ H_in, // [T_act, H] final normed hidden states (L2-hot: 16-64 KB!)
    const uint32_t* __restrict__ W_qlo,     // [V, H/8]
    const uint16_t* __restrict__ W_qhi,     // [V, H/8]
    const __half*   __restrict__ W_sc,      // [V, H/32]
    float*          __restrict__ Logits,    // [T_act, V] FP32 exact logits (for exact Leviathan / sampling!)
    int V,
    int H,
    int T_act = NT
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= V) return;
    const bool has_r1 = (row0 + 1) < V;
    const int row1 = has_r1 ? (row0 + 1) : row0;

    const int n_h256 = H >> 8;
    const int n_g32 = H >> 5;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const uint32_t* wlo0 = W_qlo + static_cast<size_t>(row0) * stride_w;
    const uint16_t* whi0 = W_qhi + static_cast<size_t>(row0) * stride_w;
    const __half*   sc0  = W_sc  + static_cast<size_t>(row0) * n_g32;
    const uint32_t* wlo1 = W_qlo + static_cast<size_t>(row1) * stride_w;
    const uint16_t* whi1 = W_qhi + static_cast<size_t>(row1) * stride_w;
    const __half*   sc1  = W_sc  + static_cast<size_t>(row1) * n_g32;

    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const int grp_in_256 = lane >> 2; // 0..7 (each group of 32 weights = 4 lanes x 8 weights/lane!)
    const int sub_off = lane * 8;
    const __half2 bias = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int h256 = 0; h256 < n_h256; ++h256) {
        const uint32_t lo0 = (NT > 1) ? ldg_stream_u32(wlo0 + h256 * 32 + lane, l2_pol) : __ldg(wlo0 + h256 * 32 + lane);
        const uint16_t hi0 = (NT > 1) ? ldg_stream_u16(whi0 + h256 * 32 + lane, l2_pol) : __ldg(whi0 + h256 * 32 + lane);
        const float s0 = __half2float(__ldg(sc0 + h256 * 8 + grp_in_256));
        const uint32_t lo1 = (NT > 1) ? ldg_stream_u32(wlo1 + h256 * 32 + lane, l2_pol) : __ldg(wlo1 + h256 * 32 + lane);
        const uint16_t hi1 = (NT > 1) ? ldg_stream_u16(whi1 + h256 * 32 + lane, l2_pol) : __ldg(whi1 + h256 * 32 + lane);
        const float s1 = __half2float(__ldg(sc1 + h256 * 8 + grp_in_256));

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

        const int k_base = h256 * 256 + sub_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if constexpr (CHECK_T) { if (t >= T_act) break; }
            const uint4 raw = *reinterpret_cast<const uint4*>(H_in + static_cast<size_t>(t) * H + k_base);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __half2 xv0 = __float22half2_rn(__bfloat1622float2(bv[0]));
            __half2 xv1 = __float22half2_rn(__bfloat1622float2(bv[1]));
            __half2 xv2 = __float22half2_rn(__bfloat1622float2(bv[2]));
            __half2 xv3 = __float22half2_rn(__bfloat1622float2(bv[3]));

            __half2 ha0 = __hmul2(xv0, q0[0]);
            ha0 = __hfma2(xv1, q0[1], ha0);
            ha0 = __hfma2(xv2, q0[2], ha0);
            ha0 = __hfma2(xv3, q0[3], ha0);
            float2 hf0 = __half22float2(ha0);
            acc0[t] = fmaf(hf0.x + hf0.y, s0, acc0[t]);

            __half2 ha1 = __hmul2(xv0, q1[0]);
            ha1 = __hfma2(xv1, q1[1], ha1);
            ha1 = __hfma2(xv2, q1[2], ha1);
            ha1 = __hfma2(xv3, q1[3], ha1);
            float2 hf1 = __half22float2(ha1);
            acc1[t] = fmaf(hf1.x + hf1.y, s1, acc1[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if constexpr (CHECK_T) { if (t >= T_act) break; }
        float v0 = acc0[t];
        float v1 = acc1[t];
        for (int o = 16; o > 0; o >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, o);
            v1 += __shfl_down_sync(0xffffffffu, v1, o);
        }
        if (lane == 0) {
            Logits[static_cast<size_t>(t) * V + row0] = v0;
            if (has_r1) Logits[static_cast<size_t>(t) * V + row1] = v1;
        }
    }
}

// v3 Blackwell Roofline (NT >= 8): 8-warp/CTA (16 rows/CTA) + SMEM BF16->FP16 activation staging!
// Amortizes BF16->FP16 conversion 8x across 16 output rows with compile-time constant LDS.128 offsets,
// zero inner-loop branches, 0 register spills, and 0 bit diffs vs v2!
template <int NT>
__global__ void lm_head_int6_g32_smem8w_kernel(
    const __nv_bfloat16* __restrict__ H_in, // [NT, H]
    const uint32_t* __restrict__ W_qlo,     // [V, H/8]
    const uint16_t* __restrict__ W_qhi,     // [V, H/8]
    const __half*   __restrict__ W_sc,      // [V, H/32]
    float*          __restrict__ Logits,    // [NT, V]
    int V,
    int H
) {
    constexpr int NWARPS = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NWARPS + warp) * 2;
    const bool valid_r0 = (row0 < V);
    const bool has_r1 = (row0 + 1) < V;
    const int safe_r0 = valid_r0 ? row0 : 0;
    const int row1 = has_r1 ? (row0 + 1) : safe_r0;

    const int n_h256 = H >> 8;
    const int n_g32 = H >> 5;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const uint32_t* wlo0 = W_qlo + static_cast<size_t>(safe_r0) * stride_w;
    const uint16_t* whi0 = W_qhi + static_cast<size_t>(safe_r0) * stride_w;
    const __half*   sc0  = W_sc  + static_cast<size_t>(safe_r0) * n_g32;
    const uint32_t* wlo1 = W_qlo + static_cast<size_t>(row1) * stride_w;
    const uint16_t* whi1 = W_qhi + static_cast<size_t>(row1) * stride_w;
    const __half*   sc1  = W_sc  + static_cast<size_t>(row1) * n_g32;

    // Single-buffered FP16 activation tile [NT][32] uint4 (4..8 KB SMEM, constant LDS.128 offsets, 0 bank conflicts)
    __shared__ uint4 sm_x[NT][32];

    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const int grp_in_256 = lane >> 2;
    const int sub_off = lane * 8;
    const __half2 bias = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int h256 = 0; h256 < n_h256; ++h256) {
        const int k_base = h256 * 256 + sub_off;

        #pragma unroll
        for (int t = warp; t < NT; t += NWARPS) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(H_in + static_cast<size_t>(t) * H + k_base));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint4 conv;
            auto* hv = reinterpret_cast<__half2*>(&conv);
            hv[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
            hv[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
            hv[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
            hv[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
            sm_x[t][lane] = conv;
        }

        const uint32_t lo0 = ldg_stream_u32(wlo0 + h256 * 32 + lane, l2_pol);
        const uint16_t hi0 = ldg_stream_u16(whi0 + h256 * 32 + lane, l2_pol);
        const float s0 = __half2float(__ldg(sc0 + h256 * 8 + grp_in_256));
        const uint32_t lo1 = ldg_stream_u32(wlo1 + h256 * 32 + lane, l2_pol);
        const uint16_t hi1 = ldg_stream_u16(whi1 + h256 * 32 + lane, l2_pol);
        const float s1 = __half2float(__ldg(sc1 + h256 * 8 + grp_in_256));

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

        __syncthreads();

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 xv_raw = sm_x[t][lane];
            const auto* xv = reinterpret_cast<const __half2*>(&xv_raw);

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

        __syncthreads();
    }

    if (!valid_r0) return;

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v0 = acc0[t];
        float v1 = acc1[t];
        for (int o = 16; o > 0; o >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, o);
            v1 += __shfl_down_sync(0xffffffffu, v1, o);
        }
        if (lane == 0) {
            Logits[static_cast<size_t>(t) * V + row0] = v0;
            if (has_r1) Logits[static_cast<size_t>(t) * V + row1] = v1;
        }
    }
}

// ============================================================================
// Wave R2 Blackwell sm_120a BK=256 LDG.256 Tensor-Core Batched LM Head!
//   - BM_CTA = 128 rows/CTA, 64 regs/thread, 0B register spills, 4 CTAs/SM!
//   - BK = 256 (8 iters for H=2048 -> 2x fewer barriers than TC v5!):
//       * W_qlo: 4 lanes/row x LDG.256 (32B/lane = 128B full cache line/row, L1::no_allocate.L2::evict_first)
//       * W_qhi: 4 lanes/row x LDG.128 (16B/lane =  64B/row, L1::no_allocate.L2::cache_hint)
//       * W_sc:  4 lanes/row x LDG.32  ( 4B/lane =  16B/row, 2 scales/lane -> ZERO warp shuffles!)
//   - Coalesced SMEM-transposed float4 Logit stores (eliminates 4x write-sector amplification!)
//   - Works for ANY H % 256 == 0 (H=2048 Qwen4-35B AND H=2560 Flash-Next-125B!)
// ============================================================================
template <int T_MAX>
__device__ __forceinline__ void lmh_r2_tc_load_x256(
    const __nv_bfloat16* __restrict__ H_in,
    uint2 (&sm_x_buf)[2][8][T_MAX + 1][4],
    int k_base,
    int H,
    int T_act,
    int tid
) {
    constexpr int TOTAL_U4 = T_MAX * 32; // 32 uint4 (256 elems) per token
    #pragma unroll
    for (int idx = tid; idx < TOTAL_U4; idx += 256) {
        const int t   = idx >> 5;
        const int c   = idx & 31; // 0..31 (8 weights per c)
        const int p   = c >> 3;   // 0..3 (which lane owns 64 weights)
        const int sub = c & 7;    // 0..7 (8-weight word within lane)
        uint2 u0 = make_uint2(0u, 0u);
        uint2 u1 = make_uint2(0u, 0u);
        if (t < T_act) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                H_in + static_cast<size_t>(t) * H + k_base + c * 8));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const __half2 h0 = __float22half2_rn(__bfloat1622float2(bv[0]));
            const __half2 h1 = __float22half2_rn(__bfloat1622float2(bv[1]));
            const __half2 h2 = __float22half2_rn(__bfloat1622float2(bv[2]));
            const __half2 h3 = __float22half2_rn(__bfloat1622float2(bv[3]));
            u0 = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1));
            u1 = make_uint2(*reinterpret_cast<const uint32_t*>(&h2),
                            *reinterpret_cast<const uint32_t*>(&h3));
        }
        sm_x_buf[0][sub][t][p] = u0;
        sm_x_buf[1][sub][t][p] = u1;
    }
}

__device__ __forceinline__ void lmh_r2_tc_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void lmh_r2_tc_unpack4_int6_scaled(
    uint32_t lo16, uint32_t hi8, __half2 s_h2, __half2 bias,
    uint32_t& out_p0, uint32_t& out_p1
) {
    const uint32_t p0 = 0x64006400u
                      | (lo16 & 0x000Fu)
                      | ((lo16 & 0x00F0u) << 12)
                      | ((hi8 & 0x0003u) << 4)
                      | ((hi8 & 0x000Cu) << 18);
    const __half2 h0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p0), bias), s_h2);
    out_p0 = *reinterpret_cast<const uint32_t*>(&h0);

    const uint32_t p1 = 0x64006400u
                      | ((lo16 >> 8) & 0x000Fu)
                      | ((lo16 & 0xF000u) << 4)
                      | (hi8 & 0x0030u)
                      | ((hi8 & 0x00C0u) << 14);
    const __half2 h1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p1), bias), s_h2);
    out_p1 = *reinterpret_cast<const uint32_t*>(&h1);
}

template <int T_MAX>
__global__ void __launch_bounds__(256, 4)
lm_head_int6_g32_r2_tc_bk256_kernel(
    const __nv_bfloat16* __restrict__ H_in,   // [T_act, H] BF16
    const uint32_t*      __restrict__ W_qlo,  // [V, H/8]
    const uint16_t*      __restrict__ W_qhi,  // [V, H/8]
    const __half*        __restrict__ W_sc,   // [V, H/32]
    float*               __restrict__ Logits, // [T_act, V] FP32
    int V,
    int H,
    int T_act
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int NWARPS  = 8;
    constexpr int BM_CTA  = NWARPS * 16; // 128 rows / CTA
    constexpr int N_TILES = T_MAX / 8;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int p    = lane & 3;  // 0..3

    union ShTcR2 {
        uint2 sm_x[2][2][8][T_MAX + 1][4]; // 9.2 KB (T_MAX=8) / 17.4 KB (T_MAX=16)
        float sh_ep[T_MAX][128];           // 4.0 KB (T_MAX=8) /  8.0 KB (T_MAX=16)
    };
    __shared__ alignas(16) ShTcR2 sh_buf;

    const int n_k256     = H >> 8;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const int n_g32       = H >> 5;
    const __half2 bias    = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int row_base = blockIdx.x * BM_CTA; row_base < V; row_base += gridDim.x * BM_CTA) {
        const int r0 = row_base + warp * 16 + g;
        const int r1 = r0 + 8;
        const int safe_r0 = (r0 < V) ? r0 : 0;
        const int safe_r1 = (r1 < V) ? r1 : 0;

        const uint32_t* wlo0 = W_qlo + static_cast<size_t>(safe_r0) * stride_w;
        const uint32_t* wlo1 = W_qlo + static_cast<size_t>(safe_r1) * stride_w;
        const uint16_t* whi0 = W_qhi + static_cast<size_t>(safe_r0) * stride_w;
        const uint16_t* whi1 = W_qhi + static_cast<size_t>(safe_r1) * stride_w;
        const __half*   sc0  = W_sc  + static_cast<size_t>(safe_r0) * n_g32;
        const __half*   sc1  = W_sc  + static_cast<size_t>(safe_r1) * n_g32;

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        // Prologue: stage X[0] and issue W[0] LDG.256/128/32 loads (no L2::256B over-fetch!) before barrier
        lmh_r2_tc_load_x256<T_MAX>(H_in, sh_buf.sm_x[0], 0, H, T_act, tid);
        uint4 lo0_a, lo0_b, lo1_a, lo1_b;
        lmh_r2_ldg_stream_256b_nopf(wlo0 + p * 8, l2_pol, lo0_a, lo0_b);
        lmh_r2_ldg_stream_256b_nopf(wlo1 + p * 8, l2_pol, lo1_a, lo1_b);
        uint4 hi0_u4 = lmh_r2_ldg_stream_na_u4(whi0 + p * 8, l2_pol);
        uint4 hi1_u4 = lmh_r2_ldg_stream_na_u4(whi1 + p * 8, l2_pol);
        uint32_t sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + p * 2, l2_pol);
        uint32_t sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + p * 2, l2_pol);
        __syncthreads();

        for (int k256 = 0; k256 < n_k256; ++k256) {
            const int cur_buf  = k256 & 1;
            const int next_buf = cur_buf ^ 1;
            if (k256 + 1 < n_k256) {
                lmh_r2_tc_load_x256<T_MAX>(H_in, sh_buf.sm_x[next_buf], (k256 + 1) * 256, H, T_act, tid);
            }

            const __half2 sc0_h2 = *reinterpret_cast<const __half2*>(&sc0_u32);
            const __half2 sc1_h2 = *reinterpret_cast<const __half2*>(&sc1_u32);
            const __half2 s0_a = __low2half2(sc0_h2);
            const __half2 s0_b = __high2half2(sc0_h2);
            const __half2 s1_a = __low2half2(sc1_h2);
            const __half2 s1_b = __high2half2(sc1_h2);

            const uint32_t lo0_w[8] = {lo0_a.x, lo0_a.y, lo0_a.z, lo0_a.w, lo0_b.x, lo0_b.y, lo0_b.z, lo0_b.w};
            const uint32_t lo1_w[8] = {lo1_a.x, lo1_a.y, lo1_a.z, lo1_a.w, lo1_b.x, lo1_b.y, lo1_b.z, lo1_b.w};
            const uint32_t hi0_w[8] = {
                hi0_u4.x, hi0_u4.x >> 16, hi0_u4.y, hi0_u4.y >> 16,
                hi0_u4.z, hi0_u4.z >> 16, hi0_u4.w, hi0_u4.w >> 16
            };
            const uint32_t hi1_w[8] = {
                hi1_u4.x, hi1_u4.x >> 16, hi1_u4.y, hi1_u4.y >> 16,
                hi1_u4.z, hi1_u4.z >> 16, hi1_u4.w, hi1_u4.w >> 16
            };

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const __half2 s0 = (sub < 4) ? s0_a : s0_b;
                const __half2 s1 = (sub < 4) ? s1_a : s1_b;
                const uint32_t wl0 = lo0_w[sub];
                const uint32_t wl1 = lo1_w[sub];
                const uint32_t wh0 = hi0_w[sub];
                const uint32_t wh1 = hi1_w[sub];

                // half = 0 (weights 0..3)
                {
                    uint32_t a0, a1, a2, a3;
                    lmh_r2_tc_unpack4_int6_scaled(wl0, wh0, s0, bias, a0, a2);
                    lmh_r2_tc_unpack4_int6_scaled(wl1, wh1, s1, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][0][sub][nt * 8 + g][p];
                        lmh_r2_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
                // half = 1 (weights 4..7)
                {
                    uint32_t a0, a1, a2, a3;
                    lmh_r2_tc_unpack4_int6_scaled(wl0 >> 16, wh0 >> 8, s0, bias, a0, a2);
                    lmh_r2_tc_unpack4_int6_scaled(wl1 >> 16, wh1 >> 8, s1, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][1][sub][nt * 8 + g][p];
                        lmh_r2_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
            }

            if (k256 + 1 < n_k256) {
                const int nk = k256 + 1;
                lmh_r2_ldg_stream_256b_nopf(wlo0 + nk * 32 + p * 8, l2_pol, lo0_a, lo0_b);
                lmh_r2_ldg_stream_256b_nopf(wlo1 + nk * 32 + p * 8, l2_pol, lo1_a, lo1_b);
                hi0_u4  = lmh_r2_ldg_stream_na_u4(whi0 + nk * 32 + p * 8, l2_pol);
                hi1_u4  = lmh_r2_ldg_stream_na_u4(whi1 + nk * 32 + p * 8, l2_pol);
                sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + nk * 8 + p * 2, l2_pol);
                sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + nk * 8 + p * 2, l2_pol);
                __syncthreads();
            }
        }

        // Coalesced SMEM-transposed float4 Logit epilogue (128B/warp contiguous stores!)
        __syncthreads();
        const int lr0 = warp * 16 + g;
        const int lr1 = lr0 + 8;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int t_even = nt * 8 + 2 * p;
            const int t_odd  = t_even + 1;
            if (t_even < T_act) {
                sh_buf.sh_ep[t_even][lr0] = acc[nt][0];
                sh_buf.sh_ep[t_even][lr1] = acc[nt][2];
            }
            if (t_odd < T_act) {
                sh_buf.sh_ep[t_odd][lr0] = acc[nt][1];
                sh_buf.sh_ep[t_odd][lr1] = acc[nt][3];
            }
        }
        __syncthreads();

        // 8 warps write up to T_act rows of 128 floats = 32 float4s per token!
        const bool full_128 = (row_base + 128 <= V);
        for (int t = warp; t < T_act; t += NWARPS) {
            float* dst = Logits + static_cast<size_t>(t) * V + row_base;
            if (full_128 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                reinterpret_cast<float4*>(dst)[lane] = reinterpret_cast<const float4*>(&sh_buf.sh_ep[t][0])[lane];
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int col = lane * 4 + i;
                    if (row_base + col < V) dst[col] = sh_buf.sh_ep[t][col];
                }
            }
        }
        if (row_base + gridDim.x * BM_CTA < V) {
            __syncthreads();
        }
    }
}

// Zero-SMEM 4-warp High-Occupancy Blackwell Roofline Kernel (0B spills, 48 warps/SM = 100% occ!)
// Fixes baseline's 3 flaws:
//   1) Streams ALL 3 weight planes (W_qlo, W_qhi, AND W_sc) with L1::no_allocate.L2::evict_first
//      (baseline used plain __ldg on W_sc = 30.3 MB L2 pollution, and skipped evict_first at T=1!)
//   2) Keeps H_in 100% resident in L1 (weights bypass L1 via L1::no_allocate!) with 0 barriers
//   3) Coalesced float2 Logit stores + supports T=1..8 (beats smem8w at T=8 with 0-ULP FP32 scaling!)
template <int NT>
__global__ void lm_head_int6_g32_r2_4w_fast_kernel(
    const __nv_bfloat16* __restrict__ H_in, // [NT, H]
    const uint32_t* __restrict__ W_qlo,     // [V, H/8]
    const uint16_t* __restrict__ W_qhi,     // [V, H/8]
    const __half*   __restrict__ W_sc,      // [V, H/32]
    float*          __restrict__ Logits,    // [NT, V]
    int V,
    int H
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= V) return;
    const bool has_r1 = (row0 + 1) < V;
    const int row1 = has_r1 ? (row0 + 1) : row0;

    const int n_h256 = H >> 8;
    const int n_g32  = H >> 5;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const uint32_t* wlo0 = W_qlo + static_cast<size_t>(row0) * stride_w;
    const uint16_t* whi0 = W_qhi + static_cast<size_t>(row0) * stride_w;
    const __half*   sc0  = W_sc  + static_cast<size_t>(row0) * n_g32;
    const uint32_t* wlo1 = W_qlo + static_cast<size_t>(row1) * stride_w;
    const uint16_t* whi1 = W_qhi + static_cast<size_t>(row1) * stride_w;
    const __half*   sc1  = W_sc  + static_cast<size_t>(row1) * n_g32;

    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const int grp_in_256 = lane >> 2;
    const int sub_off = lane * 8;
    const __half2 bias = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int h256 = 0; h256 < n_h256; ++h256) {
        const uint32_t lo0 = lmh_r2_ldg_stream_na_u32(wlo0 + h256 * 32 + lane, l2_pol);
        const uint16_t hi0 = lmh_r2_ldg_stream_na_u16(whi0 + h256 * 32 + lane, l2_pol);
        const uint16_t s0u = lmh_r2_ldg_stream_na_u16(sc0  + h256 * 8 + grp_in_256, l2_pol);
        const uint32_t lo1 = lmh_r2_ldg_stream_na_u32(wlo1 + h256 * 32 + lane, l2_pol);
        const uint16_t hi1 = lmh_r2_ldg_stream_na_u16(whi1 + h256 * 32 + lane, l2_pol);
        const uint16_t s1u = lmh_r2_ldg_stream_na_u16(sc1  + h256 * 8 + grp_in_256, l2_pol);
        const float s0 = __half2float(*reinterpret_cast<const __half*>(&s0u));
        const float s1 = __half2float(*reinterpret_cast<const __half*>(&s1u));

        __half2 q0[4], q1[4];
        lmh_r2_unpack8_int6_fp16(lo0, hi0, bias, q0);
        lmh_r2_unpack8_int6_fp16(lo1, hi1, bias, q1);

        const int k_base = h256 * 256 + sub_off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(H_in + static_cast<size_t>(t) * H + k_base));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const __half2 xv0 = __float22half2_rn(__bfloat1622float2(bv[0]));
            const __half2 xv1 = __float22half2_rn(__bfloat1622float2(bv[1]));
            const __half2 xv2 = __float22half2_rn(__bfloat1622float2(bv[2]));
            const __half2 xv3 = __float22half2_rn(__bfloat1622float2(bv[3]));

            __half2 ha0 = __hmul2(xv0, q0[0]);
            ha0 = __hfma2(xv1, q0[1], ha0);
            ha0 = __hfma2(xv2, q0[2], ha0);
            ha0 = __hfma2(xv3, q0[3], ha0);
            const float2 hf0 = __half22float2(ha0);
            acc0[t] = fmaf(hf0.x + hf0.y, s0, acc0[t]);

            __half2 ha1 = __hmul2(xv0, q1[0]);
            ha1 = __hfma2(xv1, q1[1], ha1);
            ha1 = __hfma2(xv2, q1[2], ha1);
            ha1 = __hfma2(xv3, q1[3], ha1);
            const float2 hf1 = __half22float2(ha1);
            acc1[t] = fmaf(hf1.x + hf1.y, s1, acc1[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v0 = acc0[t];
        float v1 = acc1[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, o);
            v1 += __shfl_down_sync(0xffffffffu, v1, o);
        }
        if (lane == 0) {
            float* dst = Logits + static_cast<size_t>(t) * V + row0;
            if (has_r1 && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
                *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
            } else {
                dst[0] = v0;
                if (has_r1) dst[1] = v1;
            }
        }
    }
}

// ============================================================================
// Wave V3 Blackwell sm_120a Persistent BK=256 LDG.256 TC LM-Head (`OPTC_LMHEAD_T16_V3`)
//   - Upgrades BOTH `launch_lm_head_int6_g32_tc_batch` (eliminates old v5 BK=128 +81 us T=16 cliff!)
//     AND `launch_lm_head_int6_g32` (`T=6..16` logits) to 1,500+ GB/s with 0B register spills!
//   - Hardware `cvt.rn.satfinite.f16x2.f32` X staging, `LDG.256` (`L1::no_allocate.L2::evict_first`),
//     0 scale warp shuffles, persistent 170/340-CTA grid (minimal H_in L2 reloads), `st.global.cs.v4.f32`
//     streaming logit stores, and optional fused warp+CTA argmax (zero 16 MB logit write when argmax_only!).
// ============================================================================
__device__ __forceinline__ uint32_t lmh_v3_bf16x2_to_f16x2_satf_u32(uint32_t b2_u32) {
    const float f0 = __uint_as_float(b2_u32 << 16);
    const float f1 = __uint_as_float(b2_u32 & 0xFFFF0000u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t h2_u32;
    asm("cvt.rn.satfinite.f16x2.f32 %0, %2, %1;\n" : "=r"(h2_u32) : "f"(f0), "f"(f1));
    return h2_u32;
#else
    const __half2 h2 = __floats2half2_rn(fmaxf(-65504.0f, fminf(65504.0f, f0)),
                                         fmaxf(-65504.0f, fminf(65504.0f, f1)));
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

template <int T_MAX>
__device__ __forceinline__ void lmh_v3_tc_load_x256_satf(
    const __nv_bfloat16* __restrict__ H_in,
    uint2 (&sm_x_buf)[2][8][T_MAX + 1][4],
    int k_base,
    int H,
    int T_act,
    int tid
) {
    constexpr int TOTAL_U4 = T_MAX * 32;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_U4; idx += 256) {
        const int t   = idx >> 5;
        const int c   = idx & 31;
        const int p   = c >> 3;
        const int sub = c & 7;
        uint2 u0 = make_uint2(0u, 0u);
        uint2 u1 = make_uint2(0u, 0u);
        if (t < T_act) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                H_in + static_cast<size_t>(t) * H + k_base + c * 8));
            u0.x = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.x);
            u0.y = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.y);
            u1.x = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.z);
            u1.y = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.w);
        }
        sm_x_buf[0][sub][t][p] = u0;
        sm_x_buf[1][sub][t][p] = u1;
    }
}

template <int T_MAX, bool FUSE_ARGMAX, bool WRITE_LOGITS>
__global__ void __launch_bounds__(256, (T_MAX >= 16 && FUSE_ARGMAX && WRITE_LOGITS) ? 3 : 4)
lm_head_int6_g32_v3_tc_bk256_kernel(
    const __nv_bfloat16* __restrict__ H_in,          // [T_act, H] BF16
    const uint32_t*      __restrict__ W_qlo,         // [V, H/8]
    const uint16_t*      __restrict__ W_qhi,         // [V, H/8]
    const __half*        __restrict__ W_sc,          // [V, H/32]
    float*               __restrict__ Logits,        // [T_act, V] FP32 (nullable iff !WRITE_LOGITS)
    float*               __restrict__ block_max_val, // [gridDim.x, T_act] (nullable iff !FUSE_ARGMAX)
    int32_t*             __restrict__ block_max_idx, // [gridDim.x, T_act] (nullable iff !FUSE_ARGMAX)
    int V,
    int H,
    int T_act
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int NWARPS  = 8;
    constexpr int BM_CTA  = NWARPS * 16; // 128 vocab rows / CTA
    constexpr int N_TILES = T_MAX / 8;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int p    = lane & 3;

    union ShTcV3 {
        uint2 sm_x[2][2][8][T_MAX + 1][4];
        float sh_ep[WRITE_LOGITS ? T_MAX : 1][WRITE_LOGITS ? 128 : 1];
    };
    __shared__ alignas(16) ShTcV3 sh_buf;
    __shared__ float   sh_best_v[FUSE_ARGMAX ? NWARPS : 1][FUSE_ARGMAX ? T_MAX : 1];
    __shared__ int32_t sh_best_i[FUSE_ARGMAX ? NWARPS : 1][FUSE_ARGMAX ? T_MAX : 1];

    if constexpr (FUSE_ARGMAX) {
        #pragma unroll
        for (int i = tid; i < NWARPS * T_MAX; i += 256) {
            sh_best_v[0][i] = -3.402823466e+38f;
            sh_best_i[0][i] = 0x7fffffff;
        }
    }

    const int n_k256      = H >> 8;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const int n_g32       = H >> 5;
    const __half2 bias    = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int row_base = static_cast<int>(blockIdx.x) * BM_CTA; row_base < V; row_base += static_cast<int>(gridDim.x) * BM_CTA) {
        const uint32_t *wlo0, *wlo1;
        const uint16_t *whi0, *whi1;
        const __half   *sc0,  *sc1;
        {
            const int r0 = row_base + warp * 16 + g;
            const int r1 = r0 + 8;
            const size_t s0 = static_cast<size_t>((r0 < V) ? r0 : 0);
            const size_t s1 = static_cast<size_t>((r1 < V) ? r1 : 0);
            wlo0 = W_qlo + s0 * stride_w;
            wlo1 = W_qlo + s1 * stride_w;
            whi0 = W_qhi + s0 * stride_w;
            whi1 = W_qhi + s1 * stride_w;
            sc0  = W_sc  + s0 * n_g32;
            sc1  = W_sc  + s1 * n_g32;
        }

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        lmh_v3_tc_load_x256_satf<T_MAX>(H_in, sh_buf.sm_x[0], 0, H, T_act, tid);
        uint4 lo0_a, lo0_b, lo1_a, lo1_b;
        lmh_r2_ldg_stream_256b_nopf(wlo0 + p * 8, l2_pol, lo0_a, lo0_b);
        lmh_r2_ldg_stream_256b_nopf(wlo1 + p * 8, l2_pol, lo1_a, lo1_b);
        uint4 hi0_u4     = lmh_r2_ldg_stream_na_u4(whi0 + p * 8, l2_pol);
        uint4 hi1_u4     = lmh_r2_ldg_stream_na_u4(whi1 + p * 8, l2_pol);
        uint32_t sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + p * 2, l2_pol);
        uint32_t sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + p * 2, l2_pol);
        __syncthreads();

        for (int k256 = 0; k256 < n_k256; ++k256) {
            const int cur_buf  = k256 & 1;
            const int next_buf = cur_buf ^ 1;
            if (k256 + 1 < n_k256) {
                lmh_v3_tc_load_x256_satf<T_MAX>(H_in, sh_buf.sm_x[next_buf], (k256 + 1) * 256, H, T_act, tid);
            }

            const __half2 sc0_h2 = *reinterpret_cast<const __half2*>(&sc0_u32);
            const __half2 sc1_h2 = *reinterpret_cast<const __half2*>(&sc1_u32);
            const __half2 s0_a = __low2half2(sc0_h2);
            const __half2 s0_b = __high2half2(sc0_h2);
            const __half2 s1_a = __low2half2(sc1_h2);
            const __half2 s1_b = __high2half2(sc1_h2);

            const uint32_t lo0_w[8] = {lo0_a.x, lo0_a.y, lo0_a.z, lo0_a.w, lo0_b.x, lo0_b.y, lo0_b.z, lo0_b.w};
            const uint32_t lo1_w[8] = {lo1_a.x, lo1_a.y, lo1_a.z, lo1_a.w, lo1_b.x, lo1_b.y, lo1_b.z, lo1_b.w};
            const uint32_t hi0_w[8] = {
                hi0_u4.x, hi0_u4.x >> 16, hi0_u4.y, hi0_u4.y >> 16,
                hi0_u4.z, hi0_u4.z >> 16, hi0_u4.w, hi0_u4.w >> 16
            };
            const uint32_t hi1_w[8] = {
                hi1_u4.x, hi1_u4.x >> 16, hi1_u4.y, hi1_u4.y >> 16,
                hi1_u4.z, hi1_u4.z >> 16, hi1_u4.w, hi1_u4.w >> 16
            };

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const __half2 s0   = (sub < 4) ? s0_a : s0_b;
                const __half2 s1   = (sub < 4) ? s1_a : s1_b;
                const uint32_t wl0 = lo0_w[sub];
                const uint32_t wl1 = lo1_w[sub];
                const uint32_t wh0 = hi0_w[sub];
                const uint32_t wh1 = hi1_w[sub];
                {
                    uint32_t a0, a1, a2, a3;
                    lmh_r2_tc_unpack4_int6_scaled(wl0, wh0, s0, bias, a0, a2);
                    lmh_r2_tc_unpack4_int6_scaled(wl1, wh1, s1, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][0][sub][nt * 8 + g][p];
                        lmh_r2_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
                {
                    uint32_t a0, a1, a2, a3;
                    lmh_r2_tc_unpack4_int6_scaled(wl0 >> 16, wh0 >> 8, s0, bias, a0, a2);
                    lmh_r2_tc_unpack4_int6_scaled(wl1 >> 16, wh1 >> 8, s1, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][1][sub][nt * 8 + g][p];
                        lmh_r2_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
            }

            if (k256 + 1 < n_k256) {
                const int nk = k256 + 1;
                lmh_r2_ldg_stream_256b_nopf(wlo0 + nk * 32 + p * 8, l2_pol, lo0_a, lo0_b);
                lmh_r2_ldg_stream_256b_nopf(wlo1 + nk * 32 + p * 8, l2_pol, lo1_a, lo1_b);
                hi0_u4  = lmh_r2_ldg_stream_na_u4(whi0 + nk * 32 + p * 8, l2_pol);
                hi1_u4  = lmh_r2_ldg_stream_na_u4(whi1 + nk * 32 + p * 8, l2_pol);
                sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + nk * 8 + p * 2, l2_pol);
                sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + nk * 8 + p * 2, l2_pol);
                __syncthreads();
            }
        }

        int rb_ep = row_base;
        asm volatile("" : "+r"(rb_ep));
        const int r0 = rb_ep + warp * 16 + g;
        const int r1 = r0 + 8;
        const bool valid0 = (r0 < V);
        const bool valid1 = (r1 < V);

        if constexpr (FUSE_ARGMAX) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int t_even = nt * 8 + 2 * p;
                const int t_odd  = t_even + 1;

                float   ve = valid0 ? acc[nt][0] : -3.402823466e+38f;
                int32_t ie = valid0 ? r0 : 0x7fffffff;
                if (valid1) {
                    const float v1 = acc[nt][2];
                    if (v1 > ve || (v1 == ve && r1 < ie)) { ve = v1; ie = r1; }
                }

                float   vo = valid0 ? acc[nt][1] : -3.402823466e+38f;
                int32_t io = valid0 ? r0 : 0x7fffffff;
                if (valid1) {
                    const float v1 = acc[nt][3];
                    if (v1 > vo || (v1 == vo && r1 < io)) { vo = v1; io = r1; }
                }

                #pragma unroll
                for (int o = 16; o >= 4; o >>= 1) {
                    const float   ove = __shfl_down_sync(0xffffffffu, ve, o);
                    const int32_t oie = __shfl_down_sync(0xffffffffu, ie, o);
                    if (ove > ve || (ove == ve && oie < ie)) { ve = ove; ie = oie; }

                    const float   ovo = __shfl_down_sync(0xffffffffu, vo, o);
                    const int32_t oio = __shfl_down_sync(0xffffffffu, io, o);
                    if (ovo > vo || (ovo == vo && oio < io)) { vo = ovo; io = oio; }
                }

                if (g == 0) {
                    if (t_even < T_act) {
                        const float   bv = sh_best_v[warp][t_even];
                        const int32_t bi = sh_best_i[warp][t_even];
                        if (ve > bv || (ve == bv && ie < bi)) {
                            sh_best_v[warp][t_even] = ve;
                            sh_best_i[warp][t_even] = ie;
                        }
                    }
                    if (t_odd < T_act) {
                        const float   bv = sh_best_v[warp][t_odd];
                        const int32_t bi = sh_best_i[warp][t_odd];
                        if (vo > bv || (vo == bv && io < bi)) {
                            sh_best_v[warp][t_odd] = vo;
                            sh_best_i[warp][t_odd] = io;
                        }
                    }
                }
            }
        }

        if constexpr (WRITE_LOGITS) {
            __syncthreads();
            const int lr0 = warp * 16 + g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int t_even = nt * 8 + 2 * p;
                const int t_odd  = t_even + 1;
                if (t_even < T_act) {
                    sh_buf.sh_ep[t_even][lr0] = acc[nt][0];
                    sh_buf.sh_ep[t_even][lr1] = acc[nt][2];
                }
                if (t_odd < T_act) {
                    sh_buf.sh_ep[t_odd][lr0] = acc[nt][1];
                    sh_buf.sh_ep[t_odd][lr1] = acc[nt][3];
                }
            }
            __syncthreads();
            const bool full_128 = (rb_ep + 128 <= V);
            for (int t = warp; t < T_act; t += NWARPS) {
                float* dst = Logits + static_cast<size_t>(t) * V + rb_ep;
                if (full_128 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    const float4 v = reinterpret_cast<const float4*>(&sh_buf.sh_ep[t][0])[lane];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                                 :: "l"(dst + lane * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
                    reinterpret_cast<float4*>(dst)[lane] = v;
#endif
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int col = lane * 4 + i;
                        if (rb_ep + col < V) dst[col] = sh_buf.sh_ep[t][col];
                    }
                }
            }
        }

        if (row_base + static_cast<int>(gridDim.x) * BM_CTA < V) {
            __syncthreads();
        }
    }

    if constexpr (FUSE_ARGMAX) {
        __syncthreads();
        if (tid < T_act) {
            float   bv = sh_best_v[0][tid];
            int32_t bi = sh_best_i[0][tid];
            #pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                const float   wv = sh_best_v[w][tid];
                const int32_t wi = sh_best_i[w][tid];
                if (wv > bv || (wv == bv && wi < bi)) { bv = wv; bi = wi; }
            }
            const size_t out_off = static_cast<size_t>(blockIdx.x) * T_act + tid;
            block_max_val[out_off] = bv;
            block_max_idx[out_off] = bi;
        }
    }
}

// ============================================================================
// Wave Y4b — Blackwell sm_120a LM-Head Tile-Tail Balance & Weight-Prefetch Kernels
//   1) `lm_head_int6_g32_y4_prefetch_bk256_kernel`:
//      - Streaming sm_x[2] (works for ANY H % 256 == 0, fits 2 CTAs/SM for T=8 & T=16)
//      - `__launch_bounds__(256, 2)` (128 regs/thread, 0B spills)
//      - 1-step-ahead register weight prefetch: issues k256+1 LDG.256/128/32 loads BEFORE
//        k256 unpack+MMA so weight HBM latency overlaps tensor-core execution.
//   2) `lm_head_int6_g32_y4_warpbal_bk256_kernel` (H == 2048):
//      - Pre-stages all 8 K-chunks of H_in into SMEM ONCE per CTA -> ZERO H_in reloads and
//        ZERO `__syncthreads()` inside the K-loop or between tiles!
//      - Warp-major 16-row tile stride (`warp * gridDim.x + blockIdx.x`): reduces 170-SM
//        imbalance from 12 vs 11 (+9.1%, 100 SMs idle on tail) to 92 vs 91 (+1.1%, all 170 SMs active).
//      - 1-step-ahead + cross-tile (k=7 -> next tile k=0) register weight prefetch.
//      - 100% bit-exact with `lm_head_int6_g32_v3_tc_bk256_kernel` (identical satf + unpack + MMA order).
// ============================================================================
template <int T_MAX, bool FUSE_ARGMAX, bool WRITE_LOGITS>
__global__ void __launch_bounds__(256, 2)
lm_head_int6_g32_y4_prefetch_bk256_kernel(
    const __nv_bfloat16* __restrict__ H_in,          // [T_act, H] BF16
    const uint32_t*      __restrict__ W_qlo,         // [V, H/8]
    const uint16_t*      __restrict__ W_qhi,         // [V, H/8]
    const __half*        __restrict__ W_sc,          // [V, H/32]
    float*               __restrict__ Logits,        // [T_act, V] FP32 (nullable iff !WRITE_LOGITS)
    float*               __restrict__ block_max_val, // [gridDim.x, T_act] (nullable iff !FUSE_ARGMAX)
    int32_t*             __restrict__ block_max_idx, // [gridDim.x, T_act] (nullable iff !FUSE_ARGMAX)
    int V,
    int H,
    int T_act
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int NWARPS  = 8;
    constexpr int BM_CTA  = NWARPS * 16; // 128 vocab rows / CTA
    constexpr int N_TILES = T_MAX / 8;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int p    = lane & 3;

    union ShTcY4 {
        uint2 sm_x[2][2][8][T_MAX + 1][4];
        float sh_ep[WRITE_LOGITS ? T_MAX : 1][WRITE_LOGITS ? 128 : 1];
    };
    __shared__ alignas(16) ShTcY4 sh_buf;
    __shared__ float   sh_best_v[FUSE_ARGMAX ? NWARPS : 1][FUSE_ARGMAX ? T_MAX : 1];
    __shared__ int32_t sh_best_i[FUSE_ARGMAX ? NWARPS : 1][FUSE_ARGMAX ? T_MAX : 1];

    if constexpr (FUSE_ARGMAX) {
        #pragma unroll
        for (int i = tid; i < NWARPS * T_MAX; i += 256) {
            sh_best_v[0][i] = -3.402823466e+38f;
            sh_best_i[0][i] = 0x7fffffff;
        }
    }

    const int n_k256      = H >> 8;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const int n_g32       = H >> 5;
    const __half2 bias    = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int row_base = static_cast<int>(blockIdx.x) * BM_CTA; row_base < V; row_base += static_cast<int>(gridDim.x) * BM_CTA) {
        const uint32_t *wlo0, *wlo1;
        const uint16_t *whi0, *whi1;
        const __half   *sc0,  *sc1;
        {
            const int r0 = row_base + warp * 16 + g;
            const int r1 = r0 + 8;
            const size_t s0 = static_cast<size_t>((r0 < V) ? r0 : 0);
            const size_t s1 = static_cast<size_t>((r1 < V) ? r1 : 0);
            wlo0 = W_qlo + s0 * stride_w;
            wlo1 = W_qlo + s1 * stride_w;
            whi0 = W_qhi + s0 * stride_w;
            whi1 = W_qhi + s1 * stride_w;
            sc0  = W_sc  + s0 * n_g32;
            sc1  = W_sc  + s1 * n_g32;
        }

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        lmh_v3_tc_load_x256_satf<T_MAX>(H_in, sh_buf.sm_x[0], 0, H, T_act, tid);
        uint4 lo0_a, lo0_b, lo1_a, lo1_b;
        lmh_r2_ldg_stream_256b_nopf(wlo0 + p * 8, l2_pol, lo0_a, lo0_b);
        lmh_r2_ldg_stream_256b_nopf(wlo1 + p * 8, l2_pol, lo1_a, lo1_b);
        uint4 hi0_u4     = lmh_r2_ldg_stream_na_u4(whi0 + p * 8, l2_pol);
        uint4 hi1_u4     = lmh_r2_ldg_stream_na_u4(whi1 + p * 8, l2_pol);
        uint32_t sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + p * 2, l2_pol);
        uint32_t sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + p * 2, l2_pol);
        __syncthreads();

        for (int k256 = 0; k256 < n_k256; ++k256) {
            const int cur_buf  = k256 & 1;
            const int next_buf = cur_buf ^ 1;
            uint4 n_lo0_a, n_lo0_b, n_lo1_a, n_lo1_b, n_hi0_u4, n_hi1_u4;
            uint32_t n_sc0_u32 = 0u, n_sc1_u32 = 0u;
            if (k256 + 1 < n_k256) {
                const int nk = k256 + 1;
                lmh_r2_ldg_stream_256b_nopf(wlo0 + nk * 32 + p * 8, l2_pol, n_lo0_a, n_lo0_b);
                lmh_r2_ldg_stream_256b_nopf(wlo1 + nk * 32 + p * 8, l2_pol, n_lo1_a, n_lo1_b);
                n_hi0_u4  = lmh_r2_ldg_stream_na_u4(whi0 + nk * 32 + p * 8, l2_pol);
                n_hi1_u4  = lmh_r2_ldg_stream_na_u4(whi1 + nk * 32 + p * 8, l2_pol);
                n_sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + nk * 8 + p * 2, l2_pol);
                n_sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + nk * 8 + p * 2, l2_pol);
                lmh_v3_tc_load_x256_satf<T_MAX>(H_in, sh_buf.sm_x[next_buf], nk * 256, H, T_act, tid);
            }

            const __half2 sc0_h2 = *reinterpret_cast<const __half2*>(&sc0_u32);
            const __half2 sc1_h2 = *reinterpret_cast<const __half2*>(&sc1_u32);
            const __half2 s0_a = __low2half2(sc0_h2);
            const __half2 s0_b = __high2half2(sc0_h2);
            const __half2 s1_a = __low2half2(sc1_h2);
            const __half2 s1_b = __high2half2(sc1_h2);

            const uint32_t lo0_w[8] = {lo0_a.x, lo0_a.y, lo0_a.z, lo0_a.w, lo0_b.x, lo0_b.y, lo0_b.z, lo0_b.w};
            const uint32_t lo1_w[8] = {lo1_a.x, lo1_a.y, lo1_a.z, lo1_a.w, lo1_b.x, lo1_b.y, lo1_b.z, lo1_b.w};
            const uint32_t hi0_w[8] = {
                hi0_u4.x, hi0_u4.x >> 16, hi0_u4.y, hi0_u4.y >> 16,
                hi0_u4.z, hi0_u4.z >> 16, hi0_u4.w, hi0_u4.w >> 16
            };
            const uint32_t hi1_w[8] = {
                hi1_u4.x, hi1_u4.x >> 16, hi1_u4.y, hi1_u4.y >> 16,
                hi1_u4.z, hi1_u4.z >> 16, hi1_u4.w, hi1_u4.w >> 16
            };

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const __half2 s0   = (sub < 4) ? s0_a : s0_b;
                const __half2 s1   = (sub < 4) ? s1_a : s1_b;
                const uint32_t wl0 = lo0_w[sub];
                const uint32_t wl1 = lo1_w[sub];
                const uint32_t wh0 = hi0_w[sub];
                const uint32_t wh1 = hi1_w[sub];
                {
                    uint32_t a0, a1, a2, a3;
                    lmh_r2_tc_unpack4_int6_scaled(wl0, wh0, s0, bias, a0, a2);
                    lmh_r2_tc_unpack4_int6_scaled(wl1, wh1, s1, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][0][sub][nt * 8 + g][p];
                        lmh_r2_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
                {
                    uint32_t a0, a1, a2, a3;
                    lmh_r2_tc_unpack4_int6_scaled(wl0 >> 16, wh0 >> 8, s0, bias, a0, a2);
                    lmh_r2_tc_unpack4_int6_scaled(wl1 >> 16, wh1 >> 8, s1, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][1][sub][nt * 8 + g][p];
                        lmh_r2_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
            }

            if (k256 + 1 < n_k256) {
                lo0_a   = n_lo0_a;
                lo0_b   = n_lo0_b;
                lo1_a   = n_lo1_a;
                lo1_b   = n_lo1_b;
                hi0_u4  = n_hi0_u4;
                hi1_u4  = n_hi1_u4;
                sc0_u32 = n_sc0_u32;
                sc1_u32 = n_sc1_u32;
                __syncthreads();
            }
        }

        int rb_ep = row_base;
        asm volatile("" : "+r"(rb_ep));
        const int r0 = rb_ep + warp * 16 + g;
        const int r1 = r0 + 8;
        const bool valid0 = (r0 < V);
        const bool valid1 = (r1 < V);

        if constexpr (FUSE_ARGMAX) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int t_even = nt * 8 + 2 * p;
                const int t_odd  = t_even + 1;

                float   ve = valid0 ? acc[nt][0] : -3.402823466e+38f;
                int32_t ie = valid0 ? r0 : 0x7fffffff;
                if (valid1) {
                    const float v1 = acc[nt][2];
                    if (v1 > ve || (v1 == ve && r1 < ie)) { ve = v1; ie = r1; }
                }

                float   vo = valid0 ? acc[nt][1] : -3.402823466e+38f;
                int32_t io = valid0 ? r0 : 0x7fffffff;
                if (valid1) {
                    const float v1 = acc[nt][3];
                    if (v1 > vo || (v1 == vo && r1 < io)) { vo = v1; io = r1; }
                }

                #pragma unroll
                for (int o = 16; o >= 4; o >>= 1) {
                    const float   ove = __shfl_down_sync(0xffffffffu, ve, o);
                    const int32_t oie = __shfl_down_sync(0xffffffffu, ie, o);
                    if (ove > ve || (ove == ve && oie < ie)) { ve = ove; ie = oie; }

                    const float   ovo = __shfl_down_sync(0xffffffffu, vo, o);
                    const int32_t oio = __shfl_down_sync(0xffffffffu, io, o);
                    if (ovo > vo || (ovo == vo && oio < io)) { vo = ovo; io = oio; }
                }

                if (g == 0) {
                    if (t_even < T_act) {
                        const float   bv = sh_best_v[warp][t_even];
                        const int32_t bi = sh_best_i[warp][t_even];
                        if (ve > bv || (ve == bv && ie < bi)) {
                            sh_best_v[warp][t_even] = ve;
                            sh_best_i[warp][t_even] = ie;
                        }
                    }
                    if (t_odd < T_act) {
                        const float   bv = sh_best_v[warp][t_odd];
                        const int32_t bi = sh_best_i[warp][t_odd];
                        if (vo > bv || (vo == bv && io < bi)) {
                            sh_best_v[warp][t_odd] = vo;
                            sh_best_i[warp][t_odd] = io;
                        }
                    }
                }
            }
        }

        if constexpr (WRITE_LOGITS) {
            __syncthreads();
            const int lr0 = warp * 16 + g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int t_even = nt * 8 + 2 * p;
                const int t_odd  = t_even + 1;
                if (t_even < T_act) {
                    sh_buf.sh_ep[t_even][lr0] = acc[nt][0];
                    sh_buf.sh_ep[t_even][lr1] = acc[nt][2];
                }
                if (t_odd < T_act) {
                    sh_buf.sh_ep[t_odd][lr0] = acc[nt][1];
                    sh_buf.sh_ep[t_odd][lr1] = acc[nt][3];
                }
            }
            __syncthreads();
            const bool full_128 = (rb_ep + 128 <= V);
            for (int t = warp; t < T_act; t += NWARPS) {
                float* dst = Logits + static_cast<size_t>(t) * V + rb_ep;
                if (full_128 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    const float4 v = reinterpret_cast<const float4*>(&sh_buf.sh_ep[t][0])[lane];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                                 :: "l"(dst + lane * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
                    reinterpret_cast<float4*>(dst)[lane] = v;
#endif
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int col = lane * 4 + i;
                        if (rb_ep + col < V) dst[col] = sh_buf.sh_ep[t][col];
                    }
                }
            }
        }

        if (row_base + static_cast<int>(gridDim.x) * BM_CTA < V) {
            __syncthreads();
        }
    }

    if constexpr (FUSE_ARGMAX) {
        __syncthreads();
        if (tid < T_act) {
            float   bv = sh_best_v[0][tid];
            int32_t bi = sh_best_i[0][tid];
            #pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                const float   wv = sh_best_v[w][tid];
                const int32_t wi = sh_best_i[w][tid];
                if (wv > bv || (wv == bv && wi < bi)) { bv = wv; bi = wi; }
            }
            const size_t out_off = static_cast<size_t>(blockIdx.x) * T_act + tid;
            block_max_val[out_off] = bv;
            block_max_idx[out_off] = bi;
        }
    }
}

template <int T_MAX, bool WRITE_LOGITS>
constexpr size_t lmh_y4_warpbal_dyn_smem_bytes() {
    constexpr size_t kSmxBytes = static_cast<size_t>(8) * 2 * 8 * T_MAX * 4 * sizeof(uint2);
    constexpr size_t kEpBytes  = WRITE_LOGITS ? (static_cast<size_t>(8) * T_MAX * 20 * sizeof(float)) : 0;
    return kSmxBytes + kEpBytes;
}

template <int T_MAX, bool FUSE_ARGMAX, bool WRITE_LOGITS>
__global__ void __launch_bounds__(256, (T_MAX <= 8) ? 2 : 1)
lm_head_int6_g32_y4_warpbal_bk256_kernel(
    const __nv_bfloat16* __restrict__ H_in,          // [T_act, 2048] BF16
    const uint32_t*      __restrict__ W_qlo,         // [V, 256]
    const uint16_t*      __restrict__ W_qhi,         // [V, 256]
    const __half*        __restrict__ W_sc,          // [V, 64]
    float*               __restrict__ Logits,        // [T_act, V] FP32 (nullable iff !WRITE_LOGITS)
    float*               __restrict__ block_max_val, // [gridDim.x, T_act] (nullable iff !FUSE_ARGMAX)
    int32_t*             __restrict__ block_max_idx, // [gridDim.x, T_act] (nullable iff !FUSE_ARGMAX)
    int V,
    int T_act
) {
    static_assert(T_MAX == 8 || T_MAX == 16, "T_MAX must be 8 or 16");
    constexpr int NWARPS    = 8;
    constexpr int N_TILES   = T_MAX / 8;
    constexpr int H         = 2048;
    constexpr size_t STRIDE_W = H >> 3; // 256
    constexpr int N_G32     = H >> 5;   // 64
    constexpr size_t kSmxBytes = static_cast<size_t>(8) * 2 * 8 * T_MAX * 4 * sizeof(uint2);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int p    = lane & 3;

    extern __shared__ uint4 dyn_smem[];
    auto* sm_x = reinterpret_cast<uint2 (*)[2][8][T_MAX][4]>(dyn_smem);
    __shared__ float   sh_best_v[FUSE_ARGMAX ? NWARPS : 1][FUSE_ARGMAX ? T_MAX : 1];
    __shared__ int32_t sh_best_i[FUSE_ARGMAX ? NWARPS : 1][FUSE_ARGMAX ? T_MAX : 1];

    if constexpr (FUSE_ARGMAX) {
        #pragma unroll
        for (int i = tid; i < NWARPS * T_MAX; i += 256) {
            sh_best_v[0][i] = -3.402823466e+38f;
            sh_best_i[0][i] = 0x7fffffff;
        }
    }

    // One-time full-H pre-staging into SMEM (ZERO H_in reloads and ZERO K-loop barriers!)
    constexpr int K_SHIFT  = (T_MAX == 8) ? 8 : 9; // T_MAX * 32 = 256 or 512
    constexpr int K_MASK   = (T_MAX * 32) - 1;
    constexpr int TOTAL_U4 = 8 * T_MAX * 32;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_U4; idx += 256) {
        const int k256 = idx >> K_SHIFT;
        const int rem  = idx & K_MASK;
        const int t    = rem >> 5;
        const int c    = rem & 31;
        const int p_ld = c >> 3;
        const int sub  = c & 7;
        uint2 u0 = make_uint2(0u, 0u);
        uint2 u1 = make_uint2(0u, 0u);
        if (t < T_act) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                H_in + static_cast<size_t>(t) * H + k256 * 256 + c * 8));
            u0.x = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.x);
            u0.y = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.y);
            u1.x = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.z);
            u1.y = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.w);
        }
        sm_x[k256][0][sub][t][p_ld] = u0;
        sm_x[k256][1][sub][t][p_ld] = u1;
    }
    __syncthreads();

    const __half2 bias    = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const int total_wtiles = (V + 15) >> 4;
    const int w_stride     = NWARPS * static_cast<int>(gridDim.x);
    int w_tile             = warp * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);

    if (w_tile < total_wtiles) {
        const uint32_t *wlo0, *wlo1;
        const uint16_t *whi0, *whi1;
        const __half   *sc0,  *sc1;
        {
            const int r0 = w_tile * 16 + g;
            const int r1 = r0 + 8;
            const size_t s0 = static_cast<size_t>((r0 < V) ? r0 : 0);
            const size_t s1 = static_cast<size_t>((r1 < V) ? r1 : 0);
            wlo0 = W_qlo + s0 * STRIDE_W;
            wlo1 = W_qlo + s1 * STRIDE_W;
            whi0 = W_qhi + s0 * STRIDE_W;
            whi1 = W_qhi + s1 * STRIDE_W;
            sc0  = W_sc  + s0 * N_G32;
            sc1  = W_sc  + s1 * N_G32;
        }

        uint4 lo0_a, lo0_b, lo1_a, lo1_b, hi0_u4, hi1_u4;
        uint32_t sc0_u32, sc1_u32;
        lmh_r2_ldg_stream_256b_nopf(wlo0 + p * 8, l2_pol, lo0_a, lo0_b);
        lmh_r2_ldg_stream_256b_nopf(wlo1 + p * 8, l2_pol, lo1_a, lo1_b);
        hi0_u4  = lmh_r2_ldg_stream_na_u4(whi0 + p * 8, l2_pol);
        hi1_u4  = lmh_r2_ldg_stream_na_u4(whi1 + p * 8, l2_pol);
        sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + p * 2, l2_pol);
        sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + p * 2, l2_pol);

        for (; w_tile < total_wtiles; w_tile += w_stride) {
            const int next_wt = w_tile + w_stride;
            const bool has_next_wt = (next_wt < total_wtiles);

            float acc[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
            }

            uint4 n_lo0_a, n_lo0_b, n_lo1_a, n_lo1_b, n_hi0_u4, n_hi1_u4;
            uint32_t n_sc0_u32 = 0u, n_sc1_u32 = 0u;

            #pragma unroll 1
            for (int k256 = 0; k256 < 8; ++k256) {
                if (k256 < 7) {
                    const int nk = k256 + 1;
                    lmh_r2_ldg_stream_256b_nopf(wlo0 + nk * 32 + p * 8, l2_pol, n_lo0_a, n_lo0_b);
                    lmh_r2_ldg_stream_256b_nopf(wlo1 + nk * 32 + p * 8, l2_pol, n_lo1_a, n_lo1_b);
                    n_hi0_u4  = lmh_r2_ldg_stream_na_u4(whi0 + nk * 32 + p * 8, l2_pol);
                    n_hi1_u4  = lmh_r2_ldg_stream_na_u4(whi1 + nk * 32 + p * 8, l2_pol);
                    n_sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + nk * 8 + p * 2, l2_pol);
                    n_sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + nk * 8 + p * 2, l2_pol);
                } else if (has_next_wt) {
                    const int nr0 = next_wt * 16 + g;
                    const int nr1 = nr0 + 8;
                    const size_t ns0 = static_cast<size_t>((nr0 < V) ? nr0 : 0);
                    const size_t ns1 = static_cast<size_t>((nr1 < V) ? nr1 : 0);
                    wlo0 = W_qlo + ns0 * STRIDE_W;
                    wlo1 = W_qlo + ns1 * STRIDE_W;
                    whi0 = W_qhi + ns0 * STRIDE_W;
                    whi1 = W_qhi + ns1 * STRIDE_W;
                    sc0  = W_sc  + ns0 * N_G32;
                    sc1  = W_sc  + ns1 * N_G32;
                    lmh_r2_ldg_stream_256b_nopf(wlo0 + p * 8, l2_pol, n_lo0_a, n_lo0_b);
                    lmh_r2_ldg_stream_256b_nopf(wlo1 + p * 8, l2_pol, n_lo1_a, n_lo1_b);
                    n_hi0_u4  = lmh_r2_ldg_stream_na_u4(whi0 + p * 8, l2_pol);
                    n_hi1_u4  = lmh_r2_ldg_stream_na_u4(whi1 + p * 8, l2_pol);
                    n_sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + p * 2, l2_pol);
                    n_sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + p * 2, l2_pol);
                }

                const __half2 sc0_h2 = *reinterpret_cast<const __half2*>(&sc0_u32);
                const __half2 sc1_h2 = *reinterpret_cast<const __half2*>(&sc1_u32);
                const __half2 s0_a = __low2half2(sc0_h2);
                const __half2 s0_b = __high2half2(sc0_h2);
                const __half2 s1_a = __low2half2(sc1_h2);
                const __half2 s1_b = __high2half2(sc1_h2);

                const uint32_t lo0_w[8] = {lo0_a.x, lo0_a.y, lo0_a.z, lo0_a.w, lo0_b.x, lo0_b.y, lo0_b.z, lo0_b.w};
                const uint32_t lo1_w[8] = {lo1_a.x, lo1_a.y, lo1_a.z, lo1_a.w, lo1_b.x, lo1_b.y, lo1_b.z, lo1_b.w};
                const uint32_t hi0_w[8] = {
                    hi0_u4.x, hi0_u4.x >> 16, hi0_u4.y, hi0_u4.y >> 16,
                    hi0_u4.z, hi0_u4.z >> 16, hi0_u4.w, hi0_u4.w >> 16
                };
                const uint32_t hi1_w[8] = {
                    hi1_u4.x, hi1_u4.x >> 16, hi1_u4.y, hi1_u4.y >> 16,
                    hi1_u4.z, hi1_u4.z >> 16, hi1_u4.w, hi1_u4.w >> 16
                };

                #pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    const __half2 s0   = (sub < 4) ? s0_a : s0_b;
                    const __half2 s1   = (sub < 4) ? s1_a : s1_b;
                    const uint32_t wl0 = lo0_w[sub];
                    const uint32_t wl1 = lo1_w[sub];
                    const uint32_t wh0 = hi0_w[sub];
                    const uint32_t wh1 = hi1_w[sub];
                    {
                        uint32_t a0, a1, a2, a3;
                        lmh_r2_tc_unpack4_int6_scaled(wl0, wh0, s0, bias, a0, a2);
                        lmh_r2_tc_unpack4_int6_scaled(wl1, wh1, s1, bias, a1, a3);
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            const uint2 b = sm_x[k256][0][sub][nt * 8 + g][p];
                            lmh_r2_tc_mma_m16n8k16_f32_f16(
                                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                a0, a1, a2, a3, b.x, b.y);
                        }
                    }
                    {
                        uint32_t a0, a1, a2, a3;
                        lmh_r2_tc_unpack4_int6_scaled(wl0 >> 16, wh0 >> 8, s0, bias, a0, a2);
                        lmh_r2_tc_unpack4_int6_scaled(wl1 >> 16, wh1 >> 8, s1, bias, a1, a3);
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            const uint2 b = sm_x[k256][1][sub][nt * 8 + g][p];
                            lmh_r2_tc_mma_m16n8k16_f32_f16(
                                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                a0, a1, a2, a3, b.x, b.y);
                        }
                    }
                }

                lo0_a   = n_lo0_a;
                lo0_b   = n_lo0_b;
                lo1_a   = n_lo1_a;
                lo1_b   = n_lo1_b;
                hi0_u4  = n_hi0_u4;
                hi1_u4  = n_hi1_u4;
                sc0_u32 = n_sc0_u32;
                sc1_u32 = n_sc1_u32;
            }

            const int r_base = w_tile * 16;
            const int r0 = r_base + g;
            const int r1 = r0 + 8;
            const bool valid0 = (r0 < V);
            const bool valid1 = (r1 < V);

            if constexpr (FUSE_ARGMAX) {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int t_even = nt * 8 + 2 * p;
                    const int t_odd  = t_even + 1;

                    float   ve = valid0 ? acc[nt][0] : -3.402823466e+38f;
                    int32_t ie = valid0 ? r0 : 0x7fffffff;
                    if (valid1) {
                        const float v1 = acc[nt][2];
                        if (v1 > ve || (v1 == ve && r1 < ie)) { ve = v1; ie = r1; }
                    }

                    float   vo = valid0 ? acc[nt][1] : -3.402823466e+38f;
                    int32_t io = valid0 ? r0 : 0x7fffffff;
                    if (valid1) {
                        const float v1 = acc[nt][3];
                        if (v1 > vo || (v1 == vo && r1 < io)) { vo = v1; io = r1; }
                    }

                    #pragma unroll
                    for (int o = 16; o >= 4; o >>= 1) {
                        const float   ove = __shfl_down_sync(0xffffffffu, ve, o);
                        const int32_t oie = __shfl_down_sync(0xffffffffu, ie, o);
                        if (ove > ve || (ove == ve && oie < ie)) { ve = ove; ie = oie; }

                        const float   ovo = __shfl_down_sync(0xffffffffu, vo, o);
                        const int32_t oio = __shfl_down_sync(0xffffffffu, io, o);
                        if (ovo > vo || (ovo == vo && oio < io)) { vo = ovo; io = oio; }
                    }

                    if (g == 0) {
                        if (t_even < T_act) {
                            const float   bv = sh_best_v[warp][t_even];
                            const int32_t bi = sh_best_i[warp][t_even];
                            if (ve > bv || (ve == bv && ie < bi)) {
                                sh_best_v[warp][t_even] = ve;
                                sh_best_i[warp][t_even] = ie;
                            }
                        }
                        if (t_odd < T_act) {
                            const float   bv = sh_best_v[warp][t_odd];
                            const int32_t bi = sh_best_i[warp][t_odd];
                            if (vo > bv || (vo == bv && io < bi)) {
                                sh_best_v[warp][t_odd] = vo;
                                sh_best_i[warp][t_odd] = io;
                            }
                        }
                    }
                }
            }

            if constexpr (WRITE_LOGITS) {
                auto* sh_ep = reinterpret_cast<float (*)[T_MAX][20]>(
                    reinterpret_cast<uint8_t*>(dyn_smem) + kSmxBytes);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int t_even = nt * 8 + 2 * p;
                    const int t_odd  = t_even + 1;
                    if (t_even < T_act) {
                        sh_ep[warp][t_even][g]     = acc[nt][0];
                        sh_ep[warp][t_even][g + 8] = acc[nt][2];
                    }
                    if (t_odd < T_act) {
                        sh_ep[warp][t_odd][g]     = acc[nt][1];
                        sh_ep[warp][t_odd][g + 8] = acc[nt][3];
                    }
                }
                __syncwarp();
                const bool full_16 = (r_base + 16 <= V);
                const int wt = lane >> 2;
                const int wc = lane & 3;
                #pragma unroll
                for (int t_off = 0; t_off < T_MAX; t_off += 8) {
                    const int t = t_off + wt;
                    if (t < T_act) {
                        float* dst = Logits + static_cast<size_t>(t) * V + r_base;
                        if (full_16 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                            const float4 v = reinterpret_cast<const float4*>(&sh_ep[warp][t][0])[wc];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                            asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                                         :: "l"(dst + wc * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
                            reinterpret_cast<float4*>(dst)[wc] = v;
#endif
                        } else {
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const int col = wc * 4 + i;
                                if (r_base + col < V) dst[col] = sh_ep[warp][t][col];
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }
    }

    if constexpr (FUSE_ARGMAX) {
        __syncthreads();
        if (tid < T_act) {
            float   bv = sh_best_v[0][tid];
            int32_t bi = sh_best_i[0][tid];
            #pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                const float   wv = sh_best_v[w][tid];
                const int32_t wi = sh_best_i[w][tid];
                if (wv > bv || (wv == bv && wi < bi)) { bv = wv; bi = wi; }
            }
            const size_t out_off = static_cast<size_t>(blockIdx.x) * T_act + tid;
            block_max_val[out_off] = bv;
            block_max_idx[out_off] = bi;
        }
    }
}

inline int lmh_y4_balanced_grid_1wave(int row_tiles, int max_blocks) {
    const int sm_cap = (max_blocks > 0 && max_blocks < 170) ? max_blocks : 170;
    if (row_tiles <= sm_cap) return (row_tiles > 0) ? row_tiles : 1;
    const int tiles_per_cta = (row_tiles + sm_cap - 1) / sm_cap;
    const int balanced = (row_tiles + tiles_per_cta - 1) / tiles_per_cta;
    return (balanced < 1) ? 1 : balanced;
}

template <int T_MAX, bool FUSE_ARGMAX, bool WRITE_LOGITS>
inline int launch_lm_head_y4_bk256_dispatch(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    float* Logits, float* block_max_val, int32_t* block_max_idx,
    int V, int H, int T_act,
    int mode, int max_blocks, int grid_override,
    cudaStream_t stream
) {
    const int row_tiles = (V + 127) / 128;
    const bool want_warpbal = (H == 2048) && (mode == 3);
    if (want_warpbal) {
        constexpr size_t kDynSmem = lmh_y4_warpbal_dyn_smem_bytes<T_MAX, WRITE_LOGITS>();
        static const bool s_attr_ok = []() -> bool {
            if constexpr (kDynSmem > 49152) {
                return cudaFuncSetAttribute(
                           lm_head_int6_g32_y4_warpbal_bk256_kernel<T_MAX, FUSE_ARGMAX, WRITE_LOGITS>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(kDynSmem)) == cudaSuccess;
            }
            return true;
        }();
        if (s_attr_ok) {
            const int def_cap = 170;
            const int cap = (grid_override > 0) ? grid_override : ((max_blocks > 0 && max_blocks < def_cap) ? max_blocks : def_cap);
            const int total_wtiles = (V + 15) >> 4;
            int n_blocks = (total_wtiles < cap) ? total_wtiles : cap;
            if (n_blocks < 1) n_blocks = 1;
            lm_head_int6_g32_y4_warpbal_bk256_kernel<T_MAX, FUSE_ARGMAX, WRITE_LOGITS>
                <<<n_blocks, 256, kDynSmem, stream>>>(
                    H_in, W_qlo, W_qhi, W_sc, Logits, block_max_val, block_max_idx, V, T_act);
            return n_blocks;
        }
    }
    const int n_blocks = (grid_override > 0)
        ? ((row_tiles < grid_override) ? ((row_tiles > 0) ? row_tiles : 1) : grid_override)
        : lmh_y4_balanced_grid_1wave(row_tiles, max_blocks);
    lm_head_int6_g32_y4_prefetch_bk256_kernel<T_MAX, FUSE_ARGMAX, WRITE_LOGITS>
        <<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, Logits, block_max_val, block_max_idx, V, H, T_act);
    return n_blocks;
}

template <int T_MAX>
inline void launch_lm_head_r2_tc_bk256_helper(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    float* Logits, int T_act, int V, int H, cudaStream_t stream
) {
    const int row_tiles = (V + 127) / 128;
    if (optc_use_lmhead_t16_v3()) {
        const int y4_mode = optc_lmhead_tail_y4_mode();
        if (y4_mode != 0) {
            launch_lm_head_y4_bk256_dispatch<T_MAX, false, true>(
                H_in, W_qlo, W_qhi, W_sc, Logits, nullptr, nullptr,
                V, H, T_act, y4_mode, 0, 0, stream);
            return;
        }
        const int cap = (T_MAX <= 8) ? 170 : 340;
        int n_blocks = (row_tiles < cap) ? row_tiles : cap;
        if (n_blocks < 1) n_blocks = 1;
        lm_head_int6_g32_v3_tc_bk256_kernel<T_MAX, false, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, Logits, nullptr, nullptr, V, H, T_act);
        return;
    }
    const int n_blocks = (row_tiles < 1) ? 1 : row_tiles;
    lm_head_int6_g32_r2_tc_bk256_kernel<T_MAX><<<n_blocks, 256, 0, stream>>>(
        H_in, W_qlo, W_qhi, W_sc, Logits, V, H, T_act);
}

inline void launch_lm_head_int6_g32(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    float* Logits, int T, int V, int H, cudaStream_t stream = nullptr
) {
    if (optc_use_lmhead_r2() && H >= 256 && (H % 256) == 0) {
        const int blocks4w = (V + 7) / 8;
        int off = 0;
        while (off < T) {
            const int rem = T - off;
            const int tile = (rem >= 16) ? 16 : rem;
            const __nv_bfloat16* hs = H_in + static_cast<size_t>(off) * H;
            float* ls = Logits + static_cast<size_t>(off) * V;
            if (tile == 1) {
                // T=1: R2-4w_fast streams all 3 planes with L1::no_allocate.L2::evict_first -> 1,588 GB/s (-27 us Cold-L2!)
                lm_head_int6_g32_r2_4w_fast_kernel<1><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H);
            } else if (tile <= 5) {
                // T=2..5: Baseline 4w kernel is already at 100.5% roof (1,558 GB/s Cold-L2 / 1,723 GB/s Graph10)
                switch (tile) {
                    case 2: lm_head_int6_g32_kernel<2, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 2); break;
                    case 3: lm_head_int6_g32_kernel<3, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 3); break;
                    case 4: lm_head_int6_g32_kernel<4, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 4); break;
                    default: lm_head_int6_g32_kernel<5, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 5); break;
                }
            } else if (tile <= 8) {
                // T=6..8: Blackwell sm_120a BK=256 LDG.256 Tensor-Core + Coalesced float4 Logit Stores (-14 to -53 us!)
                launch_lm_head_r2_tc_bk256_helper<8>(hs, W_qlo, W_qhi, W_sc, ls, tile, V, H, stream);
            } else {
                // T=9..16: Blackwell sm_120a BK=256 LDG.256 Tensor-Core + Coalesced float4 Logit Stores (-153 to -233 us!)
                launch_lm_head_r2_tc_bk256_helper<16>(hs, W_qlo, W_qhi, W_sc, ls, tile, V, H, stream);
            }
            off += tile;
        }
        return;
    }

    const int blocks4w = (V + 7) / 8;   // 4 warps/CTA x 2 rows/warp = 8 rows/CTA (T = 1..7)
    const int blocks8w = (V + 15) / 16; // 8 warps/CTA x 2 rows/warp = 16 rows/CTA (T = 8..16)
    int off = 0;
    while (off < T) {
        const int rem = T - off;
        const int tile = (rem >= 16) ? 16 : rem;
        const __nv_bfloat16* hs = H_in + static_cast<size_t>(off) * H;
        float* ls = Logits + static_cast<size_t>(off) * V;
        switch (tile) {
            case  1: lm_head_int6_g32_kernel<1, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 1); break;
            case  2: lm_head_int6_g32_kernel<2, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 2); break;
            case  3: lm_head_int6_g32_kernel<3, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 3); break;
            case  4: lm_head_int6_g32_kernel<4, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 4); break;
            case  5: lm_head_int6_g32_kernel<5, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 5); break;
            case  6: lm_head_int6_g32_kernel<6, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 6); break;
            case  7: lm_head_int6_g32_kernel<7, false><<<blocks4w, 128, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H, 7); break;
            case  8: lm_head_int6_g32_smem8w_kernel< 8><<<blocks8w, 256, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H); break;
            case  9: lm_head_int6_g32_smem8w_kernel< 9><<<blocks8w, 256, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H); break;
            case 10: lm_head_int6_g32_smem8w_kernel<10><<<blocks8w, 256, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H); break;
            case 11: lm_head_int6_g32_smem8w_kernel<11><<<blocks8w, 256, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H); break;
            case 12: lm_head_int6_g32_smem8w_kernel<12><<<blocks8w, 256, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H); break;
            case 13: lm_head_int6_g32_smem8w_kernel<13><<<blocks8w, 256, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H); break;
            case 14: lm_head_int6_g32_smem8w_kernel<14><<<blocks8w, 256, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H); break;
            case 15: lm_head_int6_g32_smem8w_kernel<15><<<blocks8w, 256, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H); break;
            default: lm_head_int6_g32_smem8w_kernel<16><<<blocks8w, 256, 0, stream>>>(hs, W_qlo, W_qhi, W_sc, ls, V, H); break;
        }
        off += tile;
    }
}

__device__ __forceinline__ float lm_head_dot8_int6_fp16(
    uint32_t lo, uint16_t hi, const uint4& x_raw, __half2 bias
) {
    const auto* xv = reinterpret_cast<const __half2*>(&x_raw);
    __half2 q0, q1, q2, q3;
    {
        uint32_t a0 = (lo & 0xFu) | ((hi & 0x3u) << 4);
        uint32_t a1 = ((lo >> 4) & 0xFu) | (((hi >> 2) & 0x3u) << 4);
        uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
        q0 = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
    }
    {
        uint32_t a0 = ((lo >> 8) & 0xFu) | (((hi >> 4) & 0x3u) << 4);
        uint32_t a1 = ((lo >> 12) & 0xFu) | (((hi >> 6) & 0x3u) << 4);
        uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
        q1 = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
    }
    {
        uint32_t a0 = ((lo >> 16) & 0xFu) | (((hi >> 8) & 0x3u) << 4);
        uint32_t a1 = ((lo >> 20) & 0xFu) | (((hi >> 10) & 0x3u) << 4);
        uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
        q2 = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
    }
    {
        uint32_t a0 = ((lo >> 24) & 0xFu) | (((hi >> 12) & 0x3u) << 4);
        uint32_t a1 = ((lo >> 28) & 0xFu) | (((hi >> 14) & 0x3u) << 4);
        uint32_t b0 = 0x64006400u | a0 | (a1 << 16);
        q3 = __hadd2(*reinterpret_cast<const __half2*>(&b0), bias);
    }
    __half2 ha = __hmul2(xv[0], q0);
    ha = __hfma2(xv[1], q1, ha);
    ha = __hfma2(xv[2], q2, ha);
    ha = __hfma2(xv[3], q3, ha);
    float2 hf = __half22float2(ha);
    return hf.x + hf.y;
}

// v4 Blackwell T=1 Roofline: Persistent Grid-Stride + SMEM FP16 Pre-Stage (zero bank conflicts)
// + 64b/32b `evict_first` streaming weight loads + Optional Fused Stage-1 Argmax!
//   - Pre-stages H_in[0, 0..H-1] as __half in dynamic SMEM (H*2 B = 4 KB for H=2048) ONCE per CTA
//   - Uses ldg_stream_u64 (W_qlo), ldg_stream_u32 (W_qhi), ldg_stream_u16 (W_sc) with L2 evict_first
//   - When FUSE_ARGMAX=true, computes CTA-local argmax in registers/SMEM -> writes argmax_blk_{val,idx}[blockIdx.x]
//     (Logits output write is optional when FUSE_ARGMAX=true: pass Logits=nullptr to skip 1 MB HBM write!)
template <bool FUSE_ARGMAX>
__global__ void __launch_bounds__(256, 4) lm_head_int6_g32_t1_v2_kernel(
    const __nv_bfloat16* __restrict__ H_in, // [1, H] final normed hidden state
    const uint32_t* __restrict__ W_qlo,     // [V, H/8]
    const uint16_t* __restrict__ W_qhi,     // [V, H/8]
    const __half*   __restrict__ W_sc,      // [V, H/32]
    float*          __restrict__ Logits,    // [V] optional when FUSE_ARGMAX=true (may be nullptr)
    float*          __restrict__ argmax_blk_val, // [gridDim.x] (used only when FUSE_ARGMAX=true)
    int32_t*        __restrict__ argmax_blk_idx, // [gridDim.x] (used only when FUSE_ARGMAX=true)
    int V,
    int H
) {
    constexpr int NWARPS = 8; // 256 threads/CTA, 2 rows/warp = 16 rows/CTA per grid-stride tile
    extern __shared__ uint4 sm_x_u4[]; // H/8 uint4s = H*2 bytes (4 KB for H=2048)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_u4        = H >> 3;
    const int n_h512      = H >> 9;
    const int half_512_u4 = n_h512 * 32;
    const int body_u4     = n_h512 * 64;
    const bool has_tail256 = ((H >> 8) & 1) != 0;

    // Pre-stage H_in[0, 0..H-1] into bank-conflict-free even/odd FP16 SMEM ONCE per CTA!
    for (int c = tid; c < n_u4; c += blockDim.x) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(H_in + c * 8));
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint4 conv;
        auto* hv = reinterpret_cast<__half2*>(&conv);
        hv[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
        hv[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
        hv[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
        hv[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
        if (c < body_u4) {
            const int dst = ((c & 1) ? half_512_u4 : 0) + (c >> 1);
            sm_x_u4[dst] = conv;
        } else {
            sm_x_u4[c] = conv;
        }
    }
    __syncthreads();

    const int n_g32 = H >> 5;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const int grp_in_512 = lane >> 1; // 0..15 (16 weights/lane -> 2 lanes per 32-weight scale group!)
    const int grp_in_256 = lane >> 2;
    const __half2 bias = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;

    for (int row_base = blockIdx.x * (NWARPS * 2); row_base < V; row_base += gridDim.x * (NWARPS * 2)) {
        const int row0 = row_base + warp * 2;
        if (row0 >= V) continue;
        const bool has_r1 = (row0 + 1) < V;
        const int row1 = has_r1 ? (row0 + 1) : row0;

        const uint32_t* wlo0 = W_qlo + static_cast<size_t>(row0) * stride_w;
        const uint16_t* whi0 = W_qhi + static_cast<size_t>(row0) * stride_w;
        const __half*   sc0  = W_sc  + static_cast<size_t>(row0) * n_g32;
        const uint32_t* wlo1 = W_qlo + static_cast<size_t>(row1) * stride_w;
        const uint16_t* whi1 = W_qhi + static_cast<size_t>(row1) * stride_w;
        const __half*   sc1  = W_sc  + static_cast<size_t>(row1) * n_g32;

        const auto* wlo0_64 = reinterpret_cast<const uint64_t*>(wlo0);
        const auto* whi0_32 = reinterpret_cast<const uint32_t*>(whi0);
        const auto* wlo1_64 = reinterpret_cast<const uint64_t*>(wlo1);
        const auto* whi1_32 = reinterpret_cast<const uint32_t*>(whi1);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (int h512 = 0; h512 < n_h512; ++h512) {
            const uint64_t lo0_64 = ldg_stream_u64(wlo0_64 + h512 * 32 + lane, l2_pol);
            const uint32_t hi0_32 = ldg_stream_u32(whi0_32 + h512 * 32 + lane, l2_pol);
            const uint16_t s0_u16 = ldg_stream_u16(reinterpret_cast<const uint16_t*>(sc0 + h512 * 16 + grp_in_512), l2_pol);
            const uint64_t lo1_64 = ldg_stream_u64(wlo1_64 + h512 * 32 + lane, l2_pol);
            const uint32_t hi1_32 = ldg_stream_u32(whi1_32 + h512 * 32 + lane, l2_pol);
            const uint16_t s1_u16 = ldg_stream_u16(reinterpret_cast<const uint16_t*>(sc1 + h512 * 16 + grp_in_512), l2_pol);

            const float s0 = __half2float(*reinterpret_cast<const __half*>(&s0_u16));
            const float s1 = __half2float(*reinterpret_cast<const __half*>(&s1_u16));

            const uint4 xa = sm_x_u4[h512 * 32 + lane];
            const float d0a = lm_head_dot8_int6_fp16(static_cast<uint32_t>(lo0_64), static_cast<uint16_t>(hi0_32), xa, bias);
            const float d1a = lm_head_dot8_int6_fp16(static_cast<uint32_t>(lo1_64), static_cast<uint16_t>(hi1_32), xa, bias);

            const uint4 xb = sm_x_u4[half_512_u4 + h512 * 32 + lane];
            const float d0b = lm_head_dot8_int6_fp16(static_cast<uint32_t>(lo0_64 >> 32), static_cast<uint16_t>(hi0_32 >> 16), xb, bias);
            const float d1b = lm_head_dot8_int6_fp16(static_cast<uint32_t>(lo1_64 >> 32), static_cast<uint16_t>(hi1_32 >> 16), xb, bias);

            acc0 = fmaf(d0a + d0b, s0, acc0);
            acc1 = fmaf(d1a + d1b, s1, acc1);
        }

        if (has_tail256) {
            const int h256 = n_h512 * 2;
            const uint32_t lo0 = ldg_stream_u32(wlo0 + h256 * 32 + lane, l2_pol);
            const uint16_t hi0 = ldg_stream_u16(whi0 + h256 * 32 + lane, l2_pol);
            const uint16_t s0_u16 = ldg_stream_u16(reinterpret_cast<const uint16_t*>(sc0 + h256 * 8 + grp_in_256), l2_pol);
            const uint32_t lo1 = ldg_stream_u32(wlo1 + h256 * 32 + lane, l2_pol);
            const uint16_t hi1 = ldg_stream_u16(whi1 + h256 * 32 + lane, l2_pol);
            const uint16_t s1_u16 = ldg_stream_u16(reinterpret_cast<const uint16_t*>(sc1 + h256 * 8 + grp_in_256), l2_pol);

            const float s0 = __half2float(*reinterpret_cast<const __half*>(&s0_u16));
            const float s1 = __half2float(*reinterpret_cast<const __half*>(&s1_u16));
            const uint4 xt = sm_x_u4[body_u4 + lane];
            acc0 = fmaf(lm_head_dot8_int6_fp16(lo0, hi0, xt, bias), s0, acc0);
            acc1 = fmaf(lm_head_dot8_int6_fp16(lo1, hi1, xt, bias), s1, acc1);
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }

        if (lane == 0) {
            if (Logits != nullptr) {
                Logits[row0] = acc0;
                if (has_r1) Logits[row1] = acc1;
            }
            if constexpr (FUSE_ARGMAX) {
                if (acc0 > best_v || (acc0 == best_v && row0 < best_i)) { best_v = acc0; best_i = row0; }
                if (has_r1 && (acc1 > best_v || (acc1 == best_v && row1 < best_i))) { best_v = acc1; best_i = row1; }
            }
        }
    }

    if constexpr (FUSE_ARGMAX) {
        __shared__ float   sh_v[NWARPS];
        __shared__ int32_t sh_i[NWARPS];
        if (lane == 0) {
            sh_v[warp] = best_v;
            sh_i[warp] = best_i;
        }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < NWARPS) ? sh_v[tid] : -3.402823466e+38f;
            int32_t idx = (tid < NWARPS) ? sh_i[tid] : 0;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, v, o);
                int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (tid == 0) {
                argmax_blk_val[blockIdx.x] = v;
                argmax_blk_idx[blockIdx.x] = idx;
            }
        }
    }
}

// Tiny 1-CTA Stage-2 Argmax reducer supporting arbitrary n_blocks (e.g. 680/1020 persistent 170-SM CTAs)
__global__ void lm_head_argmax_stage2_kernel(
    const float*   __restrict__ blk_val, // [n_blocks]
    const int32_t* __restrict__ blk_idx, // [n_blocks]
    int32_t*       __restrict__ out_tok, // [1]
    int n_blocks
) {
    const int tid = threadIdx.x; // 0..255
    float v = -3.402823466e+38f;
    int32_t idx = 0;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        float bv = blk_val[i];
        int32_t bi = blk_idx[i];
        if (bv > v || (bv == v && bi < idx)) { v = bv; idx = bi; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, o);
        int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    if ((tid & 31) == 0) { sh_v[tid >> 5] = v; sh_i[tid >> 5] = idx; }
    __syncthreads();
    if (tid < 32) {
        float vv = (tid < 8) ? sh_v[tid] : -3.402823466e+38f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, vv, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) optc_store_release_sys_s32(&out_tok[0], ii);
    }
}

static constexpr int kLmHeadT1V2DefaultBlocks = 680; // 170 SMs x 4 CTAs/SM (exact 1-wave persistent grid, <= 5120 scratch!)

inline void launch_lm_head_int6_g32_t1_v2(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    float* Logits, // optional when FUSE_ARGMAX (out_tok != nullptr); pass nullptr to skip 1 MB logit write!
    int V, int H,
    cudaStream_t stream = nullptr,
    float* argmax_blk_val = nullptr,
    int32_t* argmax_blk_idx = nullptr,
    int32_t* out_tok = nullptr,
    int max_blocks = kLmHeadT1V2DefaultBlocks
) {
    const int row_tiles = (V + 15) / 16;
    int n_blocks = (row_tiles < max_blocks) ? row_tiles : max_blocks;
    if (n_blocks < 1) n_blocks = 1;
    const size_t smem_bytes = static_cast<size_t>(H) * sizeof(__half);
    const bool fuse_argmax = (argmax_blk_val != nullptr && argmax_blk_idx != nullptr && out_tok != nullptr);
    if (fuse_argmax) {
        lm_head_int6_g32_t1_v2_kernel<true><<<n_blocks, 256, smem_bytes, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, Logits, argmax_blk_val, argmax_blk_idx, V, H);
        lm_head_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
            argmax_blk_val, argmax_blk_idx, out_tok, n_blocks);
    } else if (optc_use_lmhead_r2() && Logits != nullptr && H >= 256 && (H % 256) == 0) {
        const int blocks4w = (V + 7) / 8;
        lm_head_int6_g32_r2_4w_fast_kernel<1><<<blocks4w, 128, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, Logits, V, H);
    } else {
        lm_head_int6_g32_t1_v2_kernel<false><<<n_blocks, 256, smem_bytes, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, Logits, nullptr, nullptr, V, H);
    }
}

// ============================================================================
// v5 Blackwell sm_120a Tensor-Core Batched LM Head (`T = 1..32`, 1.00x HBM read!)
//   - Permutation-invariant K-tile mapping inside BK=128:
//       * Each lane (g = lane>>2, p = lane&3) owns 32 contiguous weights per row
//         for r0 = row_w + g and r1 = row_w + g + 8:
//           W_qlo: 4 lanes x uint4    = 64 B (2 sectors, L2::evict_first)
//           W_qhi: 4 lanes x uint64_t = 32 B (1 sector,  L2::evict_first)
//           W_sc:  4 lanes x uint64_t = 32 B (1 sector per K=512, L2::evict_first)
//       * Zero SMEM for W, zero warp shuffles for W, 0-way bank-conflict double-buffered
//         FP16 X staging `sm_x[2][2][4][T_MAX + 1][4]` (4.5..16.5 KB), 1 barrier/K=128.
//       * Unpacks 4 INT6 weights -> FP16 * scale once and multiplies ALL N_TILES = T_MAX/8
//         tokens via `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
//   - Supports BOTH `argmax_only` (zero [T, V] FP32 logit write traffic: saves 31.8 MB @ T=32!)
//     AND `write_logits` (full [T, V] FP32 logits, with optional simultaneous fused argmax).
// ============================================================================

__device__ __forceinline__ void lm_head_tc_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void lm_head_tc_unpack4_int6_scaled(
    uint32_t lo16, uint32_t hi8, __half2 s_h2, __half2 bias,
    uint32_t& out_p0, uint32_t& out_p1
) {
    const uint32_t p0 = 0x64006400u
                      | (lo16 & 0x000Fu)
                      | ((lo16 & 0x00F0u) << 12)
                      | ((hi8 & 0x0003u) << 4)
                      | ((hi8 & 0x000Cu) << 18);
    const __half2 h0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p0), bias), s_h2);
    out_p0 = *reinterpret_cast<const uint32_t*>(&h0);

    const uint32_t p1 = 0x64006400u
                      | ((lo16 >> 8) & 0x000Fu)
                      | ((lo16 & 0xF000u) << 4)
                      | (hi8 & 0x0030u)
                      | ((hi8 & 0x00C0u) << 14);
    const __half2 h1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p1), bias), s_h2);
    out_p1 = *reinterpret_cast<const uint32_t*>(&h1);
}

template <int T_MAX>
__device__ __forceinline__ void lm_head_tc_load_x128(
    const __nv_bfloat16* __restrict__ H_in,
    uint2 (&sm_x_buf)[2][4][T_MAX + 1][4],
    int k_base,
    int H,
    int T_act,
    int tid
) {
    constexpr int TOTAL_U4 = T_MAX * 16;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_U4; idx += 256) {
        const int t = idx >> 4;
        const int c = idx & 15;
        const int p = c >> 2;
        const int q = c & 3;
        uint2 u0 = make_uint2(0u, 0u);
        uint2 u1 = make_uint2(0u, 0u);
        if (t < T_act) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                H_in + static_cast<size_t>(t) * H + k_base + c * 8));
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const __half2 h0 = __float22half2_rn(__bfloat1622float2(bv[0]));
            const __half2 h1 = __float22half2_rn(__bfloat1622float2(bv[1]));
            const __half2 h2 = __float22half2_rn(__bfloat1622float2(bv[2]));
            const __half2 h3 = __float22half2_rn(__bfloat1622float2(bv[3]));
            u0 = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                            *reinterpret_cast<const uint32_t*>(&h1));
            u1 = make_uint2(*reinterpret_cast<const uint32_t*>(&h2),
                            *reinterpret_cast<const uint32_t*>(&h3));
        }
        sm_x_buf[0][q][t][p] = u0;
        sm_x_buf[1][q][t][p] = u1;
    }
}

template <int T_MAX, bool FUSE_ARGMAX = true, bool WRITE_LOGITS = false, bool WRITE_LOGITS_F16 = false, bool FUSE_DRAFT_TOPK = false, bool FUSE_SAMPLE_TOPK256 = false>
__global__ void __launch_bounds__(256, (FUSE_DRAFT_TOPK && FUSE_ARGMAX && T_MAX == 32) ? 3 : 4) lm_head_int6_g32_tc_batch_argmax_kernel(
    const __nv_bfloat16* __restrict__ H_in,          // [T_act, H] BF16
    const uint32_t*      __restrict__ W_qlo,         // [V, H/8]
    const uint16_t*      __restrict__ W_qhi,         // [V, H/8]
    const __half*        __restrict__ W_sc,          // [V, H/32]
    float*               __restrict__ out_logits,    // [T_act, V] FP32 (WRITE_LOGITS) or __half* [T_act-start, V] (WRITE_LOGITS_F16)
    float*               __restrict__ block_max_val, // [gridDim.x, T_act] (FUSE_ARGMAX) or [T_act, 256, K_top] (FUSE_SAMPLE_TOPK256)
    int32_t*             __restrict__ block_max_idx, // [gridDim.x, T_act] (FUSE_ARGMAX) or [T_act, 256, K_top] (FUSE_SAMPLE_TOPK256)
    int V,
    int H,
    int T_act,
    int draft_logits_start_row = 0,
    int draft_topk_k = 20,
    int draft_mask_id = -1,
    float*               __restrict__ draft_blk_max = nullptr, // [B_d, gridDim.x] (used iff FUSE_DRAFT_TOPK)
    float*               __restrict__ draft_blk_sum = nullptr, // [B_d, gridDim.x]
    float*               __restrict__ draft_blk_val = nullptr, // [B_d, gridDim.x, K]
    int32_t*             __restrict__ draft_blk_idx = nullptr, // [B_d, gridDim.x, K]
    const SampleParamsDevice* __restrict__ d_sample_params = nullptr, // (used iff FUSE_SAMPLE_TOPK256)
    const int32_t*       __restrict__ token_counts = nullptr,
    const int32_t*       __restrict__ batch_toks = nullptr,
    int   host_k_top = 20,
    float host_pres_pen = 0.0f,
    float host_freq_pen = 0.0f,
    int   host_apply_batch_pen = 0
) {
    static_assert(T_MAX == 8 || T_MAX == 16 || T_MAX == 32, "T_MAX must be 8, 16, or 32");
    static_assert(!FUSE_SAMPLE_TOPK256 || (T_MAX <= 16 && !FUSE_DRAFT_TOPK), "FUSE_SAMPLE_TOPK256 requires T_MAX <= 16 and !FUSE_DRAFT_TOPK");
    constexpr int NWARPS  = 8;
    constexpr int BM_CTA  = NWARPS * 16; // 128 vocab rows / CTA / persistent iter
    constexpr int N_TILES = T_MAX / 8;
    constexpr bool HAS_ONLINE_TOPK = FUSE_DRAFT_TOPK || FUSE_SAMPLE_TOPK256;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int p    = lane & 3;  // 0..3

    // Double-buffered, 0-way bank-conflict FP16 X tile: [buf][half][q][t][p]
    // Unioned with epilogue logit staging (dead during K-loop -> 0 extra SMEM for staging!)
    union ShLmBuf {
        uint2 sm_x[2][2][4][T_MAX + 1][4];
        float sh_ep[HAS_ONLINE_TOPK ? 16 : 1][HAS_ONLINE_TOPK ? 129 : 1];
    };
    __shared__ alignas(16) ShLmBuf sh_buf;
    __shared__ float   sh_best_v[FUSE_ARGMAX ? NWARPS : 1][FUSE_ARGMAX ? T_MAX : 1];
    __shared__ int32_t sh_best_i[FUSE_ARGMAX ? NWARPS : 1][FUSE_ARGMAX ? T_MAX : 1];
    __shared__ float   sh_top_v[HAS_ONLINE_TOPK ? 16 : 1][HAS_ONLINE_TOPK ? 20 : 1];
    __shared__ int32_t sh_top_i[HAS_ONLINE_TOPK ? 16 : 1][HAS_ONLINE_TOPK ? 20 : 1];
    __shared__ float   sh_d_max[FUSE_DRAFT_TOPK ? 16 : 1];
    __shared__ float   sh_d_sum[FUSE_DRAFT_TOPK ? 16 : 1];
    __shared__ int32_t sh_intra[FUSE_SAMPLE_TOPK256 ? 16 : 1];

    if constexpr (FUSE_ARGMAX) {
        #pragma unroll
        for (int i = tid; i < NWARPS * T_MAX; i += 256) {
            sh_best_v[0][i] = -3.402823466e+38f;
            sh_best_i[0][i] = 0x7fffffff;
        }
    }

    int   s256_k_top    = 1;
    float s256_pres_pen = 0.0f;
    float s256_freq_pen = 0.0f;
    int   s256_apply_bp = 0;
    bool  s256_use_pen  = false;
    if constexpr (FUSE_SAMPLE_TOPK256) {
        if (d_sample_params != nullptr) {
            const SampleParamsDevice sp = *d_sample_params;
            const bool greedy = (sp.temperature <= 0.0f || sp.top_k <= 1);
            s256_k_top    = greedy ? 1 : ((sp.top_k > kMaxGumbelTopK) ? kMaxGumbelTopK : ((sp.top_k < 1) ? 1 : sp.top_k));
            s256_pres_pen = sp.presence_penalty;
            s256_freq_pen = sp.frequency_penalty;
            s256_apply_bp = sp.apply_batch_pen;
            s256_use_pen  = (!greedy) && (token_counts != nullptr) && (s256_pres_pen != 0.0f || s256_freq_pen != 0.0f);
        } else {
            s256_k_top    = (host_k_top > kMaxGumbelTopK) ? kMaxGumbelTopK : ((host_k_top < 1) ? 1 : host_k_top);
            s256_pres_pen = host_pres_pen;
            s256_freq_pen = host_freq_pen;
            s256_apply_bp = host_apply_batch_pen;
            s256_use_pen  = (token_counts != nullptr) && (s256_pres_pen != 0.0f || s256_freq_pen != 0.0f);
        }
        for (int i = tid; i < 16 * 20; i += 256) {
            sh_top_v[i / 20][i % 20] = -1e30f;
            sh_top_i[i / 20][i % 20] = 0x7fffffff;
        }
        if (tid < 16) {
            sh_intra[tid] = (s256_use_pen && s256_apply_bp && batch_toks != nullptr && (tid + 1) < T_act)
                          ? batch_toks[tid + 1] : -1;
        }
        __syncthreads();
    }

    if constexpr (FUSE_DRAFT_TOPK) {
        for (int i = tid; i < 16 * 20; i += 256) {
            sh_top_v[i / 20][i % 20] = -3.402823466e+38f;
            sh_top_i[i / 20][i % 20] = 0x7fffffff;
        }
        if (tid < 16) {
            sh_d_max[tid] = -3.402823466e+38f;
            sh_d_sum[tid] = 0.0f;
        }
    }

    const int n_g32       = H >> 5;
    const int n_k128      = H >> 7;
    const int n_k512_k128 = n_k128 & ~3;

    const auto* W_qlo_u4  = reinterpret_cast<const uint4*>(W_qlo);
    const auto* W_qhi_u64 = reinterpret_cast<const uint64_t*>(W_qhi);
    const __half2  bias   = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int row_base = blockIdx.x * BM_CTA; row_base < V; row_base += gridDim.x * BM_CTA) {
        const uint4*    wlo0_u4;
        const uint4*    wlo1_u4;
        const uint64_t* whi0_u64;
        const uint64_t* whi1_u64;
        const __half*   sc0_ptr;
        const __half*   sc1_ptr;
        {
            const int r0 = row_base + warp * 16 + g;
            const int r1 = r0 + 8;
            const size_t r0_off = static_cast<size_t>((r0 < V) ? r0 : 0) * n_g32;
            const size_t r1_off = static_cast<size_t>((r1 < V) ? r1 : 0) * n_g32;
            wlo0_u4  = W_qlo_u4  + r0_off;
            wlo1_u4  = W_qlo_u4  + r1_off;
            whi0_u64 = W_qhi_u64 + r0_off;
            whi1_u64 = W_qhi_u64 + r1_off;
            sc0_ptr  = W_sc      + r0_off;
            sc1_ptr  = W_sc      + r1_off;
        }

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        // Prologue: stage X[0] -> sh_buf.sm_x[0] and launch W[0] streaming HBM loads before barrier
        lm_head_tc_load_x128<T_MAX>(H_in, sh_buf.sm_x[0], 0, H, T_act, tid);
        uint4    lo0   = ldg_stream_u4 (wlo0_u4  + p, l2_pol);
        uint4    lo1   = ldg_stream_u4 (wlo1_u4  + p, l2_pol);
        uint64_t hi0   = ldg_stream_u64(whi0_u64 + p, l2_pol);
        uint64_t hi1   = ldg_stream_u64(whi1_u64 + p, l2_pol);
        uint64_t sc0_4 = 0ULL;
        uint64_t sc1_4 = 0ULL;
        if (n_k512_k128 > 0) {
            sc0_4 = ldg_stream_u64(reinterpret_cast<const uint64_t*>(sc0_ptr) + p, l2_pol);
            sc1_4 = ldg_stream_u64(reinterpret_cast<const uint64_t*>(sc1_ptr) + p, l2_pol);
        }
        __syncthreads();

        for (int k128 = 0; k128 < n_k128; ++k128) {
            const int cur_buf  = k128 & 1;
            const int next_buf = cur_buf ^ 1;

            if (k128 + 1 < n_k128) {
                lm_head_tc_load_x128<T_MAX>(H_in, sh_buf.sm_x[next_buf], (k128 + 1) * 128, H, T_act, tid);
            }

            __half2 s0_h2, s1_h2;
            if (k128 < n_k512_k128) {
                const int src_lane = (g << 2) | (k128 & 3);
                const uint32_t s0_lo = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc0_4),       src_lane);
                const uint32_t s0_hi = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc0_4 >> 32), src_lane);
                const uint32_t s1_lo = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc1_4),       src_lane);
                const uint32_t s1_hi = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc1_4 >> 32), src_lane);
                const uint16_t s0_u16 = static_cast<uint16_t>(((p & 2) ? s0_hi : s0_lo) >> ((p & 1) * 16));
                const uint16_t s1_u16 = static_cast<uint16_t>(((p & 2) ? s1_hi : s1_lo) >> ((p & 1) * 16));
                s0_h2 = __half2half2(*reinterpret_cast<const __half*>(&s0_u16));
                s1_h2 = __half2half2(*reinterpret_cast<const __half*>(&s1_u16));
            } else {
                const uint16_t s0_u16 = ldg_stream_u16(reinterpret_cast<const uint16_t*>(sc0_ptr + k128 * 4 + p), l2_pol);
                const uint16_t s1_u16 = ldg_stream_u16(reinterpret_cast<const uint16_t*>(sc1_ptr + k128 * 4 + p), l2_pol);
                s0_h2 = __half2half2(*reinterpret_cast<const __half*>(&s0_u16));
                s1_h2 = __half2half2(*reinterpret_cast<const __half*>(&s1_u16));
            }

            const uint32_t lo0_arr[4] = { lo0.x, lo0.y, lo0.z, lo0.w };
            const uint32_t lo1_arr[4] = { lo1.x, lo1.y, lo1.z, lo1.w };

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t wlo0_q = lo0_arr[q];
                const uint32_t wlo1_q = lo1_arr[q];
                const uint32_t whi0_q = static_cast<uint32_t>(hi0 >> (q * 16));
                const uint32_t whi1_q = static_cast<uint32_t>(hi1 >> (q * 16));

                // half = 0 (weights 0..3 of this 8-weight word)
                {
                    uint32_t a0, a1, a2, a3;
                    lm_head_tc_unpack4_int6_scaled(wlo0_q, whi0_q, s0_h2, bias, a0, a2);
                    lm_head_tc_unpack4_int6_scaled(wlo1_q, whi1_q, s1_h2, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][0][q][nt * 8 + g][p];
                        lm_head_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
                // half = 1 (weights 4..7 of this 8-weight word)
                {
                    uint32_t a0, a1, a2, a3;
                    lm_head_tc_unpack4_int6_scaled(wlo0_q >> 16, whi0_q >> 8, s0_h2, bias, a0, a2);
                    lm_head_tc_unpack4_int6_scaled(wlo1_q >> 16, whi1_q >> 8, s1_h2, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][1][q][nt * 8 + g][p];
                        lm_head_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
            }

            if (k128 + 1 < n_k128) {
                const int nk = k128 + 1;
                lo0 = ldg_stream_u4 (wlo0_u4  + nk * 4 + p, l2_pol);
                lo1 = ldg_stream_u4 (wlo1_u4  + nk * 4 + p, l2_pol);
                hi0 = ldg_stream_u64(whi0_u64 + nk * 4 + p, l2_pol);
                hi1 = ldg_stream_u64(whi1_u64 + nk * 4 + p, l2_pol);
                if ((nk & 3) == 0 && nk < n_k512_k128) {
                    sc0_4 = ldg_stream_u64(reinterpret_cast<const uint64_t*>(sc0_ptr + nk * 4) + p, l2_pol);
                    sc1_4 = ldg_stream_u64(reinterpret_cast<const uint64_t*>(sc1_ptr + nk * 4) + p, l2_pol);
                }
                __syncthreads();
            }
        }

        int rb_ep = row_base;
        asm volatile("" : "+r"(rb_ep));
        const int row0    = rb_ep + warp * 16 + g;
        const int row1    = row0 + 8;
        const bool valid0 = (row0 < V);
        const bool valid1 = (row1 < V);

        if constexpr (WRITE_LOGITS) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int t_even = nt * 8 + 2 * p;
                const int t_odd  = t_even + 1;
                if (t_even < T_act) {
                    const size_t base_e = static_cast<size_t>(t_even) * V;
                    if (valid0) out_logits[base_e + row0] = acc[nt][0];
                    if (valid1) out_logits[base_e + row1] = acc[nt][2];
                }
                if (t_odd < T_act) {
                    const size_t base_o = static_cast<size_t>(t_odd) * V;
                    if (valid0) out_logits[base_o + row0] = acc[nt][1];
                    if (valid1) out_logits[base_o + row1] = acc[nt][3];
                }
            }
        }

        if constexpr (WRITE_LOGITS_F16) {
            int d_start = draft_logits_start_row;
            asm volatile("" : "+r"(d_start));
            __half* __restrict__ out_f16 = reinterpret_cast<__half*>(out_logits);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int t_even = nt * 8 + 2 * p;
                const int t_odd  = t_even + 1;
                if (t_even >= d_start && t_even < T_act) {
                    const size_t base_e = static_cast<size_t>(t_even - d_start) * static_cast<size_t>(V);
                    if (valid0) out_f16[base_e + row0] = __float2half_rn(acc[nt][0]);
                    if (valid1) out_f16[base_e + row1] = __float2half_rn(acc[nt][2]);
                }
                if (t_odd >= d_start && t_odd < T_act) {
                    const size_t base_o = static_cast<size_t>(t_odd - d_start) * static_cast<size_t>(V);
                    if (valid0) out_f16[base_o + row0] = __float2half_rn(acc[nt][1]);
                    if (valid1) out_f16[base_o + row1] = __float2half_rn(acc[nt][3]);
                }
            }
        }

        if constexpr (FUSE_SAMPLE_TOPK256) {
            __syncthreads();
            const int lr0 = warp * 16 + g;
            const int lr1 = lr0 + 8;
            const int base_cnt0 = (s256_use_pen && valid0) ? __ldg(token_counts + row0) : 0;
            const int base_cnt1 = (s256_use_pen && valid1) ? __ldg(token_counts + row1) : 0;
            auto apply_pen = [&](float v, int32_t row_id, int base_cnt, int t_row) -> float {
                if (!s256_use_pen) return v;
                int cnt = base_cnt;
                if (s256_apply_bp && t_row > 0) {
                    const int n_intra = (t_row < 16) ? t_row : 16;
                    for (int u = 0; u < n_intra; ++u) {
                        if (sh_intra[u] == row_id) ++cnt;
                    }
                }
                if (cnt > 0) v -= (s256_pres_pen + s256_freq_pen * static_cast<float>(cnt));
                return v;
            };
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int t_even = nt * 8 + 2 * p;
                const int t_odd  = t_even + 1;
                if (t_even < T_act) {
                    sh_buf.sh_ep[t_even][lr0] = valid0 ? apply_pen(acc[nt][0], row0, base_cnt0, t_even) : -1e30f;
                    sh_buf.sh_ep[t_even][lr1] = valid1 ? apply_pen(acc[nt][2], row1, base_cnt1, t_even) : -1e30f;
                }
                if (t_odd < T_act) {
                    sh_buf.sh_ep[t_odd][lr0] = valid0 ? apply_pen(acc[nt][1], row0, base_cnt0, t_odd) : -1e30f;
                    sh_buf.sh_ep[t_odd][lr1] = valid1 ? apply_pen(acc[nt][3], row1, base_cnt1, t_odd) : -1e30f;
                }
            }
            __syncthreads();
            const int k_eff = s256_k_top;
            const int base_id = row_base + lane;
            for (int d = warp; d < T_act; d += NWARPS) {
                float rv[4];
                #pragma unroll
                for (int m = 0; m < 4; ++m) rv[m] = sh_buf.sh_ep[d][m * 32 + lane];
                for (int step = 0; step < k_eff; ++step) {
                    float   bv = rv[0];
                    int32_t bi = (rv[0] > -1e29f) ? base_id : 0x7fffffff;
                    #pragma unroll
                    for (int m = 1; m < 4; ++m) {
                        const int32_t id_m = (rv[m] > -1e29f) ? (base_id + m * 32) : 0x7fffffff;
                        if (rv[m] > bv || (rv[m] == bv && id_m < bi)) { bv = rv[m]; bi = id_m; }
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const float   ov = __shfl_xor_sync(0xffffffffu, bv, o);
                        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    const float   worst_v = sh_top_v[d][k_eff - 1];
                    const int32_t worst_i = sh_top_i[d][k_eff - 1];
                    if (bi == 0x7fffffff || bv < worst_v || (bv == worst_v && bi >= worst_i)) break;

                    const float   cur_v = (lane < k_eff) ? sh_top_v[d][lane] : -1e30f;
                    const int32_t cur_i = (lane < k_eff) ? sh_top_i[d][lane] : 0x7fffffff;
                    const bool beat = (lane < k_eff) && (bv > cur_v || (bv == cur_v && bi < cur_i));
                    const uint32_t bmask = __ballot_sync(0xffffffffu, beat);
                    const int pos = __ffs(bmask) - 1;
                    const float   prev_v = __shfl_up_sync(0xffffffffu, cur_v, 1);
                    const int32_t prev_i = __shfl_up_sync(0xffffffffu, cur_i, 1);
                    if (lane < k_eff) {
                        if (lane == pos) {
                            sh_top_v[d][lane] = bv;
                            sh_top_i[d][lane] = bi;
                        } else if (lane > pos) {
                            sh_top_v[d][lane] = prev_v;
                            sh_top_i[d][lane] = prev_i;
                        }
                    }
                    __syncwarp();
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (base_id + m * 32 == bi) rv[m] = -1e30f;
                    }
                }
            }
        }

        if constexpr (FUSE_ARGMAX || FUSE_DRAFT_TOPK) {
            int d_start_k = 0;
            int B_d_k     = 0;
            int lr0       = 0;
            int lr1       = 0;
            bool ok0      = false;
            bool ok1      = false;
            if constexpr (FUSE_DRAFT_TOPK) {
                __syncthreads();
                d_start_k = draft_logits_start_row;
                int mask_id = draft_mask_id;
                asm volatile("" : "+r"(d_start_k), "+r"(mask_id));
                B_d_k = (T_act > d_start_k) ? ((T_act - d_start_k < 16) ? (T_act - d_start_k) : 16) : 0;
                lr0 = warp * 16 + g;
                lr1 = lr0 + 8;
                ok0 = valid0 && (row0 != mask_id);
                ok1 = valid1 && (row1 != mask_id);
            }

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int t_even = nt * 8 + 2 * p;
                const int t_odd  = t_even + 1;

                if constexpr (FUSE_DRAFT_TOPK) {
                    const int de = t_even - d_start_k;
                    if (de >= 0 && de < B_d_k) {
                        sh_buf.sh_ep[de][lr0] = ok0 ? acc[nt][0] : -3.402823466e+38f;
                        sh_buf.sh_ep[de][lr1] = ok1 ? acc[nt][2] : -3.402823466e+38f;
                    }
                    const int do_ = t_odd - d_start_k;
                    if (do_ >= 0 && do_ < B_d_k) {
                        sh_buf.sh_ep[do_][lr0] = ok0 ? acc[nt][1] : -3.402823466e+38f;
                        sh_buf.sh_ep[do_][lr1] = ok1 ? acc[nt][3] : -3.402823466e+38f;
                    }
                }

                if constexpr (FUSE_ARGMAX) {
                    float   ve = valid0 ? acc[nt][0] : -3.402823466e+38f;
                    int32_t ie = valid0 ? row0 : 0x7fffffff;
                    if (valid1) {
                        const float v1 = acc[nt][2];
                        if (v1 > ve || (v1 == ve && row1 < ie)) { ve = v1; ie = row1; }
                    }

                    float   vo = valid0 ? acc[nt][1] : -3.402823466e+38f;
                    int32_t io = valid0 ? row0 : 0x7fffffff;
                    if (valid1) {
                        const float v1 = acc[nt][3];
                        if (v1 > vo || (v1 == vo && row1 < io)) { vo = v1; io = row1; }
                    }

                    #pragma unroll
                    for (int o = 16; o >= 4; o >>= 1) {
                        const float   ove = __shfl_down_sync(0xffffffffu, ve, o);
                        const int32_t oie = __shfl_down_sync(0xffffffffu, ie, o);
                        if (ove > ve || (ove == ve && oie < ie)) { ve = ove; ie = oie; }

                        const float   ovo = __shfl_down_sync(0xffffffffu, vo, o);
                        const int32_t oio = __shfl_down_sync(0xffffffffu, io, o);
                        if (ovo > vo || (ovo == vo && oio < io)) { vo = ovo; io = oio; }
                    }

                    if (g == 0) {
                        if (t_even < T_act) {
                            const float   bv = sh_best_v[warp][t_even];
                            const int32_t bi = sh_best_i[warp][t_even];
                            if (ve > bv || (ve == bv && ie < bi)) {
                                sh_best_v[warp][t_even] = ve;
                                sh_best_i[warp][t_even] = ie;
                            }
                        }
                        if (t_odd < T_act) {
                            const float   bv = sh_best_v[warp][t_odd];
                            const int32_t bi = sh_best_i[warp][t_odd];
                            if (vo > bv || (vo == bv && io < bi)) {
                                sh_best_v[warp][t_odd] = vo;
                                sh_best_i[warp][t_odd] = io;
                            }
                        }
                    }
                }
            }

            if constexpr (FUSE_DRAFT_TOPK) {
                __syncthreads();
                const int k_eff = (draft_topk_k > 20) ? 20 : ((draft_topk_k < 1) ? 1 : draft_topk_k);
                for (int d = warp; d < B_d_k; d += NWARPS) {
                    float rv[4];
                    float lm = -3.402823466e+38f;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const float v = sh_buf.sh_ep[d][m * 32 + lane];
                        rv[m] = v;
                        if (v > lm) lm = v;
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
                    if (lm > -1e30f) {
                        float ls = 0.0f;
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (rv[m] > -1e30f) ls += __expf(rv[m] - lm);
                        }
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
                        if (lane == 0) {
                            const float old_m = sh_d_max[d];
                            const float old_s = sh_d_sum[d];
                            const float new_m = fmaxf(old_m, lm);
                            float new_s = ls * __expf(lm - new_m);
                            if (old_m > -1e30f) new_s += old_s * __expf(old_m - new_m);
                            sh_d_max[d] = new_m;
                            sh_d_sum[d] = new_s;
                        }
                    }
                    const int base_id = row_base + lane;
                    for (int step = 0; step < k_eff; ++step) {
                        float   bv = rv[0];
                        int32_t bi = (rv[0] > -1e30f) ? base_id : 0x7fffffff;
                        #pragma unroll
                        for (int m = 1; m < 4; ++m) {
                            const int32_t id_m = (rv[m] > -1e30f) ? (base_id + m * 32) : 0x7fffffff;
                            if (rv[m] > bv || (rv[m] == bv && id_m < bi)) { bv = rv[m]; bi = id_m; }
                        }
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            const float   ov = __shfl_xor_sync(0xffffffffu, bv, o);
                            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        const float   worst_v = sh_top_v[d][k_eff - 1];
                        const int32_t worst_i = sh_top_i[d][k_eff - 1];
                        if (bi == 0x7fffffff || bv < worst_v || (bv == worst_v && bi >= worst_i)) break;

                        const float   cur_v = (lane < k_eff) ? sh_top_v[d][lane] : -3.402823466e+38f;
                        const int32_t cur_i = (lane < k_eff) ? sh_top_i[d][lane] : 0x7fffffff;
                        const bool beat = (lane < k_eff) && (bv > cur_v || (bv == cur_v && bi < cur_i));
                        const uint32_t bmask = __ballot_sync(0xffffffffu, beat);
                        const int pos = __ffs(bmask) - 1;
                        const float   prev_v = __shfl_up_sync(0xffffffffu, cur_v, 1);
                        const int32_t prev_i = __shfl_up_sync(0xffffffffu, cur_i, 1);
                        if (lane < k_eff) {
                            if (lane == pos) {
                                sh_top_v[d][lane] = bv;
                                sh_top_i[d][lane] = bi;
                            } else if (lane > pos) {
                                sh_top_v[d][lane] = prev_v;
                                sh_top_i[d][lane] = prev_i;
                            }
                        }
                        __syncwarp();
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (base_id + m * 32 == bi) rv[m] = -3.402823466e+38f;
                        }
                    }
                }
            }
        }

        if (row_base + gridDim.x * BM_CTA < V) {
            __syncthreads();
        }
    }

    if constexpr (FUSE_ARGMAX) {
        __syncthreads();
        if (tid < T_act) {
            float   bv = sh_best_v[0][tid];
            int32_t bi = sh_best_i[0][tid];
            #pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                const float   wv = sh_best_v[w][tid];
                const int32_t wi = sh_best_i[w][tid];
                if (wv > bv || (wv == bv && wi < bi)) { bv = wv; bi = wi; }
            }
            const size_t out_off = static_cast<size_t>(blockIdx.x) * T_act + tid;
            block_max_val[out_off] = bv;
            block_max_idx[out_off] = bi;
        }
    }

    if constexpr (FUSE_SAMPLE_TOPK256) {
        __syncthreads();
        const int b  = static_cast<int>(blockIdx.x);
        const int nb = static_cast<int>(gridDim.x);
        const int k_eff_end = s256_k_top;
        const int tot_k = T_act * k_eff_end;
        for (int idx = tid; idx < tot_k; idx += 256) {
            const int t_row = idx / k_eff_end;
            const int k     = idx - t_row * k_eff_end;
            const size_t out_off = (static_cast<size_t>(t_row) * nb + b) * k_eff_end + k;
            block_max_val[out_off] = sh_top_v[t_row][k];
            block_max_idx[out_off] = sh_top_i[t_row][k];
        }
    }

    if constexpr (FUSE_DRAFT_TOPK) {
        if constexpr (!FUSE_ARGMAX) __syncthreads();
        const int b  = static_cast<int>(blockIdx.x);
        const int nb = static_cast<int>(gridDim.x);
        const int d_start_end = draft_logits_start_row;
        const int bd = (T_act > d_start_end) ? ((T_act - d_start_end < 16) ? (T_act - d_start_end) : 16) : 0;
        const int k_eff_end = (draft_topk_k > 20) ? 20 : ((draft_topk_k < 1) ? 1 : draft_topk_k);
        if (tid < bd) {
            draft_blk_max[static_cast<size_t>(tid) * nb + b] = sh_d_max[tid];
            draft_blk_sum[static_cast<size_t>(tid) * nb + b] = sh_d_sum[tid];
        }
        const int tot_k = bd * k_eff_end;
        for (int idx = tid; idx < tot_k; idx += 256) {
            const int d = idx / k_eff_end;
            const int k = idx - d * k_eff_end;
            const size_t out_off = (static_cast<size_t>(d) * nb + b) * k_eff_end + k;
            draft_blk_val[out_off] = sh_top_v[d][k];
            draft_blk_idx[out_off] = sh_top_i[d][k];
        }
    }
}

// Tiny <<<T_act, 256>>> Stage-2 Batched Argmax reducer over block_max_{val,idx}[n_blocks, T_act]
__global__ void lm_head_argmax_batch_stage2_kernel(
    const float*   __restrict__ block_max_val, // [n_blocks, T_act]
    const int32_t* __restrict__ block_max_idx, // [n_blocks, T_act]
    int32_t*       __restrict__ out_tok,       // [T_act]
    int n_blocks,
    int T_act
) {
    const int t = blockIdx.x;
    if (t >= T_act) return;
    const int tid = threadIdx.x; // 0..255
    float   v   = -3.402823466e+38f;
    int32_t idx = 0x7fffffff;
    for (int b = tid; b < n_blocks; b += blockDim.x) {
        const size_t off = static_cast<size_t>(b) * T_act + t;
        const float   bv = block_max_val[off];
        const int32_t bi = block_max_idx[off];
        if (bv > v || (bv == v && bi < idx)) { v = bv; idx = bi; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, v, o);
        const int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];
    if ((tid & 31) == 0) {
        sh_v[tid >> 5] = v;
        sh_i[tid >> 5] = idx;
    }
    __syncthreads();
    if (tid < 32) {
        float   vv = (tid < 8) ? sh_v[tid] : -3.402823466e+38f;
        int32_t ii = (tid < 8) ? sh_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, vv, o);
            const int32_t oi = __shfl_down_sync(0xffffffffu, ii, o);
            if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
        }
        if (tid == 0) optc_store_release_sys_s32(&out_tok[t], ii);
    }
}

static constexpr int kLmHeadTcBatchDefaultBlocks = 680; // 170 SMs x 4 CTAs/SM (exact 1-wave persistent grid)

template <int T_MAX>
inline void launch_lm_head_int6_g32_tc_batch_impl(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    float* out_logits,
    int T_act, int V, int H,
    cudaStream_t stream,
    float* block_max_val,
    int32_t* block_max_idx,
    int32_t* out_tok,
    int max_blocks
) {
    const int row_tiles = (V + 127) / 128;
    const bool fuse_argmax  = (block_max_val != nullptr && block_max_idx != nullptr && out_tok != nullptr);
    const bool write_logits = (out_logits != nullptr);

    if constexpr (T_MAX <= 16) {
        if (optc_use_lmhead_t16_v3() && H >= 256 && (H % 256) == 0) {
            const int y4_mode = optc_lmhead_tail_y4_mode();
            if (y4_mode != 0) {
                if (fuse_argmax && !write_logits) {
                    const int n_blocks = launch_lm_head_y4_bk256_dispatch<T_MAX, true, false>(
                        H_in, W_qlo, W_qhi, W_sc, nullptr, block_max_val, block_max_idx,
                        V, H, T_act, y4_mode, max_blocks, 0, stream);
                    lm_head_argmax_batch_stage2_kernel<<<T_act, 256, 0, stream>>>(
                        block_max_val, block_max_idx, out_tok, n_blocks, T_act);
                    return;
                }
                if (fuse_argmax && write_logits) {
                    const int n_blocks = launch_lm_head_y4_bk256_dispatch<T_MAX, true, true>(
                        H_in, W_qlo, W_qhi, W_sc, out_logits, block_max_val, block_max_idx,
                        V, H, T_act, y4_mode, max_blocks, 0, stream);
                    lm_head_argmax_batch_stage2_kernel<<<T_act, 256, 0, stream>>>(
                        block_max_val, block_max_idx, out_tok, n_blocks, T_act);
                    return;
                }
                if (write_logits) {
                    launch_lm_head_y4_bk256_dispatch<T_MAX, false, true>(
                        H_in, W_qlo, W_qhi, W_sc, out_logits, nullptr, nullptr,
                        V, H, T_act, y4_mode, max_blocks, 0, stream);
                    return;
                }
            }
            if (fuse_argmax && !write_logits) {
                const int cap = (max_blocks < 340) ? max_blocks : 340;
                int n_blocks = (row_tiles < cap) ? row_tiles : cap;
                if (n_blocks < 1) n_blocks = 1;
                lm_head_int6_g32_v3_tc_bk256_kernel<T_MAX, true, false><<<n_blocks, 256, 0, stream>>>(
                    H_in, W_qlo, W_qhi, W_sc, nullptr, block_max_val, block_max_idx, V, H, T_act);
                lm_head_argmax_batch_stage2_kernel<<<T_act, 256, 0, stream>>>(
                    block_max_val, block_max_idx, out_tok, n_blocks, T_act);
                return;
            }
            if (fuse_argmax && write_logits) {
                const int cap = (max_blocks < 170) ? max_blocks : 170;
                int n_blocks = (row_tiles < cap) ? row_tiles : cap;
                if (n_blocks < 1) n_blocks = 1;
                lm_head_int6_g32_v3_tc_bk256_kernel<T_MAX, true, true><<<n_blocks, 256, 0, stream>>>(
                    H_in, W_qlo, W_qhi, W_sc, out_logits, block_max_val, block_max_idx, V, H, T_act);
                lm_head_argmax_batch_stage2_kernel<<<T_act, 256, 0, stream>>>(
                    block_max_val, block_max_idx, out_tok, n_blocks, T_act);
                return;
            }
            if (write_logits) {
                const int cap = (T_MAX <= 8) ? 170 : 340;
                int n_blocks = (row_tiles < cap) ? row_tiles : cap;
                if (n_blocks < 1) n_blocks = 1;
                lm_head_int6_g32_v3_tc_bk256_kernel<T_MAX, false, true><<<n_blocks, 256, 0, stream>>>(
                    H_in, W_qlo, W_qhi, W_sc, out_logits, nullptr, nullptr, V, H, T_act);
                return;
            }
        }
    }

    int n_blocks = fuse_argmax ? ((row_tiles < max_blocks) ? row_tiles : max_blocks) : row_tiles;
    if (n_blocks < 1) n_blocks = 1;

    if (fuse_argmax && !write_logits) {
        lm_head_int6_g32_tc_batch_argmax_kernel<T_MAX, true, false><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr, block_max_val, block_max_idx, V, H, T_act);
        lm_head_argmax_batch_stage2_kernel<<<T_act, 256, 0, stream>>>(
            block_max_val, block_max_idx, out_tok, n_blocks, T_act);
    } else if (fuse_argmax && write_logits) {
        lm_head_int6_g32_tc_batch_argmax_kernel<T_MAX, true, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, out_logits, block_max_val, block_max_idx, V, H, T_act);
        lm_head_argmax_batch_stage2_kernel<<<T_act, 256, 0, stream>>>(
            block_max_val, block_max_idx, out_tok, n_blocks, T_act);
    } else if (write_logits) {
        lm_head_int6_g32_tc_batch_argmax_kernel<T_MAX, false, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, out_logits, nullptr, nullptr, V, H, T_act);
    }
}

inline bool optc_d1c_lmhead64() noexcept {
    static const bool v = []() -> bool {
        const char* e = std::getenv("OPTC_QWEN4_D1C_LMHEAD64");
        if (!e || !*e) return true;
        if (e[0] == '0' && e[1] == '\0') return false;
        if ((e[0] == 'f' || e[0] == 'F') && (e[1] == 'a' || e[1] == 'A') && (e[2] == 'l' || e[2] == 'L') && (e[3] == 's' || e[3] == 'S') && (e[4] == 'e' || e[4] == 'E') && e[5] == '\0') return false;
        if ((e[0] == 'o' || e[0] == 'O') && (e[1] == 'f' || e[1] == 'F') && (e[2] == 'f' || e[2] == 'F') && e[3] == '\0') return false;
        if ((e[0] == 'n' || e[0] == 'N') && (e[1] == 'o' || e[1] == 'O') && e[2] == '\0') return false;
        return true;
    }();
    return v;
}

// Phase 2 D1c: Single-Pass `T=32/64` BK=256 INT6-g32 LM Head (`WRITE_LOGITS=true`)
//   - Eliminates 2x weight reload (826 MiB -> 413 MiB) at c=64 and old v5 BK=128 fallback at c=32!
//   - T_MAX=32: double-buffered sm_x (33.8 KiB <= 48 KiB), 2 CTAs/SM, 0 B spills.
//   - T_MAX=64: single-stage sm_x (33.3 KiB <= 48 KiB) + 1-step-ahead register weight prefetch +
//     2-half sh_ep[32][128] (16 KiB unioned) -> 33.3 KiB SMEM, 2 CTAs/SM, 0 B spills, 0-ULP exact!
template <int T_MAX>
__global__ void __launch_bounds__(256, 2)
lm_head_int6_g32_y4_prefetch_bk256_b64_kernel(
    const __nv_bfloat16* __restrict__ H_in,   // [T_act, H] BF16
    const uint32_t*      __restrict__ W_qlo,  // [V, H/8]
    const uint16_t*      __restrict__ W_qhi,  // [V, H/8]
    const __half*        __restrict__ W_sc,   // [V, H/32]
    float*               __restrict__ Logits, // [T_act, V] FP32
    int V,
    int H,
    int T_act
) {
    static_assert(T_MAX == 32 || T_MAX == 64, "T_MAX must be 32 or 64");
    constexpr int NWARPS   = 8;
    constexpr int BM_CTA   = NWARPS * 16; // 128 vocab rows / CTA
    constexpr int N_TILES  = T_MAX / 8;
    constexpr int X_STAGES = (T_MAX <= 32) ? 2 : 1;
    constexpr int EP_ROWS  = 32;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int p    = lane & 3;

    union ShTcB64 {
        uint2 sm_x[X_STAGES][2][8][T_MAX + 1][4];
        float sh_ep[EP_ROWS][128];
    };
    __shared__ alignas(16) ShTcB64 sh_buf;

    const int n_k256      = H >> 8;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const int n_g32       = H >> 5;
    const __half2 bias    = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int row_base = static_cast<int>(blockIdx.x) * BM_CTA; row_base < V; row_base += static_cast<int>(gridDim.x) * BM_CTA) {
        const uint32_t *wlo0, *wlo1;
        const uint16_t *whi0, *whi1;
        const __half   *sc0,  *sc1;
        {
            const int r0 = row_base + warp * 16 + g;
            const int r1 = r0 + 8;
            const size_t s0 = static_cast<size_t>((r0 < V) ? r0 : 0);
            const size_t s1 = static_cast<size_t>((r1 < V) ? r1 : 0);
            wlo0 = W_qlo + s0 * stride_w;
            wlo1 = W_qlo + s1 * stride_w;
            whi0 = W_qhi + s0 * stride_w;
            whi1 = W_qhi + s1 * stride_w;
            sc0  = W_sc  + s0 * n_g32;
            sc1  = W_sc  + s1 * n_g32;
        }

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        lmh_v3_tc_load_x256_satf<T_MAX>(H_in, sh_buf.sm_x[0], 0, H, T_act, tid);
        uint4 lo0_a, lo0_b, lo1_a, lo1_b;
        lmh_r2_ldg_stream_256b_nopf(wlo0 + p * 8, l2_pol, lo0_a, lo0_b);
        lmh_r2_ldg_stream_256b_nopf(wlo1 + p * 8, l2_pol, lo1_a, lo1_b);
        uint4 hi0_u4     = lmh_r2_ldg_stream_na_u4(whi0 + p * 8, l2_pol);
        uint4 hi1_u4     = lmh_r2_ldg_stream_na_u4(whi1 + p * 8, l2_pol);
        uint32_t sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + p * 2, l2_pol);
        uint32_t sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + p * 2, l2_pol);
        __syncthreads();

        for (int k256 = 0; k256 < n_k256; ++k256) {
            const int cur_buf  = (X_STAGES == 2) ? (k256 & 1) : 0;
            const int next_buf = (X_STAGES == 2) ? (cur_buf ^ 1) : 0;
            uint4 n_lo0_a, n_lo0_b, n_lo1_a, n_lo1_b, n_hi0_u4, n_hi1_u4;
            uint32_t n_sc0_u32 = 0u, n_sc1_u32 = 0u;
            if (k256 + 1 < n_k256) {
                const int nk = k256 + 1;
                lmh_r2_ldg_stream_256b_nopf(wlo0 + nk * 32 + p * 8, l2_pol, n_lo0_a, n_lo0_b);
                lmh_r2_ldg_stream_256b_nopf(wlo1 + nk * 32 + p * 8, l2_pol, n_lo1_a, n_lo1_b);
                n_hi0_u4  = lmh_r2_ldg_stream_na_u4(whi0 + nk * 32 + p * 8, l2_pol);
                n_hi1_u4  = lmh_r2_ldg_stream_na_u4(whi1 + nk * 32 + p * 8, l2_pol);
                n_sc0_u32 = lmh_r2_ldg_stream_na_u32(sc0 + nk * 8 + p * 2, l2_pol);
                n_sc1_u32 = lmh_r2_ldg_stream_na_u32(sc1 + nk * 8 + p * 2, l2_pol);
                if constexpr (X_STAGES == 2) {
                    lmh_v3_tc_load_x256_satf<T_MAX>(H_in, sh_buf.sm_x[next_buf], nk * 256, H, T_act, tid);
                }
            }

            const __half2 sc0_h2 = *reinterpret_cast<const __half2*>(&sc0_u32);
            const __half2 sc1_h2 = *reinterpret_cast<const __half2*>(&sc1_u32);
            const __half2 s0_a = __low2half2(sc0_h2);
            const __half2 s0_b = __high2half2(sc0_h2);
            const __half2 s1_a = __low2half2(sc1_h2);
            const __half2 s1_b = __high2half2(sc1_h2);

            const uint32_t lo0_w[8] = {lo0_a.x, lo0_a.y, lo0_a.z, lo0_a.w, lo0_b.x, lo0_b.y, lo0_b.z, lo0_b.w};
            const uint32_t lo1_w[8] = {lo1_a.x, lo1_a.y, lo1_a.z, lo1_a.w, lo1_b.x, lo1_b.y, lo1_b.z, lo1_b.w};
            const uint32_t hi0_w[8] = {
                hi0_u4.x, hi0_u4.x >> 16, hi0_u4.y, hi0_u4.y >> 16,
                hi0_u4.z, hi0_u4.z >> 16, hi0_u4.w, hi0_u4.w >> 16
            };
            const uint32_t hi1_w[8] = {
                hi1_u4.x, hi1_u4.x >> 16, hi1_u4.y, hi1_u4.y >> 16,
                hi1_u4.z, hi1_u4.z >> 16, hi1_u4.w, hi1_u4.w >> 16
            };

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const __half2 s0   = (sub < 4) ? s0_a : s0_b;
                const __half2 s1   = (sub < 4) ? s1_a : s1_b;
                const uint32_t wl0 = lo0_w[sub];
                const uint32_t wl1 = lo1_w[sub];
                const uint32_t wh0 = hi0_w[sub];
                const uint32_t wh1 = hi1_w[sub];
                {
                    uint32_t a0, a1, a2, a3;
                    lmh_r2_tc_unpack4_int6_scaled(wl0, wh0, s0, bias, a0, a2);
                    lmh_r2_tc_unpack4_int6_scaled(wl1, wh1, s1, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][0][sub][nt * 8 + g][p];
                        lmh_r2_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
                {
                    uint32_t a0, a1, a2, a3;
                    lmh_r2_tc_unpack4_int6_scaled(wl0 >> 16, wh0 >> 8, s0, bias, a0, a2);
                    lmh_r2_tc_unpack4_int6_scaled(wl1 >> 16, wh1 >> 8, s1, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][1][sub][nt * 8 + g][p];
                        lmh_r2_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
            }

            if (k256 + 1 < n_k256) {
                lo0_a   = n_lo0_a;
                lo0_b   = n_lo0_b;
                lo1_a   = n_lo1_a;
                lo1_b   = n_lo1_b;
                hi0_u4  = n_hi0_u4;
                hi1_u4  = n_hi1_u4;
                sc0_u32 = n_sc0_u32;
                sc1_u32 = n_sc1_u32;
                if constexpr (X_STAGES == 1) {
                    __syncthreads();
                    lmh_v3_tc_load_x256_satf<T_MAX>(H_in, sh_buf.sm_x[0], (k256 + 1) * 256, H, T_act, tid);
                }
                __syncthreads();
            }
        }

        int rb_ep = row_base;
        asm volatile("" : "+r"(rb_ep));
        const int lr0 = warp * 16 + g;
        const int lr1 = lr0 + 8;
        const bool full_128 = (rb_ep + 128 <= V);

        constexpr int N_HALVES = T_MAX / EP_ROWS;
        #pragma unroll
        for (int hf = 0; hf < N_HALVES; ++hf) {
            const int t_base = hf * EP_ROWS;
            if (t_base >= T_act) break;
            const int t_cnt = ((T_act - t_base) < EP_ROWS) ? (T_act - t_base) : EP_ROWS;
            __syncthreads();
            #pragma unroll
            for (int nt = 0; nt < (EP_ROWS / 8); ++nt) {
                const int nt_g   = hf * (EP_ROWS / 8) + nt;
                const int t_even = nt * 8 + 2 * p;
                const int t_odd  = t_even + 1;
                if (t_even < t_cnt) {
                    sh_buf.sh_ep[t_even][lr0] = acc[nt_g][0];
                    sh_buf.sh_ep[t_even][lr1] = acc[nt_g][2];
                }
                if (t_odd < t_cnt) {
                    sh_buf.sh_ep[t_odd][lr0] = acc[nt_g][1];
                    sh_buf.sh_ep[t_odd][lr1] = acc[nt_g][3];
                }
            }
            __syncthreads();
            for (int t = warp; t < t_cnt; t += NWARPS) {
                float* dst = Logits + static_cast<size_t>(t_base + t) * V + rb_ep;
                if (full_128 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    const float4 v = reinterpret_cast<const float4*>(&sh_buf.sh_ep[t][0])[lane];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                                 :: "l"(dst + lane * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
                    reinterpret_cast<float4*>(dst)[lane] = v;
#endif
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int col = lane * 4 + i;
                        if (rb_ep + col < V) dst[col] = sh_buf.sh_ep[t][col];
                    }
                }
            }
        }

        if (row_base + static_cast<int>(gridDim.x) * BM_CTA < V) {
            __syncthreads();
        }
    }
}

// Phase 2 D1c Iter-2: Double-Buffered BK=128 Single-Pass `T=64` INT6-g32 LM Head (`WRITE_LOGITS=true`)
//   - 2-stage `sm_x[2][2][4][65][4]` (33.3 KiB <= 48 KiB SMEM) -> ONLY 1 barrier/step, 100% overlapped
//     W prefetch + sm_x load + MMA, HALF the weight-prefetch regs vs BK=256!
__device__ __forceinline__ void lmh_v3_tc_load_x128_satf_b64(
    const __nv_bfloat16* __restrict__ H_in,
    uint2 (&sm_x_buf)[2][4][65][4],
    int k_base,
    int H,
    int T_act,
    int tid
) {
    constexpr int TOTAL_U4 = 64 * 16; // 64 tokens x 16 uint4s (128 BF16) = 1024 -> 4 iters/thread
    #pragma unroll
    for (int idx = tid; idx < TOTAL_U4; idx += 256) {
        const int t   = idx >> 4; // 0..63
        const int c   = idx & 15; // 0..15
        const int p   = c >> 2;   // 0..3
        const int sub = c & 3;    // 0..3
        uint2 u0 = make_uint2(0u, 0u);
        uint2 u1 = make_uint2(0u, 0u);
        if (t < T_act) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                H_in + static_cast<size_t>(t) * H + k_base + c * 8));
            u0.x = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.x);
            u0.y = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.y);
            u1.x = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.z);
            u1.y = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.w);
        }
        sm_x_buf[0][sub][t][p] = u0;
        sm_x_buf[1][sub][t][p] = u1;
    }
}

// Phase 2 D1c Iter-4: 4-Warp (128T, 3 CTAs/SM = 510 CTAs!) 2-Stage Streaming BK=128 LM Head for T=33..64
template <int N_THREADS = 128>
__device__ __forceinline__ void lmh_v3_tc_load_x128_satf_b64_4w(
    const __nv_bfloat16* __restrict__ H_in,
    uint2 (&sm_x_buf)[2][4][64][4],
    int k_base,
    int H,
    int T_act,
    int tid
) {
    constexpr int TOTAL_U4 = 64 * 16; // 1024 uint4s -> 8 iters/thread @ 128T
    #pragma unroll
    for (int idx = tid; idx < TOTAL_U4; idx += N_THREADS) {
        const int t   = idx >> 4;
        const int c   = idx & 15;
        const int p   = c >> 2;
        const int sub = c & 3;
        uint2 u0 = make_uint2(0u, 0u);
        uint2 u1 = make_uint2(0u, 0u);
        if (t < T_act) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                H_in + static_cast<size_t>(t) * H + k_base + c * 8));
            u0.x = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.x);
            u0.y = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.y);
            u1.x = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.z);
            u1.y = lmh_v3_bf16x2_to_f16x2_satf_u32(raw.w);
        }
        sm_x_buf[0][sub][t][p] = u0;
        sm_x_buf[1][sub][t][p] = u1;
    }
}

__global__ void __launch_bounds__(128, 3)
lm_head_int6_g32_y4_prefetch_bk128_b64_kernel(
    const __nv_bfloat16* __restrict__ H_in,   // [T_act, H] BF16
    const uint32_t*      __restrict__ W_qlo,  // [V, H/8]
    const uint16_t*      __restrict__ W_qhi,  // [V, H/8]
    const __half*        __restrict__ W_sc,   // [V, H/32]
    float*               __restrict__ Logits, // [T_act, V] FP32
    int V,
    int H,
    int T_act
) {
    constexpr int T_MAX   = 64;
    constexpr int NWARPS  = 4;
    constexpr int BM_CTA  = NWARPS * 16; // 64 vocab rows / CTA
    constexpr int N_TILES = T_MAX / 8;   // 8
    constexpr int EP_ROWS = 32;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int p    = lane & 3;

    union ShTcBk128 {
        uint2 sm_x[2][2][4][64][4]; // 32,768 B (exact 3 CTAs/SM <= 99 KiB!)
        float sh_ep[EP_ROWS][64];   //  8,192 B
    };
    __shared__ alignas(16) ShTcBk128 sh_buf;

    const int n_k128      = H >> 7;
    const size_t stride_w = static_cast<size_t>(H >> 3);
    const int n_g32       = H >> 5;
    const __half2 bias    = __float2half2_rn(-1055.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int row_base = static_cast<int>(blockIdx.x) * BM_CTA; row_base < V; row_base += static_cast<int>(gridDim.x) * BM_CTA) {
        const uint32_t *wlo0, *wlo1;
        const uint16_t *whi0, *whi1;
        const __half   *sc0,  *sc1;
        {
            const int r0 = row_base + warp * 16 + g;
            const int r1 = r0 + 8;
            const size_t s0 = static_cast<size_t>((r0 < V) ? r0 : 0);
            const size_t s1 = static_cast<size_t>((r1 < V) ? r1 : 0);
            wlo0 = W_qlo + s0 * stride_w;
            wlo1 = W_qlo + s1 * stride_w;
            whi0 = W_qhi + s0 * stride_w;
            whi1 = W_qhi + s1 * stride_w;
            sc0  = W_sc  + s0 * n_g32;
            sc1  = W_sc  + s1 * n_g32;
        }

        float acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        auto load_w128 = [&](int k128, uint4& lo0, uint4& lo1, uint64_t& hi0, uint64_t& hi1) {
            lo0 = lmh_r2_ldg_stream_na_u4 (wlo0 + k128 * 16 + p * 4, l2_pol);
            lo1 = lmh_r2_ldg_stream_na_u4 (wlo1 + k128 * 16 + p * 4, l2_pol);
            hi0 = ldg_stream_u64(reinterpret_cast<const uint64_t*>(whi0 + k128 * 16 + p * 4), l2_pol);
            hi1 = ldg_stream_u64(reinterpret_cast<const uint64_t*>(whi1 + k128 * 16 + p * 4), l2_pol);
        };

        lmh_v3_tc_load_x128_satf_b64_4w<128>(H_in, sh_buf.sm_x[0], 0, H, T_act, tid);
        uint4 lo0, lo1;
        uint64_t hi0, hi1;
        load_w128(0, lo0, lo1, hi0, hi1);
        uint64_t sc0_4 = ldg_stream_u64(reinterpret_cast<const uint64_t*>(sc0) + p, l2_pol);
        uint64_t sc1_4 = ldg_stream_u64(reinterpret_cast<const uint64_t*>(sc1) + p, l2_pol);
        __syncthreads();

        for (int k128 = 0; k128 < n_k128; ++k128) {
            const int cur_buf  = k128 & 1;
            const int next_buf = cur_buf ^ 1;
            uint4 n_lo0, n_lo1;
            uint64_t n_hi0, n_hi1;
            if (k128 + 1 < n_k128) {
                load_w128(k128 + 1, n_lo0, n_lo1, n_hi0, n_hi1);
                lmh_v3_tc_load_x128_satf_b64_4w<128>(H_in, sh_buf.sm_x[next_buf], (k128 + 1) * 128, H, T_act, tid);
            }

            const int src_lane = (g << 2) | (k128 & 3);
            const uint32_t s0_lo = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc0_4),       src_lane);
            const uint32_t s0_hi = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc0_4 >> 32), src_lane);
            const uint32_t s1_lo = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc1_4),       src_lane);
            const uint32_t s1_hi = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc1_4 >> 32), src_lane);
            const uint16_t s0_u16 = static_cast<uint16_t>(((p & 2) ? s0_hi : s0_lo) >> ((p & 1) * 16));
            const uint16_t s1_u16 = static_cast<uint16_t>(((p & 2) ? s1_hi : s1_lo) >> ((p & 1) * 16));
            const __half2 s0 = __half2half2(*reinterpret_cast<const __half*>(&s0_u16));
            const __half2 s1 = __half2half2(*reinterpret_cast<const __half*>(&s1_u16));

            const uint32_t lo0_w[4] = {lo0.x, lo0.y, lo0.z, lo0.w};
            const uint32_t lo1_w[4] = {lo1.x, lo1.y, lo1.z, lo1.w};

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint32_t wl0 = lo0_w[sub];
                const uint32_t wl1 = lo1_w[sub];
                const uint32_t wh0 = static_cast<uint32_t>(hi0 >> (sub * 16));
                const uint32_t wh1 = static_cast<uint32_t>(hi1 >> (sub * 16));
                {
                    uint32_t a0, a1, a2, a3;
                    lmh_r2_tc_unpack4_int6_scaled(wl0, wh0, s0, bias, a0, a2);
                    lmh_r2_tc_unpack4_int6_scaled(wl1, wh1, s1, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][0][sub][nt * 8 + g][p];
                        lmh_r2_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
                {
                    uint32_t a0, a1, a2, a3;
                    lmh_r2_tc_unpack4_int6_scaled(wl0 >> 16, wh0 >> 8, s0, bias, a0, a2);
                    lmh_r2_tc_unpack4_int6_scaled(wl1 >> 16, wh1 >> 8, s1, bias, a1, a3);
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint2 b = sh_buf.sm_x[cur_buf][1][sub][nt * 8 + g][p];
                        lmh_r2_tc_mma_m16n8k16_f32_f16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, b.x, b.y);
                    }
                }
            }

            if (k128 + 1 < n_k128) {
                lo0 = n_lo0; lo1 = n_lo1; hi0 = n_hi0; hi1 = n_hi1;
                if (((k128 + 1) & 3) == 0) {
                    sc0_4 = ldg_stream_u64(reinterpret_cast<const uint64_t*>(sc0 + (k128 + 1) * 4) + p, l2_pol);
                    sc1_4 = ldg_stream_u64(reinterpret_cast<const uint64_t*>(sc1 + (k128 + 1) * 4) + p, l2_pol);
                }
                __syncthreads();
            }
        }

        int rb_ep = row_base;
        asm volatile("" : "+r"(rb_ep));
        const int lr0 = warp * 16 + g;
        const int lr1 = lr0 + 8;
        const bool full_64 = (rb_ep + 64 <= V);

        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int t_base = hf * EP_ROWS;
            if (t_base >= T_act) break;
            const int t_cnt = ((T_act - t_base) < EP_ROWS) ? (T_act - t_base) : EP_ROWS;
            __syncthreads();
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nt_g   = hf * 4 + nt;
                const int t_even = nt * 8 + 2 * p;
                const int t_odd  = t_even + 1;
                if (t_even < t_cnt) {
                    sh_buf.sh_ep[t_even][lr0] = acc[nt_g][0];
                    sh_buf.sh_ep[t_even][lr1] = acc[nt_g][2];
                }
                if (t_odd < t_cnt) {
                    sh_buf.sh_ep[t_odd][lr0] = acc[nt_g][1];
                    sh_buf.sh_ep[t_odd][lr1] = acc[nt_g][3];
                }
            }
            __syncthreads();
            // 128 threads = 8 rows x 16 float4s (64 floats/row!)
            const int tr0 = tid >> 4;      // 0..7
            const int tc4 = (tid & 15) * 4; // 0, 4, ..., 60
            for (int t = tr0; t < t_cnt; t += 8) {
                float* dst = Logits + static_cast<size_t>(t_base + t) * V + rb_ep;
                if (full_64 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    const float4 v = *reinterpret_cast<const float4*>(&sh_buf.sh_ep[t][tc4]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                                 :: "l"(dst + tc4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
                    *reinterpret_cast<float4*>(dst + tc4) = v;
#endif
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (rb_ep + tc4 + i < V) dst[tc4 + i] = sh_buf.sh_ep[t][tc4 + i];
                    }
                }
            }
        }

        if (row_base + static_cast<int>(gridDim.x) * BM_CTA < V) {
            __syncthreads();
        }
    }
}

inline void launch_lm_head_int6_g32_tc_batch(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    float* out_logits,        // [T, V] FP32 (pass nullptr for argmax_only -> zero logit write traffic!)
    int T, int V, int H,
    cudaStream_t stream = nullptr,
    float* block_max_val = nullptr,   // [n_blocks * min(T, 32)] FP32 scratch
    int32_t* block_max_idx = nullptr, // [n_blocks * min(T, 32)] int32 scratch
    int32_t* out_tok = nullptr,       // [T] int32 argmax output
    int max_blocks = kLmHeadTcBatchDefaultBlocks
) {
    int off = 0;
    const bool use_d1c_b64 = optc_d1c_lmhead64() && (out_logits != nullptr) && (out_tok == nullptr)
                          && (block_max_val == nullptr) && (H >= 256) && ((H % 256) == 0);
    while (off < T) {
        const int rem = T - off;
        if (use_d1c_b64 && rem > 16) {
            const int chunk = (rem >= 64) ? 64 : rem;
            const __nv_bfloat16* hs = H_in + static_cast<size_t>(off) * H;
            float* ls = out_logits + static_cast<size_t>(off) * V;
            if (chunk <= 32) {
                const int row_tiles = (V + 127) / 128;
                const int n_blocks = (row_tiles < 340) ? ((row_tiles > 0) ? row_tiles : 1) : 340;
                lm_head_int6_g32_y4_prefetch_bk256_b64_kernel<32><<<n_blocks, 256, 0, stream>>>(
                    hs, W_qlo, W_qhi, W_sc, ls, V, H, chunk);
            } else {
                const int row_tiles = (V + 63) / 64;
                const int n_blocks = (row_tiles < 510) ? ((row_tiles > 0) ? row_tiles : 1) : 510;
                lm_head_int6_g32_y4_prefetch_bk128_b64_kernel<<<n_blocks, 128, 0, stream>>>(
                    hs, W_qlo, W_qhi, W_sc, ls, V, H, chunk);
            }
            off += chunk;
            continue;
        }
        const int chunk = (rem >= 32) ? 32 : rem;
        const __nv_bfloat16* hs = H_in + static_cast<size_t>(off) * H;
        float* ls = (out_logits != nullptr) ? (out_logits + static_cast<size_t>(off) * V) : nullptr;
        int32_t* ot = (out_tok != nullptr) ? (out_tok + off) : nullptr;
        if (chunk <= 8) {
            launch_lm_head_int6_g32_tc_batch_impl<8>(
                hs, W_qlo, W_qhi, W_sc, ls, chunk, V, H, stream, block_max_val, block_max_idx, ot, max_blocks);
        } else if (chunk <= 16) {
            launch_lm_head_int6_g32_tc_batch_impl<16>(
                hs, W_qlo, W_qhi, W_sc, ls, chunk, V, H, stream, block_max_val, block_max_idx, ot, max_blocks);
        } else {
            launch_lm_head_int6_g32_tc_batch_impl<32>(
                hs, W_qlo, W_qhi, W_sc, ls, chunk, V, H, stream, block_max_val, block_max_idx, ot, max_blocks);
        }
        off += chunk;
    }
}

template <int T_MAX>
inline void launch_lm_head_int6_g32_tc_batch_draft_f16_impl(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    __half* out_logits_f16,
    int draft_logits_start_row,
    int T_act, int V, int H,
    cudaStream_t stream,
    float* block_max_val,
    int32_t* block_max_idx,
    int32_t* out_tok,
    int max_blocks
) {
    const int row_tiles = (V + 127) / 128;
    const bool fuse_argmax = (block_max_val != nullptr && block_max_idx != nullptr && out_tok != nullptr);
    int n_blocks = fuse_argmax ? ((row_tiles < max_blocks) ? row_tiles : max_blocks) : row_tiles;
    if (n_blocks < 1) n_blocks = 1;

    if (fuse_argmax) {
        lm_head_int6_g32_tc_batch_argmax_kernel<T_MAX, true, false, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, reinterpret_cast<float*>(out_logits_f16),
            block_max_val, block_max_idx, V, H, T_act, draft_logits_start_row);
        lm_head_argmax_batch_stage2_kernel<<<T_act, 256, 0, stream>>>(
            block_max_val, block_max_idx, out_tok, n_blocks, T_act);
    } else {
        lm_head_int6_g32_tc_batch_argmax_kernel<T_MAX, false, false, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, reinterpret_cast<float*>(out_logits_f16),
            nullptr, nullptr, V, H, T_act, draft_logits_start_row);
    }
}

inline void launch_lm_head_int6_g32_tc_batch_draft_f16(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    __half* out_logits_f16,        // [T - draft_logits_start_row, V] FP16 (only draft rows written!)
    int draft_logits_start_row,
    int T, int V, int H,
    cudaStream_t stream = nullptr,
    float* block_max_val = nullptr,
    int32_t* block_max_idx = nullptr,
    int32_t* out_tok = nullptr,
    int max_blocks = kLmHeadTcBatchDefaultBlocks
) {
    if (T <= 0) return;
    if (T <= 8) {
        launch_lm_head_int6_g32_tc_batch_draft_f16_impl<8>(
            H_in, W_qlo, W_qhi, W_sc, out_logits_f16, draft_logits_start_row,
            T, V, H, stream, block_max_val, block_max_idx, out_tok, max_blocks);
    } else if (T <= 16) {
        launch_lm_head_int6_g32_tc_batch_draft_f16_impl<16>(
            H_in, W_qlo, W_qhi, W_sc, out_logits_f16, draft_logits_start_row,
            T, V, H, stream, block_max_val, block_max_idx, out_tok, max_blocks);
    } else {
        launch_lm_head_int6_g32_tc_batch_draft_f16_impl<32>(
            H_in, W_qlo, W_qhi, W_sc, out_logits_f16, draft_logits_start_row,
            T, V, H, stream, block_max_val, block_max_idx, out_tok, max_blocks);
    }
}

// Wave 9C Cut #5a: Online Per-CTA Top-20 + Milakov-Gimelshein sum_exp inside LM-Head (ZERO 7.45 MB FP16 logit write!)
// Returns exact `n_blocks` launched so the caller invokes `solospec_draft_topk_stage2_nblk_kernel` with matching `n_blocks`!
template <int T_MAX>
inline int launch_lm_head_int6_g32_tc_batch_draft_topk_impl(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    int draft_logits_start_row,
    int draft_topk_k,
    int draft_mask_id,
    float* draft_blk_max,
    float* draft_blk_sum,
    float* draft_blk_val,
    int32_t* draft_blk_idx,
    int T_act, int V, int H,
    cudaStream_t stream,
    float* block_max_val,
    int32_t* block_max_idx,
    int32_t* out_tok,
    int max_blocks
) {
    const int row_tiles = (V + 127) / 128;
    const bool fuse_argmax = (block_max_val != nullptr && block_max_idx != nullptr && out_tok != nullptr);
    const int eff_max_blocks = (T_MAX == 32 && fuse_argmax && max_blocks > 510) ? 510 : max_blocks;
    int n_blocks = (row_tiles < eff_max_blocks) ? row_tiles : eff_max_blocks;
    if (n_blocks < 1) n_blocks = 1;

    if (fuse_argmax) {
        lm_head_int6_g32_tc_batch_argmax_kernel<T_MAX, true, false, false, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr,
            block_max_val, block_max_idx, V, H, T_act,
            draft_logits_start_row, draft_topk_k, draft_mask_id,
            draft_blk_max, draft_blk_sum, draft_blk_val, draft_blk_idx);
        lm_head_argmax_batch_stage2_kernel<<<T_act, 256, 0, stream>>>(
            block_max_val, block_max_idx, out_tok, n_blocks, T_act);
    } else {
        lm_head_int6_g32_tc_batch_argmax_kernel<T_MAX, false, false, false, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr,
            nullptr, nullptr, V, H, T_act,
            draft_logits_start_row, draft_topk_k, draft_mask_id,
            draft_blk_max, draft_blk_sum, draft_blk_val, draft_blk_idx);
    }
    return n_blocks;
}

inline int launch_lm_head_int6_g32_tc_batch_draft_topk(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    int draft_logits_start_row,
    int draft_topk_k,
    int draft_mask_id,
    float* draft_blk_max,
    float* draft_blk_sum,
    float* draft_blk_val,
    int32_t* draft_blk_idx,
    int T, int V, int H,
    cudaStream_t stream = nullptr,
    float* block_max_val = nullptr,
    int32_t* block_max_idx = nullptr,
    int32_t* out_tok = nullptr,
    int max_blocks = kLmHeadTcBatchDefaultBlocks
) {
    if (T <= 0) return 0;
    if (T <= 8) {
        return launch_lm_head_int6_g32_tc_batch_draft_topk_impl<8>(
            H_in, W_qlo, W_qhi, W_sc, draft_logits_start_row, draft_topk_k, draft_mask_id,
            draft_blk_max, draft_blk_sum, draft_blk_val, draft_blk_idx,
            T, V, H, stream, block_max_val, block_max_idx, out_tok, max_blocks);
    } else if (T <= 16) {
        return launch_lm_head_int6_g32_tc_batch_draft_topk_impl<16>(
            H_in, W_qlo, W_qhi, W_sc, draft_logits_start_row, draft_topk_k, draft_mask_id,
            draft_blk_max, draft_blk_sum, draft_blk_val, draft_blk_idx,
            T, V, H, stream, block_max_val, block_max_idx, out_tok, max_blocks);
    } else {
        return launch_lm_head_int6_g32_tc_batch_draft_topk_impl<32>(
            H_in, W_qlo, W_qhi, W_sc, draft_logits_start_row, draft_topk_k, draft_mask_id,
            draft_blk_max, draft_blk_sum, draft_blk_val, draft_blk_idx,
            T, V, H, stream, block_max_val, block_max_idx, out_tok, max_blocks);
    }
}

// Wave A2: Fused 256-CTA Online Per-CTA Top-K (K <= 20) LM-Head -> exact [T, 256, K_top] layout!
// Eliminates BOTH the 7.95 MB FP32 logit write AND the 2,048-CTA sample_top20_stage1 scan!
// 100% compatible with sample_top20_gumbel_stage2_dev_kernel AND optc_server's extract_target_topk_probs_stage2_kernel!
inline void launch_lm_head_int6_g32_tc_batch_sample_topk256_dev(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    float* blk_val_scratch,
    int32_t* blk_idx_scratch,
    const int32_t* pos_ids,
    int32_t* out_tok,
    int T, int V, int H,
    const SampleParamsDevice* d_params,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    if (T <= 8) {
        lm_head_int6_g32_tc_batch_argmax_kernel<8, false, false, false, false, true><<<256, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr, blk_val_scratch, blk_idx_scratch, V, H, T,
            0, 20, -1, nullptr, nullptr, nullptr, nullptr,
            d_params, token_counts, batch_toks);
    } else {
        lm_head_int6_g32_tc_batch_argmax_kernel<16, false, false, false, false, true><<<256, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr, blk_val_scratch, blk_idx_scratch, V, H, T,
            0, 20, -1, nullptr, nullptr, nullptr, nullptr,
            d_params, token_counts, batch_toks);
    }
    sample_top20_gumbel_stage2_dev_kernel<<<T, 256, 0, stream>>>(
        blk_val_scratch, blk_idx_scratch, pos_ids, out_tok, d_params);
}

inline void launch_lm_head_int6_g32_tc_batch_sample_topk256(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    float* blk_val_scratch,
    int32_t* blk_idx_scratch,
    const int32_t* pos_ids,
    int32_t* out_tok,
    int T, int V, int H,
    int top_k, float temperature, float top_p, uint64_t seed,
    cudaStream_t stream = nullptr,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    float presence_penalty = 0.0f,
    float frequency_penalty = 0.0f,
    int apply_batch_pen = 0
) {
    if (T <= 0) return;
    const int k_eff = (top_k < 1) ? 1 : ((top_k > kMaxGumbelTopK) ? kMaxGumbelTopK : top_k);
    if (T <= 8) {
        lm_head_int6_g32_tc_batch_argmax_kernel<8, false, false, false, false, true><<<256, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr, blk_val_scratch, blk_idx_scratch, V, H, T,
            0, k_eff, -1, nullptr, nullptr, nullptr, nullptr,
            nullptr, token_counts, batch_toks, k_eff, presence_penalty, frequency_penalty, apply_batch_pen);
    } else {
        lm_head_int6_g32_tc_batch_argmax_kernel<16, false, false, false, false, true><<<256, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr, blk_val_scratch, blk_idx_scratch, V, H, T,
            0, k_eff, -1, nullptr, nullptr, nullptr, nullptr,
            nullptr, token_counts, batch_toks, k_eff, presence_penalty, frequency_penalty, apply_batch_pen);
    }
    sample_top20_gumbel_stage2_kernel<<<T, 256, 0, stream>>>(
        blk_val_scratch, blk_idx_scratch, pos_ids, out_tok, k_eff, temperature, top_p, seed);
}

// Wave G3: 680-CTA (exact 4.00 waves / 170 SMs x 4 CTAs/SM!) Fused Online Top-20 LM-Head -> [T, n_blocks, K_top]
// Eliminates BOTH full [T, V] FP32 logit write/read (15.9-31.8 MB at T=8..16) AND the 34% SM underutilization of 256 CTAs!
static constexpr int kLmHeadFusedTopk680Blocks = 680;

inline void launch_lm_head_int6_g32_tc_batch_sample_topk680_dev(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    float* blk_val_scratch,    // [T, n_blocks, K_top]
    int32_t* blk_idx_scratch,  // [T, n_blocks, K_top]
    const int32_t* pos_ids,
    int32_t* out_tok,
    int T, int V, int H,
    const SampleParamsDevice* d_params,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    cudaStream_t stream = nullptr,
    int max_blocks = kLmHeadFusedTopk680Blocks
) {
    if (T <= 0) return;
    const int row_tiles = (V + 127) / 128;
    int n_blocks = (row_tiles < max_blocks) ? row_tiles : max_blocks;
    if (n_blocks < 1) n_blocks = 1;
    if (T <= 8) {
        lm_head_int6_g32_tc_batch_argmax_kernel<8, false, false, false, false, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr, blk_val_scratch, blk_idx_scratch, V, H, T,
            0, 20, -1, nullptr, nullptr, nullptr, nullptr,
            d_params, token_counts, batch_toks);
    } else {
        lm_head_int6_g32_tc_batch_argmax_kernel<16, false, false, false, false, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr, blk_val_scratch, blk_idx_scratch, V, H, T,
            0, 20, -1, nullptr, nullptr, nullptr, nullptr,
            d_params, token_counts, batch_toks);
    }
    sample_top20_gumbel_stage2_nblk_dev_kernel<<<T, 256, 0, stream>>>(
        blk_val_scratch, blk_idx_scratch, pos_ids, out_tok, n_blocks, d_params);
}

inline void launch_lm_head_int6_g32_tc_batch_sample_topk680(
    const __nv_bfloat16* H_in,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    float* blk_val_scratch,    // [T, n_blocks, K_top]
    int32_t* blk_idx_scratch,  // [T, n_blocks, K_top]
    const int32_t* pos_ids,
    int32_t* out_tok,
    int T, int V, int H,
    int top_k, float temperature, float top_p, uint64_t seed,
    cudaStream_t stream = nullptr,
    const int32_t* token_counts = nullptr,
    const int32_t* batch_toks = nullptr,
    float presence_penalty = 0.0f,
    float frequency_penalty = 0.0f,
    int apply_batch_pen = 0,
    int max_blocks = kLmHeadFusedTopk680Blocks
) {
    if (T <= 0) return;
    const int k_eff = (top_k < 1) ? 1 : ((top_k > kMaxGumbelTopK) ? kMaxGumbelTopK : top_k);
    const int row_tiles = (V + 127) / 128;
    int n_blocks = (row_tiles < max_blocks) ? row_tiles : max_blocks;
    if (n_blocks < 1) n_blocks = 1;
    if (T <= 8) {
        lm_head_int6_g32_tc_batch_argmax_kernel<8, false, false, false, false, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr, blk_val_scratch, blk_idx_scratch, V, H, T,
            0, k_eff, -1, nullptr, nullptr, nullptr, nullptr,
            nullptr, token_counts, batch_toks, k_eff, presence_penalty, frequency_penalty, apply_batch_pen);
    } else {
        lm_head_int6_g32_tc_batch_argmax_kernel<16, false, false, false, false, true><<<n_blocks, 256, 0, stream>>>(
            H_in, W_qlo, W_qhi, W_sc, nullptr, blk_val_scratch, blk_idx_scratch, V, H, T,
            0, k_eff, -1, nullptr, nullptr, nullptr, nullptr,
            nullptr, token_counts, batch_toks, k_eff, presence_penalty, frequency_penalty, apply_batch_pen);
    }
    sample_top20_gumbel_stage2_nblk_kernel<<<T, 256, 0, stream>>>(
        blk_val_scratch, blk_idx_scratch, pos_ids, out_tok, n_blocks, k_eff, temperature, top_p, seed);
}

} // namespace optc::kernels
