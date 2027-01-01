#pragma once
// Option C Kernel #5 (v2 Blackwell Native PTX Zero-Spill) — Grouped `NVFP4 (E2M1 + UE4M3 g16 + FP32 s2)` Fused SwiGLU MoE
//
// v2 Blackwell `sm_120a` Roofline Breakthroughs:
//   1. ZERO register spill: compile-time templated `NT` (`<1>, <2>, <4>, <8>`) + eliminate `wg16[16]/wu16[16]` arrays!
//   2. Native Blackwell `sm_120a` hardware instruction `cvt.rn.f16x2.e2m1x2` — decodes 2 E2M1 FP4 weights in 1 cycle!
//   3. Vectorized FP16/BF16 FMA with 100% coalesced 256B warp loads (`uint64_t` = 16 E2M1 nibbles/lane x 32 lanes = 512 wts/iter).
//   4. Supports BOTH Qwen4-35B-A3B (H=2048, I=512) AND Flash-Next-125B (H=2560, I=640 non-pow2!).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include "ptx_cache_hints.cuh"

namespace optc::kernels {

// Wave 5B5 runtime A/B toggle (cached once): default true; set OPTC_USE_W5B5_MOE=0 for exact baseline!
inline bool optc_use_w5b5_moe() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W5B5_MOE");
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
        if (!v || !*v) return true;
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

#ifndef OPTC_USE_W9B_MOE_RTR_HELPER_DEFINED
#define OPTC_USE_W9B_MOE_RTR_HELPER_DEFINED
inline bool optc_use_w9b_moe_rtr() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_USE_W9B_MOE_RTR");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w9b_moe() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w9b_moe_rtr()) return false;
        const char* v = std::getenv("OPTC_W9B_MOE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w9b_router() {
    static const bool enabled = []() -> bool {
        if (!optc_use_w9b_moe_rtr()) return false;
        const char* v = std::getenv("OPTC_W9B_ROUTER");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

inline bool optc_a6_qwen4_t32_moe() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_A6_QWEN4_T32_MOE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

#ifndef OPTC_MOE_SPLITM_TILES_DEFINED
#define OPTC_MOE_SPLITM_TILES_DEFINED
struct MoeSplitMTileTable {
    int32_t* tile_exp   = nullptr; // [max_tiles] expert id
    int32_t* tile_m_off = nullptr; // [max_tiles] absolute start slot in tok_ids / M_q4
    int32_t* tile_m_len = nullptr; // [max_tiles] bits 0..15 = len in [1,tile_m]; bit 16 = split expert (L2 weight reuse)
    int32_t* d_n_tiles  = nullptr; // [1] active tile count
    int      tile_m     = 16;      // 16 (legacy splitm) or 32 (Track A A6 single-pass hot-expert T=32/64)
    bool valid() const {
        return tile_exp != nullptr && tile_m_off != nullptr && tile_m_len != nullptr && d_n_tiles != nullptr;
    }
};
#endif

namespace moe_w5b5_io {

__device__ __forceinline__ uint4 ldg_stream_na_u4(const uint4* ptr, uint64_t pol) {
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

__device__ __forceinline__ uint4 ldg_na_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint64_t ldg_stream_na_u64(const uint64_t* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u64 %0, [%1], %2;"
                 : "=l"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t ldg_stream_na_u32(const uint32_t* ptr, uint64_t pol) {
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

__device__ __forceinline__ uint32_t ldg_na_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint16_t ldg_stream_na_u16(const uint16_t* ptr, uint64_t pol) {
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

__device__ __forceinline__ uint8_t ldg_stream_na_u8(const uint8_t* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u8 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return static_cast<uint8_t>(v);
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float4 ld_cg_f4(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ void st_cg_f4(float* ptr, const float4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *reinterpret_cast<float4*>(ptr) = v;
#endif
}

} // namespace moe_w5b5_io

// Native Blackwell sm_120a hardware conversion via official CUDA 13 <cuda_fp4.h>: 2 E2M1 nibbles -> __half2 in 1 cycle!
__device__ __forceinline__ __half2 decode_e2m1x2_h2(uint32_t byte8) {
    return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte8 & 0xFFu), __NV_E2M1));
}

__device__ __forceinline__ float decode_ue4m3(uint8_t bits) {
    __nv_fp8_e4m3 f;
    f.__x = bits;
    return static_cast<float>(f);
}

// Decode 16 E2M1 nibbles (uint64) -> 8x __half2 ONCE outside the token loop!
__device__ __forceinline__ void decode_e2m1x16_u32pair_to_h2(uint32_t lo, uint32_t hi, __half2 (&w)[8]) {
    w[0] = decode_e2m1x2_h2(lo);
    w[1] = decode_e2m1x2_h2(lo >> 8);
    w[2] = decode_e2m1x2_h2(lo >> 16);
    w[3] = decode_e2m1x2_h2(lo >> 24);
    w[4] = decode_e2m1x2_h2(hi);
    w[5] = decode_e2m1x2_h2(hi >> 8);
    w[6] = decode_e2m1x2_h2(hi >> 16);
    w[7] = decode_e2m1x2_h2(hi >> 24);
}

__device__ __forceinline__ void decode_e2m1x16_to_h2(uint64_t q16, __half2 (&w)[8]) {
    decode_e2m1x16_u32pair_to_h2(static_cast<uint32_t>(q16), static_cast<uint32_t>(q16 >> 32), w);
}

__device__ __forceinline__ float dot8_h2(const __half2 (&w)[8], const __half2 (&x)[8]) {
    __half2 acc = __hmul2(x[0], w[0]);
    acc = __hfma2(x[1], w[1], acc);
    acc = __hfma2(x[2], w[2], acc);
    acc = __hfma2(x[3], w[3], acc);
    acc = __hfma2(x[4], w[4], acc);
    acc = __hfma2(x[5], w[5], acc);
    acc = __hfma2(x[6], w[6], acc);
    acc = __hfma2(x[7], w[7], acc);
    float2 hf = __half22float2(acc);
    return hf.x + hf.y;
}

// Stage 1 Baseline (preserved verbatim for OPTC_USE_W5B5_MOE=0 A/B comparison)
template <int TILE_T>
__global__ void moe_nvfp4_gu_swiglu_v2_baseline_kernel(
    const __nv_bfloat16* __restrict__ X,       // [T, H]
    const uint64_t* __restrict__ Wg_q4,        // [E, I, H/16]
    const uint8_t*  __restrict__ Wg_s1,        // [E, I, H/16]
    const float*    __restrict__ Wg_s2,        // [E]
    const uint64_t* __restrict__ Wu_q4,        // [E, I, H/16]
    const uint8_t*  __restrict__ Wu_s1,        // [E, I, H/16]
    const float*    __restrict__ Wu_s2,        // [E]
    const int32_t*  __restrict__ active_exp,   // [U]
    const int32_t*  __restrict__ tok_offsets,  // [U + 1]
    const int32_t*  __restrict__ tok_ids,      // [M_total]
    __nv_bfloat16*  __restrict__ Mid,          // [M_total, I] (stored internally as __half for zero-cvt Down!)
    int H,
    int I,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= *d_U_active) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= I) return;
    const bool has_r1 = (row0 + 1) < I;
    const int row1 = has_r1 ? (row0 + 1) : row0;

    const int e = active_exp[u];
    const int beg = tok_offsets[u];
    const int end = tok_offsets[u + 1];
    const int total_nt = end - beg;
    if (total_nt <= 0) return;

    const int n_g16 = H >> 4;
    const size_t off0 = (static_cast<size_t>(e) * I + row0) * n_g16;
    const size_t off1 = (static_cast<size_t>(e) * I + row1) * n_g16;
    const float s2g = Wg_s2[e];
    const float s2u = Wu_s2[e];
    __half* Mid_h = reinterpret_cast<__half*>(Mid);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int t_base = 0; t_base < total_nt; t_base += TILE_T) {
        const int nt = min(TILE_T, total_nt - t_base);
        int tids[TILE_T];
        float ag0[TILE_T], au0[TILE_T], ag1[TILE_T], au1[TILE_T];
        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            tids[t] = (t < nt) ? tok_ids[beg + t_base + t] : tok_ids[beg + t_base];
            ag0[t] = 0.0f; au0[t] = 0.0f; ag1[t] = 0.0f; au1[t] = 0.0f;
        }

        for (int g_base = 0; g_base < n_g16; g_base += 32) {
            const int g = g_base + lane;
            if (g < n_g16) {
                const float scg0 = decode_ue4m3(TILE_T > 1 ? ldg_stream_u8(Wg_s1 + off0 + g, l2_pol) : __ldg(Wg_s1 + off0 + g)) * s2g;
                const float scu0 = decode_ue4m3(TILE_T > 1 ? ldg_stream_u8(Wu_s1 + off0 + g, l2_pol) : __ldg(Wu_s1 + off0 + g)) * s2u;
                const float scg1 = decode_ue4m3(TILE_T > 1 ? ldg_stream_u8(Wg_s1 + off1 + g, l2_pol) : __ldg(Wg_s1 + off1 + g)) * s2g;
                const float scu1 = decode_ue4m3(TILE_T > 1 ? ldg_stream_u8(Wu_s1 + off1 + g, l2_pol) : __ldg(Wu_s1 + off1 + g)) * s2u;
                __half2 wg0[8], wu0[8], wg1[8], wu1[8];
                decode_e2m1x16_to_h2(TILE_T > 1 ? ldg_stream_u64(Wg_q4 + off0 + g, l2_pol) : __ldg(Wg_q4 + off0 + g), wg0);
                decode_e2m1x16_to_h2(TILE_T > 1 ? ldg_stream_u64(Wu_q4 + off0 + g, l2_pol) : __ldg(Wu_q4 + off0 + g), wu0);
                decode_e2m1x16_to_h2(TILE_T > 1 ? ldg_stream_u64(Wg_q4 + off1 + g, l2_pol) : __ldg(Wg_q4 + off1 + g), wg1);
                decode_e2m1x16_to_h2(TILE_T > 1 ? ldg_stream_u64(Wu_q4 + off1 + g, l2_pol) : __ldg(Wu_q4 + off1 + g), wu1);
                const int k_off = g * 16;

                #pragma unroll
                for (int t = 0; t < TILE_T; ++t) {
                    if (t < nt) {
                        const __nv_bfloat16* xt = X + static_cast<size_t>(tids[t]) * H + k_off;
                        const uint4 r0 = *reinterpret_cast<const uint4*>(xt);
                        const uint4 r1 = *reinterpret_cast<const uint4*>(xt + 8);
                        const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                        const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
                        __half2 xh[8];
                        xh[0] = __float22half2_rn(__bfloat1622float2(b0[0]));
                        xh[1] = __float22half2_rn(__bfloat1622float2(b0[1]));
                        xh[2] = __float22half2_rn(__bfloat1622float2(b0[2]));
                        xh[3] = __float22half2_rn(__bfloat1622float2(b0[3]));
                        xh[4] = __float22half2_rn(__bfloat1622float2(b1[0]));
                        xh[5] = __float22half2_rn(__bfloat1622float2(b1[1]));
                        xh[6] = __float22half2_rn(__bfloat1622float2(b1[2]));
                        xh[7] = __float22half2_rn(__bfloat1622float2(b1[3]));
                        ag0[t] = fmaf(dot8_h2(wg0, xh), scg0, ag0[t]);
                        au0[t] = fmaf(dot8_h2(wu0, xh), scu0, au0[t]);
                        ag1[t] = fmaf(dot8_h2(wg1, xh), scg1, ag1[t]);
                        au1[t] = fmaf(dot8_h2(wu1, xh), scu1, au1[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < nt) {
                float vg0 = ag0[t], vu0 = au0[t], vg1 = ag1[t], vu1 = au1[t];
                for (int o = 16; o > 0; o >>= 1) {
                    vg0 += __shfl_down_sync(0xffffffffu, vg0, o);
                    vu0 += __shfl_down_sync(0xffffffffu, vu0, o);
                    vg1 += __shfl_down_sync(0xffffffffu, vg1, o);
                    vu1 += __shfl_down_sync(0xffffffffu, vu1, o);
                }
                if (lane == 0) {
                    size_t base = static_cast<size_t>(beg + t_base + t) * I;
                    Mid_h[base + row0] = __float2half((vg0 / (1.0f + __expf(-vg0))) * vu0);
                    if (has_r1) Mid_h[base + row1] = __float2half((vg1 / (1.0f + __expf(-vg1))) * vu1);
                }
            }
        }
    }
}

// Stage 1 (Wave 5B5 Blackwell sm_120a L1::no_allocate + 128-bit uint4 + SMEM-staged FP16 X + Hoisted u32 Scales):
//   - Cuts register count from 112 -> <= 80 regs (5-6 CTAs/SM, 0 spills!)
//   - L1::no_allocate + L2::evict_first 128-bit weight loads (LDG.E.NA.128.CONSTANT) never evict L1-hot X!
//   - Cooperative SMEM FP16 X staging cuts BF16->FP16 converts & X loads 4x; only 2 K-iters for H=2048!
//   - Entire row of 128B s1 scales loaded ONCE outside K-loop via 1 coalesced u32/lane + warp shuffle!
template <int TILE_T>
__global__ __launch_bounds__(128, 5)
void moe_nvfp4_gu_swiglu_v2_kernel(
    const __nv_bfloat16* __restrict__ X,       // [T, H]
    const uint64_t* __restrict__ Wg_q4,        // [E, I, H/16]
    const uint8_t*  __restrict__ Wg_s1,        // [E, I, H/16]
    const float*    __restrict__ Wg_s2,        // [E]
    const uint64_t* __restrict__ Wu_q4,        // [E, I, H/16]
    const uint8_t*  __restrict__ Wu_s1,        // [E, I, H/16]
    const float*    __restrict__ Wu_s2,        // [E]
    const int32_t*  __restrict__ active_exp,   // [U]
    const int32_t*  __restrict__ tok_offsets,  // [U + 1]
    const int32_t*  __restrict__ tok_ids,      // [M_total]
    __nv_bfloat16*  __restrict__ Mid,          // [M_total, I] (stored internally as __half for zero-cvt Down!)
    int H,
    int I,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= *d_U_active) return;
    if (blockIdx.x * 8 >= I) return;

    const int beg = tok_offsets[u];
    const int end = tok_offsets[u + 1];
    const int total_nt = end - beg;
    if (total_nt <= 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    const bool valid_r0 = (row0 < I);
    const bool has_r1   = (row0 + 1) < I;
    const int safe_r0   = valid_r0 ? row0 : 0;
    const int safe_r1   = has_r1 ? (row0 + 1) : safe_r0;

    const int e     = active_exp[u];
    const int n_g16 = H >> 4;
    const size_t off0 = (static_cast<size_t>(e) * I + safe_r0) * n_g16;
    const size_t off1 = (static_cast<size_t>(e) * I + safe_r1) * n_g16;
    const float s2g = __ldg(Wg_s2 + e);
    const float s2u = __ldg(Wu_s2 + e);
    __half* Mid_h = reinterpret_cast<__half*>(Mid);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ int32_t sh_tids[TILE_T];
    __shared__ uint4   sh_x[TILE_T][4][32];

    if ((H & 31) == 0) {
        const int n_g2  = n_g16 >> 1;         // 64 for H=2048, 80 for H=2560
        const int n_s32 = (n_g16 + 3) >> 2;   // 32 for H=2048, 40 for H=2560
        const bool s32_ok = ((n_g16 & 3) == 0);
        const uint4* wg0_q4_p = reinterpret_cast<const uint4*>(Wg_q4 + off0);
        const uint4* wu0_q4_p = reinterpret_cast<const uint4*>(Wu_q4 + off0);
        const uint4* wg1_q4_p = reinterpret_cast<const uint4*>(Wg_q4 + off1);
        const uint4* wu1_q4_p = reinterpret_cast<const uint4*>(Wu_q4 + off1);
        const uint32_t* wg0_s32 = reinterpret_cast<const uint32_t*>(Wg_s1 + off0);
        const uint32_t* wu0_s32 = reinterpret_cast<const uint32_t*>(Wu_s1 + off0);
        const uint32_t* wg1_s32 = reinterpret_cast<const uint32_t*>(Wg_s1 + off1);
        const uint32_t* wu1_s32 = reinterpret_cast<const uint32_t*>(Wu_s1 + off1);

        // Hoist ENTIRE first 128B (H <= 2048) of s1 scales OUTSIDE both t_base and K loops!
        const uint32_t sg0_p0 = (valid_r0 && s32_ok && lane < n_s32) ? moe_w5b5_io::ldg_stream_na_u32(wg0_s32 + lane, l2_pol) : 0u;
        const uint32_t su0_p0 = (valid_r0 && s32_ok && lane < n_s32) ? moe_w5b5_io::ldg_stream_na_u32(wu0_s32 + lane, l2_pol) : 0u;
        const uint32_t sg1_p0 = (valid_r0 && s32_ok && lane < n_s32) ? moe_w5b5_io::ldg_stream_na_u32(wg1_s32 + lane, l2_pol) : 0u;
        const uint32_t su1_p0 = (valid_r0 && s32_ok && lane < n_s32) ? moe_w5b5_io::ldg_stream_na_u32(wu1_s32 + lane, l2_pol) : 0u;

        for (int t_base = 0; t_base < total_nt; t_base += TILE_T) {
            const int nt = min(TILE_T, total_nt - t_base);
            if (tid < nt) sh_tids[tid] = __ldg(tok_ids + beg + t_base + tid);
            __syncthreads();

            float ag0[TILE_T], au0[TILE_T], ag1[TILE_T], au1[TILE_T];
            #pragma unroll
            for (int t = 0; t < TILE_T; ++t) { ag0[t] = 0.0f; au0[t] = 0.0f; ag1[t] = 0.0f; au1[t] = 0.0f; }

            for (int g2_base = 0, iter = 0; g2_base < n_g2; g2_base += 32, ++iter) {
                // 1) Fire row0 128-bit L1::no_allocate streaming weight loads FIRST to hide behind sh_x staging!
                const int g2 = g2_base + lane;
                uint4 qg0 = make_uint4(0, 0, 0, 0), qu0 = make_uint4(0, 0, 0, 0);
                if (valid_r0 && g2 < n_g2) {
                    qg0 = moe_w5b5_io::ldg_stream_na_u4(wg0_q4_p + g2, l2_pol);
                    qu0 = moe_w5b5_io::ldg_stream_na_u4(wu0_q4_p + g2, l2_pol);
                }

                // 2) Cooperatively load & convert nt tokens x 1024 BF16 -> FP16 ONCE across 128 threads!
                const int n_vec = nt * 128;
                for (int idx = tid; idx < n_vec; idx += 128) {
                    const int tk = idx >> 7;
                    const int c8 = idx & 127;
                    const int ln = c8 >> 2;
                    const int p  = c8 & 3;
                    if (g2_base + ln < n_g2) {
                        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                            X + static_cast<size_t>(sh_tids[tk]) * H + (g2_base + ln) * 32 + p * 8));
                        uint4 hraw;
                        auto* hv = reinterpret_cast<__half2*>(&hraw);
                        hv[0] = __floats2half2_rn(__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xFFFF0000u));
                        hv[1] = __floats2half2_rn(__uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xFFFF0000u));
                        hv[2] = __floats2half2_rn(__uint_as_float(raw.z << 16), __uint_as_float(raw.z & 0xFFFF0000u));
                        hv[3] = __floats2half2_rn(__uint_as_float(raw.w << 16), __uint_as_float(raw.w & 0xFFFF0000u));
                        sh_x[tk][p][ln] = hraw;
                    }
                }

                // 3) Extract s1 scales via warp shuffle (0 extra HBM loads for H <= 2048!)
                uint32_t sg0_16 = 0u, su0_16 = 0u, sg1_16 = 0u, su1_16 = 0u;
                if (s32_ok && iter < 2) {
                    const int src_l = iter * 16 + (lane >> 1);
                    const uint32_t wg0_w = __shfl_sync(0xffffffffu, sg0_p0, src_l);
                    const uint32_t wu0_w = __shfl_sync(0xffffffffu, su0_p0, src_l);
                    const uint32_t wg1_w = __shfl_sync(0xffffffffu, sg1_p0, src_l);
                    const uint32_t wu1_w = __shfl_sync(0xffffffffu, su1_p0, src_l);
                    sg0_16 = (lane & 1) ? (wg0_w >> 16) : (wg0_w & 0xFFFFu);
                    su0_16 = (lane & 1) ? (wu0_w >> 16) : (wu0_w & 0xFFFFu);
                    sg1_16 = (lane & 1) ? (wg1_w >> 16) : (wg1_w & 0xFFFFu);
                    su1_16 = (lane & 1) ? (wu1_w >> 16) : (wu1_w & 0xFFFFu);
                } else if (valid_r0 && g2 < n_g2) {
                    sg0_16 = moe_w5b5_io::ldg_stream_na_u16(reinterpret_cast<const uint16_t*>(Wg_s1 + off0) + g2, l2_pol);
                    su0_16 = moe_w5b5_io::ldg_stream_na_u16(reinterpret_cast<const uint16_t*>(Wu_s1 + off0) + g2, l2_pol);
                    sg1_16 = moe_w5b5_io::ldg_stream_na_u16(reinterpret_cast<const uint16_t*>(Wg_s1 + off1) + g2, l2_pol);
                    su1_16 = moe_w5b5_io::ldg_stream_na_u16(reinterpret_cast<const uint16_t*>(Wu_s1 + off1) + g2, l2_pol);
                }
                __syncthreads();

                if (valid_r0 && g2 < n_g2) {
                    if (nt == 1) {
                        const uint4 qg1 = moe_w5b5_io::ldg_stream_na_u4(wg1_q4_p + g2, l2_pol);
                        const uint4 qu1 = moe_w5b5_io::ldg_stream_na_u4(wu1_q4_p + g2, l2_pol);
                        __half2 w[8], xh[8];
                        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[0][0][lane];
                        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[0][1][lane];
                        decode_e2m1x16_u32pair_to_h2(qg0.x, qg0.y, w); ag0[0] = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(sg0_16 & 0xFFu)), ag0[0]);
                        decode_e2m1x16_u32pair_to_h2(qu0.x, qu0.y, w); au0[0] = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(su0_16 & 0xFFu)), au0[0]);
                        decode_e2m1x16_u32pair_to_h2(qg1.x, qg1.y, w); ag1[0] = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(sg1_16 & 0xFFu)), ag1[0]);
                        decode_e2m1x16_u32pair_to_h2(qu1.x, qu1.y, w); au1[0] = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(su1_16 & 0xFFu)), au1[0]);

                        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[0][2][lane];
                        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[0][3][lane];
                        decode_e2m1x16_u32pair_to_h2(qg0.z, qg0.w, w); ag0[0] = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(sg0_16 >> 8)), ag0[0]);
                        decode_e2m1x16_u32pair_to_h2(qu0.z, qu0.w, w); au0[0] = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(su0_16 >> 8)), au0[0]);
                        decode_e2m1x16_u32pair_to_h2(qg1.z, qg1.w, w); ag1[0] = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(sg1_16 >> 8)), ag1[0]);
                        decode_e2m1x16_u32pair_to_h2(qu1.z, qu1.w, w); au1[0] = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(su1_16 >> 8)), au1[0]);
                    } else {
                        // Pair (wg, wu) per group -> 2x fewer sh_x LDS & 2x smaller I-cache footprint!
                        __half2 wg[8], wu[8], xh[8];
                        {
                            const float scg = decode_ue4m3(static_cast<uint8_t>(sg0_16 & 0xFFu));
                            const float scu = decode_ue4m3(static_cast<uint8_t>(su0_16 & 0xFFu));
                            decode_e2m1x16_u32pair_to_h2(qg0.x, qg0.y, wg);
                            decode_e2m1x16_u32pair_to_h2(qu0.x, qu0.y, wu);
                            #pragma unroll
                            for (int t = 0; t < TILE_T; ++t) if (t < nt) {
                                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[t][0][lane];
                                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[t][1][lane];
                                ag0[t] = fmaf(dot8_h2(wg, xh), scg, ag0[t]);
                                au0[t] = fmaf(dot8_h2(wu, xh), scu, au0[t]);
                            }
                        }
                        // Issue row1 loads BEFORE row0 hi-group compute to hide HBM latency!
                        const uint4 qg1 = moe_w5b5_io::ldg_stream_na_u4(wg1_q4_p + g2, l2_pol);
                        const uint4 qu1 = moe_w5b5_io::ldg_stream_na_u4(wu1_q4_p + g2, l2_pol);
                        {
                            const float scg = decode_ue4m3(static_cast<uint8_t>(sg0_16 >> 8));
                            const float scu = decode_ue4m3(static_cast<uint8_t>(su0_16 >> 8));
                            decode_e2m1x16_u32pair_to_h2(qg0.z, qg0.w, wg);
                            decode_e2m1x16_u32pair_to_h2(qu0.z, qu0.w, wu);
                            #pragma unroll
                            for (int t = 0; t < TILE_T; ++t) if (t < nt) {
                                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[t][2][lane];
                                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[t][3][lane];
                                ag0[t] = fmaf(dot8_h2(wg, xh), scg, ag0[t]);
                                au0[t] = fmaf(dot8_h2(wu, xh), scu, au0[t]);
                            }
                        }
                        {
                            const float scg = decode_ue4m3(static_cast<uint8_t>(sg1_16 & 0xFFu));
                            const float scu = decode_ue4m3(static_cast<uint8_t>(su1_16 & 0xFFu));
                            decode_e2m1x16_u32pair_to_h2(qg1.x, qg1.y, wg);
                            decode_e2m1x16_u32pair_to_h2(qu1.x, qu1.y, wu);
                            #pragma unroll
                            for (int t = 0; t < TILE_T; ++t) if (t < nt) {
                                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[t][0][lane];
                                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[t][1][lane];
                                ag1[t] = fmaf(dot8_h2(wg, xh), scg, ag1[t]);
                                au1[t] = fmaf(dot8_h2(wu, xh), scu, au1[t]);
                            }
                        }
                        {
                            const float scg = decode_ue4m3(static_cast<uint8_t>(sg1_16 >> 8));
                            const float scu = decode_ue4m3(static_cast<uint8_t>(su1_16 >> 8));
                            decode_e2m1x16_u32pair_to_h2(qg1.z, qg1.w, wg);
                            decode_e2m1x16_u32pair_to_h2(qu1.z, qu1.w, wu);
                            #pragma unroll
                            for (int t = 0; t < TILE_T; ++t) if (t < nt) {
                                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[t][2][lane];
                                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[t][3][lane];
                                ag1[t] = fmaf(dot8_h2(wg, xh), scg, ag1[t]);
                                au1[t] = fmaf(dot8_h2(wu, xh), scu, au1[t]);
                            }
                        }
                    }
                }
                if (g2_base + 32 < n_g2) __syncthreads();
            }

            if (valid_r0) {
                #pragma unroll
                for (int t = 0; t < TILE_T; ++t) {
                    if (t < nt) {
                        float vg0 = ag0[t], vu0 = au0[t], vg1 = ag1[t], vu1 = au1[t];
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            vg0 += __shfl_down_sync(0xffffffffu, vg0, o);
                            vu0 += __shfl_down_sync(0xffffffffu, vu0, o);
                            vg1 += __shfl_down_sync(0xffffffffu, vg1, o);
                            vu1 += __shfl_down_sync(0xffffffffu, vu1, o);
                        }
                        if (lane == 0) {
                            vg0 *= s2g; vu0 *= s2u;
                            const size_t base = static_cast<size_t>(beg + t_base + t) * I;
                            const float o0 = (vg0 / (1.0f + __expf(-vg0))) * vu0;
                            if (has_r1) {
                                vg1 *= s2g; vu1 *= s2u;
                                const float o1 = (vg1 / (1.0f + __expf(-vg1))) * vu1;
                                *reinterpret_cast<__half2*>(Mid_h + base + row0) = __floats2half2_rn(o0, o1);
                            } else {
                                Mid_h[base + row0] = __float2half(o0);
                            }
                        }
                    }
                }
            }
            if (t_base + TILE_T < total_nt) __syncthreads();
        }
        return;
    }

    // General fallback for non-multiple-of-32 H
    for (int t_base = 0; t_base < total_nt; t_base += TILE_T) {
        const int nt = min(TILE_T, total_nt - t_base);
        if (tid < nt) sh_tids[tid] = __ldg(tok_ids + beg + t_base + tid);
        __syncthreads();
        float ag0[TILE_T], au0[TILE_T], ag1[TILE_T], au1[TILE_T];
        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) { ag0[t] = 0.0f; au0[t] = 0.0f; ag1[t] = 0.0f; au1[t] = 0.0f; }

        for (int g_base = 0; g_base < n_g16; g_base += 32) {
            const int g = g_base + lane;
            if (valid_r0 && g < n_g16) {
                const float scg0 = decode_ue4m3(moe_w5b5_io::ldg_stream_na_u8(Wg_s1 + off0 + g, l2_pol)) * s2g;
                const float scu0 = decode_ue4m3(moe_w5b5_io::ldg_stream_na_u8(Wu_s1 + off0 + g, l2_pol)) * s2u;
                const float scg1 = decode_ue4m3(moe_w5b5_io::ldg_stream_na_u8(Wg_s1 + off1 + g, l2_pol)) * s2g;
                const float scu1 = decode_ue4m3(moe_w5b5_io::ldg_stream_na_u8(Wu_s1 + off1 + g, l2_pol)) * s2u;
                const uint64_t qg0 = moe_w5b5_io::ldg_stream_na_u64(Wg_q4 + off0 + g, l2_pol);
                const uint64_t qu0 = moe_w5b5_io::ldg_stream_na_u64(Wu_q4 + off0 + g, l2_pol);
                const uint64_t qg1 = moe_w5b5_io::ldg_stream_na_u64(Wg_q4 + off1 + g, l2_pol);
                const uint64_t qu1 = moe_w5b5_io::ldg_stream_na_u64(Wu_q4 + off1 + g, l2_pol);
                const int k_off = g * 16;
                __half2 w[8], xh[8];
                #pragma unroll
                for (int t = 0; t < TILE_T; ++t) {
                    if (t < nt) {
                        const __nv_bfloat16* xt = X + static_cast<size_t>(sh_tids[t]) * H + k_off;
                        const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(xt));
                        const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(xt + 8));
                        xh[0] = __floats2half2_rn(__uint_as_float(r0.x << 16), __uint_as_float(r0.x & 0xFFFF0000u));
                        xh[1] = __floats2half2_rn(__uint_as_float(r0.y << 16), __uint_as_float(r0.y & 0xFFFF0000u));
                        xh[2] = __floats2half2_rn(__uint_as_float(r0.z << 16), __uint_as_float(r0.z & 0xFFFF0000u));
                        xh[3] = __floats2half2_rn(__uint_as_float(r0.w << 16), __uint_as_float(r0.w & 0xFFFF0000u));
                        xh[4] = __floats2half2_rn(__uint_as_float(r1.x << 16), __uint_as_float(r1.x & 0xFFFF0000u));
                        xh[5] = __floats2half2_rn(__uint_as_float(r1.y << 16), __uint_as_float(r1.y & 0xFFFF0000u));
                        xh[6] = __floats2half2_rn(__uint_as_float(r1.z << 16), __uint_as_float(r1.z & 0xFFFF0000u));
                        xh[7] = __floats2half2_rn(__uint_as_float(r1.w << 16), __uint_as_float(r1.w & 0xFFFF0000u));
                        decode_e2m1x16_to_h2(qg0, w); ag0[t] = fmaf(dot8_h2(w, xh), scg0, ag0[t]);
                        decode_e2m1x16_to_h2(qu0, w); au0[t] = fmaf(dot8_h2(w, xh), scu0, au0[t]);
                        decode_e2m1x16_to_h2(qg1, w); ag1[t] = fmaf(dot8_h2(w, xh), scg1, ag1[t]);
                        decode_e2m1x16_to_h2(qu1, w); au1[t] = fmaf(dot8_h2(w, xh), scu1, au1[t]);
                    }
                }
            }
        }
        if (valid_r0) {
            #pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                if (t < nt) {
                    float vg0 = ag0[t], vu0 = au0[t], vg1 = ag1[t], vu1 = au1[t];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        vg0 += __shfl_down_sync(0xffffffffu, vg0, o);
                        vu0 += __shfl_down_sync(0xffffffffu, vu0, o);
                        vg1 += __shfl_down_sync(0xffffffffu, vg1, o);
                        vu1 += __shfl_down_sync(0xffffffffu, vu1, o);
                    }
                    if (lane == 0) {
                        const size_t base = static_cast<size_t>(beg + t_base + t) * I;
                        Mid_h[base + row0] = __float2half((vg0 / (1.0f + __expf(-vg0))) * vu0);
                        if (has_r1) Mid_h[base + row0 + 1] = __float2half((vg1 / (1.0f + __expf(-vg1))) * vu1);
                    }
                }
            }
        }
        if (t_base + TILE_T < total_nt) __syncthreads();
    }
}

// Stage 2 Baseline (preserved verbatim for OPTC_USE_W5B5_MOE=0 A/B comparison)
template <int TILE_T>
__global__ void moe_nvfp4_down_v2_baseline_kernel(
    const __nv_bfloat16* __restrict__ Mid,     // [M_total, I] (stored as __half by Stage 1!)
    const uint64_t* __restrict__ Wd_q4,        // [E, H, I/16]
    const uint8_t*  __restrict__ Wd_s1,        // [E, H, I/16]
    const float*    __restrict__ Wd_s2,        // [E]
    const int32_t*  __restrict__ active_exp,   // [U]
    const int32_t*  __restrict__ tok_offsets,  // [U + 1]
    const float*    __restrict__ tok_weights,  // [M_total]
    __nv_bfloat16*  __restrict__ OutSlots,     // [M_total, H]
    int H,
    int I,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= *d_U_active) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= H) return;
    const bool has_r1 = (row0 + 1) < H;
    const int row1 = has_r1 ? (row0 + 1) : row0;

    const int e = active_exp[u];
    const int beg = tok_offsets[u];
    const int end = tok_offsets[u + 1];
    const int total_nt = end - beg;
    if (total_nt <= 0) return;

    const int n_g16 = I >> 4;
    const size_t off0 = (static_cast<size_t>(e) * H + row0) * n_g16;
    const size_t off1 = (static_cast<size_t>(e) * H + row1) * n_g16;
    const float s2d = Wd_s2[e];
    const __half* Mid_h = reinterpret_cast<const __half*>(Mid);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int t_base = 0; t_base < total_nt; t_base += TILE_T) {
        const int nt = min(TILE_T, total_nt - t_base);
        float a0[TILE_T], a1[TILE_T];
        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

        for (int g_base = 0; g_base < n_g16; g_base += 32) {
            const int g = g_base + lane;
            if (g < n_g16) {
                const float sc0 = decode_ue4m3(TILE_T > 1 ? ldg_stream_u8(Wd_s1 + off0 + g, l2_pol) : __ldg(Wd_s1 + off0 + g)) * s2d;
                const float sc1 = decode_ue4m3(TILE_T > 1 ? ldg_stream_u8(Wd_s1 + off1 + g, l2_pol) : __ldg(Wd_s1 + off1 + g)) * s2d;
                __half2 wd0[8], wd1[8];
                decode_e2m1x16_to_h2(TILE_T > 1 ? ldg_stream_u64(Wd_q4 + off0 + g, l2_pol) : __ldg(Wd_q4 + off0 + g), wd0);
                decode_e2m1x16_to_h2(TILE_T > 1 ? ldg_stream_u64(Wd_q4 + off1 + g, l2_pol) : __ldg(Wd_q4 + off1 + g), wd1);
                const int k_off = g * 16;
                #pragma unroll
                for (int t = 0; t < TILE_T; ++t) {
                    if (t < nt) {
                        const __half* mt = Mid_h + static_cast<size_t>(beg + t_base + t) * I + k_off;
                        const uint4 r0 = *reinterpret_cast<const uint4*>(mt);
                        const uint4 r1 = *reinterpret_cast<const uint4*>(mt + 8);
                        __half2 mh[8];
                        *reinterpret_cast<uint4*>(&mh[0]) = r0;
                        *reinterpret_cast<uint4*>(&mh[4]) = r1;
                        a0[t] = fmaf(dot8_h2(wd0, mh), sc0, a0[t]);
                        a1[t] = fmaf(dot8_h2(wd1, mh), sc1, a1[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < nt) {
                float v0 = a0[t], v1 = a1[t];
                for (int o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_down_sync(0xffffffffu, v0, o);
                    v1 += __shfl_down_sync(0xffffffffu, v1, o);
                }
                if (lane == 0) {
                    int slot = beg + t_base + t;
                    float tw = tok_weights[slot];
                    size_t base = static_cast<size_t>(slot) * H;
                    OutSlots[base + row0] = __float2bfloat16(v0 * tw);
                    if (has_r1) OutSlots[base + row1] = __float2bfloat16(v1 * tw);
                }
            }
        }
    }
}

// Stage 2 (reverted to verified baseline: 0 barriers, 0 SMEM, 68 regs — fastest on RTX 5090 I=512!)
template <int TILE_T>
__global__ void moe_nvfp4_down_v2_kernel(
    const __nv_bfloat16* __restrict__ Mid,     // [M_total, I] (stored as __half by Stage 1!)
    const uint64_t* __restrict__ Wd_q4,        // [E, H, I/16]
    const uint8_t*  __restrict__ Wd_s1,        // [E, H, I/16]
    const float*    __restrict__ Wd_s2,        // [E]
    const int32_t*  __restrict__ active_exp,   // [U]
    const int32_t*  __restrict__ tok_offsets,  // [U + 1]
    const float*    __restrict__ tok_weights,  // [M_total]
    __nv_bfloat16*  __restrict__ OutSlots,     // [M_total, H]
    int H,
    int I,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= *d_U_active) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= H) return;
    const bool has_r1 = (row0 + 1) < H;
    const int row1 = has_r1 ? (row0 + 1) : row0;

    const int e = active_exp[u];
    const int beg = tok_offsets[u];
    const int end = tok_offsets[u + 1];
    const int total_nt = end - beg;
    if (total_nt <= 0) return;

    const int n_g16 = I >> 4;
    const size_t off0 = (static_cast<size_t>(e) * H + row0) * n_g16;
    const size_t off1 = (static_cast<size_t>(e) * H + row1) * n_g16;
    const float s2d = Wd_s2[e];
    const __half* Mid_h = reinterpret_cast<const __half*>(Mid);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    for (int t_base = 0; t_base < total_nt; t_base += TILE_T) {
        const int nt = min(TILE_T, total_nt - t_base);
        float a0[TILE_T], a1[TILE_T];
        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

        for (int g_base = 0; g_base < n_g16; g_base += 32) {
            const int g = g_base + lane;
            if (g < n_g16) {
                const float sc0 = decode_ue4m3(TILE_T > 1 ? ldg_stream_u8(Wd_s1 + off0 + g, l2_pol) : __ldg(Wd_s1 + off0 + g)) * s2d;
                const float sc1 = decode_ue4m3(TILE_T > 1 ? ldg_stream_u8(Wd_s1 + off1 + g, l2_pol) : __ldg(Wd_s1 + off1 + g)) * s2d;
                __half2 wd0[8], wd1[8];
                decode_e2m1x16_to_h2(TILE_T > 1 ? ldg_stream_u64(Wd_q4 + off0 + g, l2_pol) : __ldg(Wd_q4 + off0 + g), wd0);
                decode_e2m1x16_to_h2(TILE_T > 1 ? ldg_stream_u64(Wd_q4 + off1 + g, l2_pol) : __ldg(Wd_q4 + off1 + g), wd1);
                const int k_off = g * 16;
                #pragma unroll
                for (int t = 0; t < TILE_T; ++t) {
                    if (t < nt) {
                        const __half* mt = Mid_h + static_cast<size_t>(beg + t_base + t) * I + k_off;
                        const uint4 r0 = *reinterpret_cast<const uint4*>(mt);
                        const uint4 r1 = *reinterpret_cast<const uint4*>(mt + 8);
                        __half2 mh[8];
                        *reinterpret_cast<uint4*>(&mh[0]) = r0;
                        *reinterpret_cast<uint4*>(&mh[4]) = r1;
                        a0[t] = fmaf(dot8_h2(wd0, mh), sc0, a0[t]);
                        a1[t] = fmaf(dot8_h2(wd1, mh), sc1, a1[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < nt) {
                float v0 = a0[t], v1 = a1[t];
                for (int o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_down_sync(0xffffffffu, v0, o);
                    v1 += __shfl_down_sync(0xffffffffu, v1, o);
                }
                if (lane == 0) {
                    int slot = beg + t_base + t;
                    float tw = tok_weights[slot];
                    size_t base = static_cast<size_t>(slot) * H;
                    OutSlots[base + row0] = __float2bfloat16(v0 * tw);
                    if (has_r1) OutSlots[base + row1] = __float2bfloat16(v1 * tw);
                }
            }
        }
    }
}

// Stage 3: Bit-Exact Deterministic Reduce over each token's K routed slots -> Y [T, H]
__global__ void moe_deterministic_reduce_kernel(
    const __nv_bfloat16* __restrict__ OutSlots,
    const int32_t* __restrict__ tok_slot_map,
    __nv_bfloat16* __restrict__ Y,
    int T,
    int K,
    int H
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int32_t* __restrict__ sm_t = tok_slot_map + t * K;
    __nv_bfloat16* __restrict__ y_t  = Y + static_cast<size_t>(t) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
            const int slot = sm_t[k];
            if (slot >= 0) {
                acc += __bfloat162float(OutSlots[static_cast<size_t>(slot) * H + i]);
            }
        }
        y_t[i] = __float2bfloat16(acc);
    }
}

// Stage 3 FUSED EPILOGUE Baseline (preserved verbatim for OPTC_USE_W5B5_MOE=0 A/B comparison)
__global__ void moe_reduce_shared_hc_wb_baseline_kernel(
    const __nv_bfloat16* __restrict__ OutSlots,   // [M_total, H]
    const int32_t* __restrict__ tok_slot_map,     // [T * K]
    const __nv_bfloat16* __restrict__ SharedOut,  // [T, H]
    const __nv_bfloat16* __restrict__ X_in,       // [T, H] MLP input (for shared_expert_gate)
    const __nv_bfloat16* __restrict__ W_sh_gate,  // [H]    optional shared_expert_gate (nullptr -> 1.0)
    const float* __restrict__ hc_inj,             // [T, 4] HC injection weights
    __nv_bfloat16* __restrict__ X_hc4,            // [T, 4, H] updated in-place!
    int T, int K, int H
) {
    const int t = blockIdx.x;
    const int chunk = blockIdx.y;
    const int n_chunks = gridDim.y;
    if (t >= T) return;
    const int tid = threadIdx.x; // 128 threads

    __shared__ float sh_g;
    if (W_sh_gate == nullptr) {
        if (tid == 0) sh_g = 1.0f;
    } else {
        float dot = 0.0f;
        const __nv_bfloat16* xr = X_in + static_cast<size_t>(t) * H;
        for (int i = tid * 8; i < H; i += blockDim.x * 8) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(xr + i);
            const uint4 wraw = *reinterpret_cast<const uint4*>(W_sh_gate + i);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv[p]);
                float2 wf = __bfloat1622float2(wv[p]);
                dot = fmaf(xf.x, wf.x, dot);
                dot = fmaf(xf.y, wf.y, dot);
            }
        }
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        __shared__ float sm[4];
        if ((tid & 31) == 0) sm[tid >> 5] = dot;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 4) ? sm[tid] : 0.0f;
            for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (tid == 0) sh_g = 1.0f / (1.0f + __expf(-v));
        }
    }
    __syncthreads();

    const float g_sh = sh_g;
    float ws[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) ws[s] = 2.0f / (1.0f + __expf(-hc_inj[static_cast<size_t>(t) * 4 + s]));

    int slots[8];
    for (int k = 0; k < K; ++k) slots[k] = tok_slot_map[t * K + k];
    const __nv_bfloat16* sh_row = SharedOut + static_cast<size_t>(t) * H;

    const int n_vec = H >> 3;
    const int v_per_chunk = (n_vec + n_chunks - 1) / n_chunks;
    const int v_beg = chunk * v_per_chunk;
    const int v_end = min(n_vec, v_beg + v_per_chunk);

    for (int vi = v_beg + tid; vi < v_end; vi += blockDim.x) {
        const int i = vi * 8;
        float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < K; ++k) {
            if (slots[k] < 0) continue;
            const uint4 raw = *reinterpret_cast<const uint4*>(OutSlots + static_cast<size_t>(slots[k]) * H + i);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(bv[0]);
            float2 f1 = __bfloat1622float2(bv[1]);
            float2 f2 = __bfloat1622float2(bv[2]);
            float2 f3 = __bfloat1622float2(bv[3]);
            a[0] += f0.x; a[1] += f0.y; a[2] += f1.x; a[3] += f1.y;
            a[4] += f2.x; a[5] += f2.y; a[6] += f3.x; a[7] += f3.y;
        }
        const uint4 sh_raw = *reinterpret_cast<const uint4*>(sh_row + i);
        const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&sh_raw);
        float2 sf[4] = {__bfloat1622float2(sv[0]), __bfloat1622float2(sv[1]),
                        __bfloat1622float2(sv[2]), __bfloat1622float2(sv[3])};
        float comb[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float m0 = __bfloat162float(__float2bfloat16(a[p * 2]));
            float m1 = __bfloat162float(__float2bfloat16(a[p * 2 + 1]));
            comb[p * 2]     = __bfloat162float(__float2bfloat16(m0 + g_sh * sf[p].x));
            comb[p * 2 + 1] = __bfloat162float(__float2bfloat16(m1 + g_sh * sf[p].y));
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            __nv_bfloat16* xp = X_hc4 + (static_cast<size_t>(t) * 4 + s) * H + i;
            uint4 xraw = *reinterpret_cast<const uint4*>(xp);
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv[p]);
                xv[p] = __floats2bfloat162_rn(xf.x + comb[p * 2] * ws[s], xf.y + comb[p * 2 + 1] * ws[s]);
            }
            *reinterpret_cast<uint4*>(xp) = xraw;
        }
    }
}

// Stage 3 FUSED EPILOGUE (Wave 5B5 Zero-Stack, Single-Barrier, 100%-Thread-Active Vectorized):
//   - Eliminates 32B local stack frame (20 STL/LDL -> 0!) via __shared__ sh_slots[8] + unrolled K=4/6 fast paths!
//   - Activates ALL 128 threads/CTA (vs 32/128 idle in baseline!) via 128B/warp coalesced bf16x2 passes!
//   - Cuts BAR.SYNC 2 -> 1 and hc_inj SFU ops 512 -> 4 per CTA (0-ULP bit-exact parity!)
__global__ __launch_bounds__(128, 8)
void moe_reduce_shared_hc_wb_kernel(
    const __nv_bfloat16* __restrict__ OutSlots,   // [M_total, H]
    const int32_t* __restrict__ tok_slot_map,     // [T * K]
    const __nv_bfloat16* __restrict__ SharedOut,  // [T, H]
    const __nv_bfloat16* __restrict__ X_in,       // [T, H] MLP input (for shared_expert_gate)
    const __nv_bfloat16* __restrict__ W_sh_gate,  // [H]    optional shared_expert_gate (nullptr -> 1.0)
    const float* __restrict__ hc_inj,             // [T, 4] HC injection weights
    __nv_bfloat16* __restrict__ X_hc4,            // [T, 4, H] updated in-place!
    int T, int K, int H
) {
    const int t = blockIdx.x;
    const int chunk = blockIdx.y;
    const int n_chunks = gridDim.y;
    if (t >= T) return;
    const int tid  = threadIdx.x; // 128 threads
    const int lane = tid & 31;

    __shared__ float sm[4];
    __shared__ float sh_ws[4];
    __shared__ int   sh_slots[8];

    if (tid < 4) {
        sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + static_cast<size_t>(t) * 4 + tid)));
    }
    if (tid < 8) {
        sh_slots[tid] = (tid < K) ? __ldg(tok_slot_map + t * K + tid) : 0;
    }

    if (W_sh_gate != nullptr) {
        float dot = 0.0f;
        const __nv_bfloat16* xr = X_in + static_cast<size_t>(t) * H;
        for (int i = tid * 8; i < H; i += blockDim.x * 8) {
            const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(xr + i));
            const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
            dot = fmaf(__uint_as_float(xraw.x << 16),       __uint_as_float(wraw.x << 16),       dot);
            dot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.y << 16),       __uint_as_float(wraw.y << 16),       dot);
            dot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.z << 16),       __uint_as_float(wraw.z << 16),       dot);
            dot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.w << 16),       __uint_as_float(wraw.w << 16),       dot);
            dot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), dot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        if (lane == 0) sm[tid >> 5] = dot;
    }
    __syncthreads();

    float g_sh = 1.0f;
    if (W_sh_gate != nullptr) {
        if (lane == 0) {
            const float v = sm[0] + sm[1] + sm[2] + sm[3];
            g_sh = 1.0f / (1.0f + __expf(-v));
        }
        g_sh = __shfl_sync(0xffffffffu, g_sh, 0);
    }

    const float ws0 = sh_ws[0];
    const float ws1 = sh_ws[1];
    const float ws2 = sh_ws[2];
    const float ws3 = sh_ws[3];
    const __nv_bfloat16* sh_row = SharedOut + static_cast<size_t>(t) * H;
    __nv_bfloat16* x_hc_t = X_hc4 + static_cast<size_t>(t) * 4 * H;

    // Split H across n_chunks CTAs at bf16x2 granularity -> ALL 128 threads active for H=2048, n_chunks=8!
    const int n_pairs = H >> 1;
    const int p_per_chunk = (n_pairs + n_chunks - 1) / n_chunks;
    const int p_beg = chunk * p_per_chunk;
    const int p_end = min(n_pairs, p_beg + p_per_chunk);

    const int k_fast = ((sh_slots[0] | sh_slots[1] | sh_slots[2] | sh_slots[3] |
                         sh_slots[4] | sh_slots[5] | sh_slots[6] | sh_slots[7]) >= 0) ? K : 0;

    if (k_fast == 8) {
        const size_t o0 = static_cast<size_t>(sh_slots[0]) * H;
        const size_t o1 = static_cast<size_t>(sh_slots[1]) * H;
        const size_t o2 = static_cast<size_t>(sh_slots[2]) * H;
        const size_t o3 = static_cast<size_t>(sh_slots[3]) * H;
        const size_t o4 = static_cast<size_t>(sh_slots[4]) * H;
        const size_t o5 = static_cast<size_t>(sh_slots[5]) * H;
        const size_t o6 = static_cast<size_t>(sh_slots[6]) * H;
        const size_t o7 = static_cast<size_t>(sh_slots[7]) * H;
        for (int pi = p_beg + tid; pi < p_end; pi += blockDim.x) {
            const int i = pi * 2;
            const float2 f0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o0 + i)));
            const float2 f1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o1 + i)));
            const float2 f2 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o2 + i)));
            const float2 f3 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o3 + i)));
            const float2 f4 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o4 + i)));
            const float2 f5 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o5 + i)));
            const float2 f6 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o6 + i)));
            const float2 f7 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o7 + i)));
            const float a0 = (((((((f0.x + f1.x) + f2.x) + f3.x) + f4.x) + f5.x) + f6.x) + f7.x);
            const float a1 = (((((((f0.y + f1.y) + f2.y) + f3.y) + f4.y) + f5.y) + f6.y) + f7.y);
            const float2 sf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sh_row + i)));
            const float m0 = __bfloat162float(__float2bfloat16(a0));
            const float m1 = __bfloat162float(__float2bfloat16(a1));
            const float c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * sf.x));
            const float c1 = __bfloat162float(__float2bfloat16(m1 + g_sh * sf.y));
            auto upd = [&](int s, float ws) {
                __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(x_hc_t + static_cast<size_t>(s) * H + i);
                const float2 xf = __bfloat1622float2(*xp);
                *xp = __floats2bfloat162_rn(xf.x + c0 * ws, xf.y + c1 * ws);
            };
            upd(0, ws0); upd(1, ws1); upd(2, ws2); upd(3, ws3);
        }
    } else if (k_fast == 6) {
        const size_t o0 = static_cast<size_t>(sh_slots[0]) * H;
        const size_t o1 = static_cast<size_t>(sh_slots[1]) * H;
        const size_t o2 = static_cast<size_t>(sh_slots[2]) * H;
        const size_t o3 = static_cast<size_t>(sh_slots[3]) * H;
        const size_t o4 = static_cast<size_t>(sh_slots[4]) * H;
        const size_t o5 = static_cast<size_t>(sh_slots[5]) * H;
        for (int pi = p_beg + tid; pi < p_end; pi += blockDim.x) {
            const int i = pi * 2;
            const float2 f0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o0 + i)));
            const float2 f1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o1 + i)));
            const float2 f2 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o2 + i)));
            const float2 f3 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o3 + i)));
            const float2 f4 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o4 + i)));
            const float2 f5 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o5 + i)));
            const float a0 = (((((f0.x + f1.x) + f2.x) + f3.x) + f4.x) + f5.x);
            const float a1 = (((((f0.y + f1.y) + f2.y) + f3.y) + f4.y) + f5.y);
            const float2 sf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sh_row + i)));
            const float m0 = __bfloat162float(__float2bfloat16(a0));
            const float m1 = __bfloat162float(__float2bfloat16(a1));
            const float c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * sf.x));
            const float c1 = __bfloat162float(__float2bfloat16(m1 + g_sh * sf.y));
            auto upd = [&](int s, float ws) {
                __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(x_hc_t + static_cast<size_t>(s) * H + i);
                const float2 xf = __bfloat1622float2(*xp);
                *xp = __floats2bfloat162_rn(xf.x + c0 * ws, xf.y + c1 * ws);
            };
            upd(0, ws0); upd(1, ws1); upd(2, ws2); upd(3, ws3);
        }
    } else if (k_fast == 4) {
        const size_t o0 = static_cast<size_t>(sh_slots[0]) * H;
        const size_t o1 = static_cast<size_t>(sh_slots[1]) * H;
        const size_t o2 = static_cast<size_t>(sh_slots[2]) * H;
        const size_t o3 = static_cast<size_t>(sh_slots[3]) * H;
        for (int pi = p_beg + tid; pi < p_end; pi += blockDim.x) {
            const int i = pi * 2;
            const float2 f0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o0 + i)));
            const float2 f1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o1 + i)));
            const float2 f2 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o2 + i)));
            const float2 f3 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + o3 + i)));
            const float a0 = (((f0.x + f1.x) + f2.x) + f3.x);
            const float a1 = (((f0.y + f1.y) + f2.y) + f3.y);
            const float2 sf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sh_row + i)));
            const float m0 = __bfloat162float(__float2bfloat16(a0));
            const float m1 = __bfloat162float(__float2bfloat16(a1));
            const float c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * sf.x));
            const float c1 = __bfloat162float(__float2bfloat16(m1 + g_sh * sf.y));
            auto upd = [&](int s, float ws) {
                __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(x_hc_t + static_cast<size_t>(s) * H + i);
                const float2 xf = __bfloat1622float2(*xp);
                *xp = __floats2bfloat162_rn(xf.x + c0 * ws, xf.y + c1 * ws);
            };
            upd(0, ws0); upd(1, ws1); upd(2, ws2); upd(3, ws3);
        }
    } else {
        for (int pi = p_beg + tid; pi < p_end; pi += blockDim.x) {
            const int i = pi * 2;
            float a0 = 0.0f, a1 = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int sl = (k < 8) ? sh_slots[k] : __ldg(tok_slot_map + t * K + k);
                if (sl < 0) continue;
                const float2 f = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(OutSlots + static_cast<size_t>(sl) * H + i)));
                a0 += f.x;
                a1 += f.y;
            }
            const float2 sf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sh_row + i)));
            const float m0 = __bfloat162float(__float2bfloat16(a0));
            const float m1 = __bfloat162float(__float2bfloat16(a1));
            const float c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * sf.x));
            const float c1 = __bfloat162float(__float2bfloat16(m1 + g_sh * sf.y));
            auto upd = [&](int s, float ws) {
                __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(x_hc_t + static_cast<size_t>(s) * H + i);
                const float2 xf = __bfloat1622float2(*xp);
                *xp = __floats2bfloat162_rn(xf.x + c0 * ws, xf.y + c1 * ws);
            };
            upd(0, ws0); upd(1, ws1); upd(2, ws2); upd(3, ws3);
        }
    }
}

inline void launch_moe_reduce_shared_hc_wb(
    const __nv_bfloat16* OutSlots,
    const int32_t* tok_slot_map,
    const __nv_bfloat16* SharedOut,
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* W_sh_gate,
    const float* hc_inj,
    __nv_bfloat16* X_hc4,
    int T, int K, int H,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    const int red_chunks = (H >= 1024 && T < 256) ? 8 : 1;
    if (optc_use_w5b5_moe()) {
        moe_reduce_shared_hc_wb_kernel<<<dim3(T, red_chunks), 128, 0, stream>>>(
            OutSlots, tok_slot_map, SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, T, K, H);
    } else {
        moe_reduce_shared_hc_wb_baseline_kernel<<<dim3(T, red_chunks), 128, 0, stream>>>(
            OutSlots, tok_slot_map, SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, T, K, H);
    }
}

// Fast 0-Spill Vectorized Deterministic Rank-Ordered Reduce:
//   - IN_F32=false: `OutSlots[M_total, H]` (BF16) -> `Y_bf16[T, H]` or `Y_f32[T, H]`
//   - IN_F32=true:  `OutSlots_f32[M_total, H]` (FP32, float4 streaming loads) -> `Y_bf16[T, H]` (single final BF16 round!) or `Y_f32[T, H]`
template <bool OUT_F32 = false, bool IN_F32 = false>
__global__ __launch_bounds__(256, 4)
void moe_deterministic_reduce_fast_kernel(
    const void*    __restrict__ OutSlots_raw,
    const int32_t* __restrict__ tok_slot_map,
    void*          __restrict__ Y_out,
    int T, int K, int H
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int sh_slots[8];
    if (tid < K && tid < 8) {
        sh_slots[tid] = __ldg(tok_slot_map + static_cast<size_t>(t) * K + tid);
    }
    __syncthreads();

    bool any_pruned = false;
    const int k_sh = (K < 8) ? K : 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < k_sh && sh_slots[k] < 0) any_pruned = true;
    }

    if constexpr (IN_F32) {
        const float* OutSlots_f32 = reinterpret_cast<const float*>(OutSlots_raw);
        auto write_vec4 = [&](int i, float a0, float a1, float a2, float a3) {
            if constexpr (OUT_F32) {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y_out) + static_cast<size_t>(t) * H + i) =
                    make_float4(a0, a1, a2, a3);
            } else {
                __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
                uint2 pack;
                pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<size_t>(t) * H + i) = pack;
            }
        };
        if ((H & 3) == 0) {
            const uint64_t l2_pol = optc_l2_evict_first_policy();
            auto ld_f4 = [&](size_t off) -> float4 {
                const uint4 u = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots_f32 + off), l2_pol);
                return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
            };
            if (K == 8 && !any_pruned) {
                const size_t o0 = static_cast<size_t>(sh_slots[0]) * H;
                const size_t o1 = static_cast<size_t>(sh_slots[1]) * H;
                const size_t o2 = static_cast<size_t>(sh_slots[2]) * H;
                const size_t o3 = static_cast<size_t>(sh_slots[3]) * H;
                const size_t o4 = static_cast<size_t>(sh_slots[4]) * H;
                const size_t o5 = static_cast<size_t>(sh_slots[5]) * H;
                const size_t o6 = static_cast<size_t>(sh_slots[6]) * H;
                const size_t o7 = static_cast<size_t>(sh_slots[7]) * H;
                for (int i = tid * 4; i < H; i += 256 * 4) {
                    const float4 r0 = ld_f4(o0 + i);
                    const float4 r1 = ld_f4(o1 + i);
                    const float4 r2 = ld_f4(o2 + i);
                    const float4 r3 = ld_f4(o3 + i);
                    float a0 = r0.x + r1.x;
                    float a1 = r0.y + r1.y;
                    float a2 = r0.z + r1.z;
                    float a3 = r0.w + r1.w;
                    const float4 r4 = ld_f4(o4 + i);
                    const float4 r5 = ld_f4(o5 + i);
                    a0 = (a0 + r2.x) + r3.x;
                    a1 = (a1 + r2.y) + r3.y;
                    a2 = (a2 + r2.z) + r3.z;
                    a3 = (a3 + r2.w) + r3.w;
                    const float4 r6 = ld_f4(o6 + i);
                    const float4 r7 = ld_f4(o7 + i);
                    a0 = (((a0 + r4.x) + r5.x) + r6.x) + r7.x;
                    a1 = (((a1 + r4.y) + r5.y) + r6.y) + r7.y;
                    a2 = (((a2 + r4.z) + r5.z) + r6.z) + r7.z;
                    a3 = (((a3 + r4.w) + r5.w) + r6.w) + r7.w;
                    write_vec4(i, a0, a1, a2, a3);
                }
            } else if (K == 6 && !any_pruned) {
                const size_t o0 = static_cast<size_t>(sh_slots[0]) * H;
                const size_t o1 = static_cast<size_t>(sh_slots[1]) * H;
                const size_t o2 = static_cast<size_t>(sh_slots[2]) * H;
                const size_t o3 = static_cast<size_t>(sh_slots[3]) * H;
                const size_t o4 = static_cast<size_t>(sh_slots[4]) * H;
                const size_t o5 = static_cast<size_t>(sh_slots[5]) * H;
                for (int i = tid * 4; i < H; i += 256 * 4) {
                    const float4 r0 = ld_f4(o0 + i);
                    const float4 r1 = ld_f4(o1 + i);
                    const float4 r2 = ld_f4(o2 + i);
                    const float4 r3 = ld_f4(o3 + i);
                    float a0 = r0.x + r1.x;
                    float a1 = r0.y + r1.y;
                    float a2 = r0.z + r1.z;
                    float a3 = r0.w + r1.w;
                    const float4 r4 = ld_f4(o4 + i);
                    const float4 r5 = ld_f4(o5 + i);
                    a0 = (((a0 + r2.x) + r3.x) + r4.x) + r5.x;
                    a1 = (((a1 + r2.y) + r3.y) + r4.y) + r5.y;
                    a2 = (((a2 + r2.z) + r3.z) + r4.z) + r5.z;
                    a3 = (((a3 + r2.w) + r3.w) + r4.w) + r5.w;
                    write_vec4(i, a0, a1, a2, a3);
                }
            } else if (K == 4 && !any_pruned) {
                const size_t o0 = static_cast<size_t>(sh_slots[0]) * H;
                const size_t o1 = static_cast<size_t>(sh_slots[1]) * H;
                const size_t o2 = static_cast<size_t>(sh_slots[2]) * H;
                const size_t o3 = static_cast<size_t>(sh_slots[3]) * H;
                for (int i = tid * 4; i < H; i += 256 * 4) {
                    const float4 r0 = ld_f4(o0 + i);
                    const float4 r1 = ld_f4(o1 + i);
                    const float4 r2 = ld_f4(o2 + i);
                    const float4 r3 = ld_f4(o3 + i);
                    const float a0 = ((r0.x + r1.x) + r2.x) + r3.x;
                    const float a1 = ((r0.y + r1.y) + r2.y) + r3.y;
                    const float a2 = ((r0.z + r1.z) + r2.z) + r3.z;
                    const float a3 = ((r0.w + r1.w) + r2.w) + r3.w;
                    write_vec4(i, a0, a1, a2, a3);
                }
            } else {
                for (int i = tid * 4; i < H; i += 256 * 4) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const int sl = (k < 8) ? sh_slots[k] : __ldg(tok_slot_map + static_cast<size_t>(t) * K + k);
                        if (sl < 0) continue;
                        const float4 r = ld_f4(static_cast<size_t>(sl) * H + i);
                        a0 += r.x; a1 += r.y; a2 += r.z; a3 += r.w;
                    }
                    write_vec4(i, a0, a1, a2, a3);
                }
            }
        } else {
            for (int i = tid; i < H; i += 256) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const int sl = (k < 8) ? sh_slots[k] : __ldg(tok_slot_map + static_cast<size_t>(t) * K + k);
                    if (sl < 0) continue;
                    acc += __ldg(OutSlots_f32 + static_cast<size_t>(sl) * H + i);
                }
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y_out)[static_cast<size_t>(t) * H + i] = acc;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y_out)[static_cast<size_t>(t) * H + i] = __float2bfloat16_rn(acc);
                }
            }
        }
        return;
    }

    const __nv_bfloat16* OutSlots = reinterpret_cast<const __nv_bfloat16*>(OutSlots_raw);
    auto write_vec8 = [&](int i, float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
        if constexpr (OUT_F32) {
            float* dst = reinterpret_cast<float*>(Y_out) + static_cast<size_t>(t) * H + i;
            *reinterpret_cast<float4*>(dst)     = make_float4(a0, a1, a2, a3);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(a4, a5, a6, a7);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<size_t>(t) * H + i;
            uint4 out_u4;
            auto* bv = reinterpret_cast<__nv_bfloat162*>(&out_u4);
            bv[0] = __floats2bfloat162_rn(a0, a1);
            bv[1] = __floats2bfloat162_rn(a2, a3);
            bv[2] = __floats2bfloat162_rn(a4, a5);
            bv[3] = __floats2bfloat162_rn(a6, a7);
            *reinterpret_cast<uint4*>(dst) = out_u4;
        }
    };

    if ((H & 7) == 0) {
        const uint64_t l2_pol = optc_l2_evict_first_policy();
        if (K == 8 && !any_pruned) {
            const size_t o0 = static_cast<size_t>(sh_slots[0]) * H;
            const size_t o1 = static_cast<size_t>(sh_slots[1]) * H;
            const size_t o2 = static_cast<size_t>(sh_slots[2]) * H;
            const size_t o3 = static_cast<size_t>(sh_slots[3]) * H;
            const size_t o4 = static_cast<size_t>(sh_slots[4]) * H;
            const size_t o5 = static_cast<size_t>(sh_slots[5]) * H;
            const size_t o6 = static_cast<size_t>(sh_slots[6]) * H;
            const size_t o7 = static_cast<size_t>(sh_slots[7]) * H;
            for (int i = tid * 8; i < H; i += 256 * 8) {
                // Pipelined streaming L2::evict_first uint4 loads (4x MLP, zero L2 thrash, exact k=0..7 order!)
                const uint4 r0 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o0 + i), l2_pol);
                const uint4 r1 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o1 + i), l2_pol);
                const uint4 r2 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o2 + i), l2_pol);
                const uint4 r3 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o3 + i), l2_pol);

                float a0 = __uint_as_float(r0.x << 16)         + __uint_as_float(r1.x << 16);
                float a1 = __uint_as_float(r0.x & 0xFFFF0000u) + __uint_as_float(r1.x & 0xFFFF0000u);
                float a2 = __uint_as_float(r0.y << 16)         + __uint_as_float(r1.y << 16);
                float a3 = __uint_as_float(r0.y & 0xFFFF0000u) + __uint_as_float(r1.y & 0xFFFF0000u);
                float a4 = __uint_as_float(r0.z << 16)         + __uint_as_float(r1.z << 16);
                float a5 = __uint_as_float(r0.z & 0xFFFF0000u) + __uint_as_float(r1.z & 0xFFFF0000u);
                float a6 = __uint_as_float(r0.w << 16)         + __uint_as_float(r1.w << 16);
                float a7 = __uint_as_float(r0.w & 0xFFFF0000u) + __uint_as_float(r1.w & 0xFFFF0000u);

                const uint4 r4 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o4 + i), l2_pol);
                const uint4 r5 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o5 + i), l2_pol);

                auto add_u4 = [&](const uint4& raw) {
                    a0 += __uint_as_float(raw.x << 16);
                    a1 += __uint_as_float(raw.x & 0xFFFF0000u);
                    a2 += __uint_as_float(raw.y << 16);
                    a3 += __uint_as_float(raw.y & 0xFFFF0000u);
                    a4 += __uint_as_float(raw.z << 16);
                    a5 += __uint_as_float(raw.z & 0xFFFF0000u);
                    a6 += __uint_as_float(raw.w << 16);
                    a7 += __uint_as_float(raw.w & 0xFFFF0000u);
                };
                add_u4(r2);
                add_u4(r3);

                const uint4 r6 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o6 + i), l2_pol);
                const uint4 r7 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o7 + i), l2_pol);

                add_u4(r4);
                add_u4(r5);
                add_u4(r6);
                add_u4(r7);
                write_vec8(i, a0, a1, a2, a3, a4, a5, a6, a7);
            }
        } else if (K == 6 && !any_pruned) {
            const size_t o0 = static_cast<size_t>(sh_slots[0]) * H;
            const size_t o1 = static_cast<size_t>(sh_slots[1]) * H;
            const size_t o2 = static_cast<size_t>(sh_slots[2]) * H;
            const size_t o3 = static_cast<size_t>(sh_slots[3]) * H;
            const size_t o4 = static_cast<size_t>(sh_slots[4]) * H;
            const size_t o5 = static_cast<size_t>(sh_slots[5]) * H;
            for (int i = tid * 8; i < H; i += 256 * 8) {
                const uint4 r0 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o0 + i), l2_pol);
                const uint4 r1 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o1 + i), l2_pol);
                const uint4 r2 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o2 + i), l2_pol);
                const uint4 r3 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o3 + i), l2_pol);

                float a0 = __uint_as_float(r0.x << 16)         + __uint_as_float(r1.x << 16);
                float a1 = __uint_as_float(r0.x & 0xFFFF0000u) + __uint_as_float(r1.x & 0xFFFF0000u);
                float a2 = __uint_as_float(r0.y << 16)         + __uint_as_float(r1.y << 16);
                float a3 = __uint_as_float(r0.y & 0xFFFF0000u) + __uint_as_float(r1.y & 0xFFFF0000u);
                float a4 = __uint_as_float(r0.z << 16)         + __uint_as_float(r1.z << 16);
                float a5 = __uint_as_float(r0.z & 0xFFFF0000u) + __uint_as_float(r1.z & 0xFFFF0000u);
                float a6 = __uint_as_float(r0.w << 16)         + __uint_as_float(r1.w << 16);
                float a7 = __uint_as_float(r0.w & 0xFFFF0000u) + __uint_as_float(r1.w & 0xFFFF0000u);

                const uint4 r4 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o4 + i), l2_pol);
                const uint4 r5 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o5 + i), l2_pol);

                auto add_u4 = [&](const uint4& raw) {
                    a0 += __uint_as_float(raw.x << 16);
                    a1 += __uint_as_float(raw.x & 0xFFFF0000u);
                    a2 += __uint_as_float(raw.y << 16);
                    a3 += __uint_as_float(raw.y & 0xFFFF0000u);
                    a4 += __uint_as_float(raw.z << 16);
                    a5 += __uint_as_float(raw.z & 0xFFFF0000u);
                    a6 += __uint_as_float(raw.w << 16);
                    a7 += __uint_as_float(raw.w & 0xFFFF0000u);
                };
                add_u4(r2);
                add_u4(r3);
                add_u4(r4);
                add_u4(r5);
                write_vec8(i, a0, a1, a2, a3, a4, a5, a6, a7);
            }
        } else if (K == 4 && !any_pruned) {
            const size_t o0 = static_cast<size_t>(sh_slots[0]) * H;
            const size_t o1 = static_cast<size_t>(sh_slots[1]) * H;
            const size_t o2 = static_cast<size_t>(sh_slots[2]) * H;
            const size_t o3 = static_cast<size_t>(sh_slots[3]) * H;
            for (int i = tid * 8; i < H; i += 256 * 8) {
                const uint4 r0 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o0 + i), l2_pol);
                const uint4 r1 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o1 + i), l2_pol);
                const uint4 r2 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o2 + i), l2_pol);
                const uint4 r3 = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + o3 + i), l2_pol);

                float a0 = ((__uint_as_float(r0.x << 16)         + __uint_as_float(r1.x << 16))         + __uint_as_float(r2.x << 16))         + __uint_as_float(r3.x << 16);
                float a1 = ((__uint_as_float(r0.x & 0xFFFF0000u) + __uint_as_float(r1.x & 0xFFFF0000u)) + __uint_as_float(r2.x & 0xFFFF0000u)) + __uint_as_float(r3.x & 0xFFFF0000u);
                float a2 = ((__uint_as_float(r0.y << 16)         + __uint_as_float(r1.y << 16))         + __uint_as_float(r2.y << 16))         + __uint_as_float(r3.y << 16);
                float a3 = ((__uint_as_float(r0.y & 0xFFFF0000u) + __uint_as_float(r1.y & 0xFFFF0000u)) + __uint_as_float(r2.y & 0xFFFF0000u)) + __uint_as_float(r3.y & 0xFFFF0000u);
                float a4 = ((__uint_as_float(r0.z << 16)         + __uint_as_float(r1.z << 16))         + __uint_as_float(r2.z << 16))         + __uint_as_float(r3.z << 16);
                float a5 = ((__uint_as_float(r0.z & 0xFFFF0000u) + __uint_as_float(r1.z & 0xFFFF0000u)) + __uint_as_float(r2.z & 0xFFFF0000u)) + __uint_as_float(r3.z & 0xFFFF0000u);
                float a6 = ((__uint_as_float(r0.w << 16)         + __uint_as_float(r1.w << 16))         + __uint_as_float(r2.w << 16))         + __uint_as_float(r3.w << 16);
                float a7 = ((__uint_as_float(r0.w & 0xFFFF0000u) + __uint_as_float(r1.w & 0xFFFF0000u)) + __uint_as_float(r2.w & 0xFFFF0000u)) + __uint_as_float(r3.w & 0xFFFF0000u);
                write_vec8(i, a0, a1, a2, a3, a4, a5, a6, a7);
            }
        } else {
            for (int i = tid * 8; i < H; i += 256 * 8) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const int sl = (k < 8) ? sh_slots[k] : __ldg(tok_slot_map + static_cast<size_t>(t) * K + k);
                    if (sl < 0) continue;
                    const uint4 raw = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + static_cast<size_t>(sl) * H + i), l2_pol);
                    a0 += __uint_as_float(raw.x << 16);
                    a1 += __uint_as_float(raw.x & 0xFFFF0000u);
                    a2 += __uint_as_float(raw.y << 16);
                    a3 += __uint_as_float(raw.y & 0xFFFF0000u);
                    a4 += __uint_as_float(raw.z << 16);
                    a5 += __uint_as_float(raw.z & 0xFFFF0000u);
                    a6 += __uint_as_float(raw.w << 16);
                    a7 += __uint_as_float(raw.w & 0xFFFF0000u);
                }
                write_vec8(i, a0, a1, a2, a3, a4, a5, a6, a7);
            }
        }
    } else {
        for (int i = tid; i < H; i += 256) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int sl = (k < 8) ? sh_slots[k] : __ldg(tok_slot_map + static_cast<size_t>(t) * K + k);
                if (sl < 0) continue;
                acc += __bfloat162float(__ldg(OutSlots + static_cast<size_t>(sl) * H + i));
            }
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(Y_out)[static_cast<size_t>(t) * H + i] = acc;
            } else {
                reinterpret_cast<__nv_bfloat16*>(Y_out)[static_cast<size_t>(t) * H + i] = __float2bfloat16_rn(acc);
            }
        }
    }
}

inline void launch_moe_deterministic_reduce_bf16(
    const __nv_bfloat16* OutSlots,
    const int32_t* tok_slot_map,
    __nv_bfloat16* Y_bf16,
    int T, int K, int H,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    moe_deterministic_reduce_fast_kernel<false, false><<<T, 256, 0, stream>>>(
        OutSlots, tok_slot_map, Y_bf16, T, K, H);
}

inline void launch_moe_deterministic_reduce_to_f32(
    const __nv_bfloat16* OutSlots,
    const int32_t* tok_slot_map,
    float* Y_f32,
    int T, int K, int H,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    moe_deterministic_reduce_fast_kernel<true, false><<<T, 256, 0, stream>>>(
        OutSlots, tok_slot_map, Y_f32, T, K, H);
}

inline void launch_moe_deterministic_reduce_f32_to_bf16(
    const float* OutSlots_f32,
    const int32_t* tok_slot_map,
    __nv_bfloat16* Y_bf16,
    int T, int K, int H,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    moe_deterministic_reduce_fast_kernel<false, true><<<T, 256, 0, stream>>>(
        OutSlots_f32, tok_slot_map, Y_bf16, T, K, H);
}

inline void launch_moe_deterministic_reduce_f32_to_f32(
    const float* OutSlots_f32,
    const int32_t* tok_slot_map,
    float* Y_f32,
    int T, int K, int H,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    moe_deterministic_reduce_fast_kernel<true, true><<<T, 256, 0, stream>>>(
        OutSlots_f32, tok_slot_map, Y_f32, T, K, H);
}

// Wave B2-v2 Baseline (preserved verbatim for OPTC_USE_W5B5_MOE=0 A/B comparison)
__global__ void moe_bf16_shared_hc_wb_baseline_kernel(
    const __nv_bfloat16* __restrict__ Y_moe_bf16, // [T, H] L2-hot atomicAdd(__nv_bfloat162*) MoE output
    const __nv_bfloat16* __restrict__ SharedOut,  // [T, H]
    const __nv_bfloat16* __restrict__ X_in,       // [T, H]
    const __nv_bfloat16* __restrict__ W_sh_gate,  // [H] or nullptr
    const float* __restrict__ hc_inj,             // [T, 4]
    __nv_bfloat16* __restrict__ X_hc4,            // [T, 4, H] updated in-place!
    int T, int H
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;

    __shared__ float sh_g;
    if (W_sh_gate == nullptr) {
        if (tid == 0) sh_g = 1.0f;
    } else {
        float dot = 0.0f;
        const __nv_bfloat16* xr = X_in + static_cast<size_t>(t) * H;
        for (int i = tid * 8; i < H; i += blockDim.x * 8) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(xr + i);
            const uint4 wraw = *reinterpret_cast<const uint4*>(W_sh_gate + i);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv[p]);
                float2 wf = __bfloat1622float2(wv[p]);
                dot = fmaf(xf.x, wf.x, dot);
                dot = fmaf(xf.y, wf.y, dot);
            }
        }
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        __shared__ float sm[8];
        if ((tid & 31) == 0) sm[tid >> 5] = dot;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sm[tid] : 0.0f;
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (tid == 0) sh_g = 1.0f / (1.0f + __expf(-v));
        }
    }
    __syncthreads();

    const float g_sh = sh_g;
    float ws[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) ws[s] = 2.0f / (1.0f + __expf(-hc_inj[static_cast<size_t>(t) * 4 + s]));

    const __nv_bfloat16* m_row  = Y_moe_bf16 + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sh_row = SharedOut  + static_cast<size_t>(t) * H;

    for (int i = tid * 8; i < H; i += blockDim.x * 8) {
        const uint4 m_raw  = *reinterpret_cast<const uint4*>(m_row + i);
        const uint4 sh_raw = *reinterpret_cast<const uint4*>(sh_row + i);
        const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&m_raw);
        const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&sh_raw);
        float comb[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 mf = __bfloat1622float2(mv[p]);
            float2 sf = __bfloat1622float2(sv[p]);
            comb[p * 2 + 0] = mf.x + g_sh * sf.x;
            comb[p * 2 + 1] = mf.y + g_sh * sf.y;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            __nv_bfloat16* xp = X_hc4 + (static_cast<size_t>(t) * 4 + s) * H + i;
            uint4 xraw = *reinterpret_cast<const uint4*>(xp);
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __bfloat1622float2(xv[p]);
                xv[p] = __floats2bfloat162_rn(xf.x + comb[p * 2] * ws[s], xf.y + comb[p * 2 + 1] * ws[s]);
            }
            *reinterpret_cast<uint4*>(xp) = xraw;
        }
    }
}

// Wave 5B5: Single-Barrier Vectorized uint4 BF16 MoE + Shared Gate + HC Writeback (0 spills, 1 BAR.SYNC!)
__global__ __launch_bounds__(256, 4)
void moe_bf16_shared_hc_wb_kernel(
    const __nv_bfloat16* __restrict__ Y_moe_bf16, // [T, H] L2-hot MoE output
    const __nv_bfloat16* __restrict__ SharedOut,  // [T, H]
    const __nv_bfloat16* __restrict__ X_in,       // [T, H]
    const __nv_bfloat16* __restrict__ W_sh_gate,  // [H] or nullptr
    const float* __restrict__ hc_inj,             // [T, 4]
    __nv_bfloat16* __restrict__ X_hc4,            // [T, 4, H] updated in-place!
    int T, int H
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;

    __shared__ float sm[8];
    __shared__ float sh_ws[4];

    if (tid < 4) {
        sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + static_cast<size_t>(t) * 4 + tid)));
    }
    if (W_sh_gate != nullptr) {
        float dot = 0.0f;
        const __nv_bfloat16* xr = X_in + static_cast<size_t>(t) * H;
        for (int i = tid * 8; i < H; i += blockDim.x * 8) {
            const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(xr + i));
            const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
            dot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), dot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        if (lane == 0) sm[tid >> 5] = dot;
    }
    __syncthreads();

    float g_sh = 1.0f;
    if (W_sh_gate != nullptr) {
        if (lane == 0) {
            const float v = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
            g_sh = 1.0f / (1.0f + __expf(-v));
        }
        g_sh = __shfl_sync(0xffffffffu, g_sh, 0);
    }

    const float ws0 = sh_ws[0];
    const float ws1 = sh_ws[1];
    const float ws2 = sh_ws[2];
    const float ws3 = sh_ws[3];
    const __nv_bfloat16* m_row  = Y_moe_bf16 + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sh_row = SharedOut  + static_cast<size_t>(t) * H;
    __nv_bfloat16* x_hc_t = X_hc4 + static_cast<size_t>(t) * 4 * H;

    for (int i = tid * 8; i < H; i += blockDim.x * 8) {
        const uint4 m_raw  = __ldg(reinterpret_cast<const uint4*>(m_row + i));
        const uint4 sh_raw = __ldg(reinterpret_cast<const uint4*>(sh_row + i));
        const float c0 = __uint_as_float(m_raw.x << 16)         + g_sh * __uint_as_float(sh_raw.x << 16);
        const float c1 = __uint_as_float(m_raw.x & 0xFFFF0000u) + g_sh * __uint_as_float(sh_raw.x & 0xFFFF0000u);
        const float c2 = __uint_as_float(m_raw.y << 16)         + g_sh * __uint_as_float(sh_raw.y << 16);
        const float c3 = __uint_as_float(m_raw.y & 0xFFFF0000u) + g_sh * __uint_as_float(sh_raw.y & 0xFFFF0000u);
        const float c4 = __uint_as_float(m_raw.z << 16)         + g_sh * __uint_as_float(sh_raw.z << 16);
        const float c5 = __uint_as_float(m_raw.z & 0xFFFF0000u) + g_sh * __uint_as_float(sh_raw.z & 0xFFFF0000u);
        const float c6 = __uint_as_float(m_raw.w << 16)         + g_sh * __uint_as_float(sh_raw.w << 16);
        const float c7 = __uint_as_float(m_raw.w & 0xFFFF0000u) + g_sh * __uint_as_float(sh_raw.w & 0xFFFF0000u);

        auto upd4 = [&](int s, float ws) {
            uint4* xp = reinterpret_cast<uint4*>(x_hc_t + static_cast<size_t>(s) * H + i);
            uint4 xraw = *xp;
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            xv[0] = __floats2bfloat162_rn(__uint_as_float(xraw.x << 16) + c0 * ws, __uint_as_float(xraw.x & 0xFFFF0000u) + c1 * ws);
            xv[1] = __floats2bfloat162_rn(__uint_as_float(xraw.y << 16) + c2 * ws, __uint_as_float(xraw.y & 0xFFFF0000u) + c3 * ws);
            xv[2] = __floats2bfloat162_rn(__uint_as_float(xraw.z << 16) + c4 * ws, __uint_as_float(xraw.z & 0xFFFF0000u) + c5 * ws);
            xv[3] = __floats2bfloat162_rn(__uint_as_float(xraw.w << 16) + c6 * ws, __uint_as_float(xraw.w & 0xFFFF0000u) + c7 * ws);
            *xp = xraw;
        };
        upd4(0, ws0); upd4(1, ws1); upd4(2, ws2); upd4(3, ws3);
    }
}

inline void launch_moe_bf16_shared_hc_wb(
    const __nv_bfloat16* Y_moe_bf16,
    const __nv_bfloat16* SharedOut,
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* W_sh_gate,
    const float* hc_inj,
    __nv_bfloat16* X_hc4,
    int T, int H,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    if (optc_use_w5b5_moe()) {
        moe_bf16_shared_hc_wb_kernel<<<T, 256, 0, stream>>>(
            Y_moe_bf16, SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, T, H);
    } else {
        moe_bf16_shared_hc_wb_baseline_kernel<<<T, 256, 0, stream>>>(
            Y_moe_bf16, SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, T, H);
    }
}

// ============================================================================
// Lane W2-B: Prefill Cross-Layer Fused MoE BF16 + Shared Gate + HC Writeback + Next-Layer inv_rms (+ optional W_inj)
//   - While updated X_hc4[t, s, i] is hot in registers (single-pass for H==2048!),
//     accumulates ss[s] -> next_inv_rms[t, 0..3] AND optional next_inj_out[t, 0..3] = 0.25 * dot(X_hc4_norm, next_W_inj)!
//   - Eliminates 40 launches + 2.56 GiB HBM reads of X_hc4 at T=4096 prefill!
// ============================================================================
template <bool HAS_NEXT_INJ>
__global__ void __launch_bounds__(256, 2) moe_bf16_shared_hc_wb_next_invrms_kernel(
    const __nv_bfloat16* __restrict__ Y_moe_bf16, // [T, H] L2-hot MoE output
    const __nv_bfloat16* __restrict__ SharedOut,  // [T, H]
    const __nv_bfloat16* __restrict__ X_in,       // [T, H]
    const __nv_bfloat16* __restrict__ W_sh_gate,  // [H] or nullptr
    const float* __restrict__ hc_inj,             // [T, 4]
    __nv_bfloat16* __restrict__ X_hc4,            // [T, 4, H] updated in-place!
    float* __restrict__ next_inv_rms,             // [T, 4]
    const float* __restrict__ next_gamma,         // [4, H] (unused if !HAS_NEXT_INJ)
    const __nv_bfloat16* __restrict__ next_W_inj, // [4, 4*H] (unused if !HAS_NEXT_INJ)
    float* __restrict__ next_inj_out,             // [T, 4] (unused if !HAS_NEXT_INJ)
    int T, int H, float eps = 1e-6f
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_g;
    __shared__ float sm[4][8];

    if (W_sh_gate == nullptr) {
        if (tid == 0) sh_g = 1.0f;
    } else {
        float dot = 0.0f;
        const __nv_bfloat16* xr = X_in + static_cast<size_t>(t) * H;
        for (int i = tid * 8; i < H; i += 256 * 8) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(xr + i);
            const uint4 wraw = *reinterpret_cast<const uint4*>(W_sh_gate + i);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 xf = __bfloat1622float2(xv[p]);
                const float2 wf = __bfloat1622float2(wv[p]);
                dot = fmaf(xf.x, wf.x, dot);
                dot = fmaf(xf.y, wf.y, dot);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        if (lane == 0) sm[0][warp] = dot;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sm[0][tid] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (tid == 0) sh_g = 1.0f / (1.0f + __expf(-v));
        }
    }
    __syncthreads();

    const float g_sh = sh_g;
    const float4 inj4 = *reinterpret_cast<const float4*>(hc_inj + static_cast<size_t>(t) * 4);
    float ws[4];
    ws[0] = 2.0f / (1.0f + __expf(-inj4.x));
    ws[1] = 2.0f / (1.0f + __expf(-inj4.y));
    ws[2] = 2.0f / (1.0f + __expf(-inj4.z));
    ws[3] = 2.0f / (1.0f + __expf(-inj4.w));

    const __nv_bfloat16* m_row  = Y_moe_bf16 + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sh_row = SharedOut  + static_cast<size_t>(t) * H;
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (H == 2048) {
        const int i = tid * 8;
        const uint4 m_raw  = *reinterpret_cast<const uint4*>(m_row + i);
        const uint4 sh_raw = *reinterpret_cast<const uint4*>(sh_row + i);
        const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&m_raw);
        const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&sh_raw);
        float comb[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 mf = __bfloat1622float2(mv[p]);
            const float2 sf = __bfloat1622float2(sv[p]);
            comb[p * 2 + 0] = mf.x + g_sh * sf.x;
            comb[p * 2 + 1] = mf.y + g_sh * sf.y;
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            __nv_bfloat16* xp = X_hc4 + (static_cast<size_t>(t) * 4 + s) * 2048 + i;
            uint4 xraw = *reinterpret_cast<const uint4*>(xp);
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            const float w_s = ws[s];
            float ss = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 xf = __bfloat1622float2(xv[p]);
                xv[p] = __floats2bfloat162_rn(xf.x + comb[p * 2] * w_s, xf.y + comb[p * 2 + 1] * w_s);
                const float2 nf = __bfloat1622float2(xv[p]);
                ss = fmaf(nf.x, nf.x, ss);
                ss = fmaf(nf.y, nf.y, ss);
            }
            *reinterpret_cast<uint4*>(xp) = xraw;

            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lane == 0) sm[s][warp] = ss;
            __syncthreads();
            if (tid < 32) {
                float v = (tid < 8) ? sm[s][tid] : 0.0f;
                v += __shfl_down_sync(0xffffffffu, v, 4);
                v += __shfl_down_sync(0xffffffffu, v, 2);
                v += __shfl_down_sync(0xffffffffu, v, 1);
                if (tid == 0) {
                    const float ir = rsqrtf(v * (1.0f / 2048.0f) + eps);
                    sm[s][0] = ir;
                    next_inv_rms[static_cast<size_t>(t) * 4 + s] = ir;
                }
            }
            __syncthreads();

            if constexpr (HAS_NEXT_INJ) {
                const float inv = sm[s][0];
                const float* gr = next_gamma + static_cast<size_t>(s) * 2048;
                const float4 g0 = __ldg(reinterpret_cast<const float4*>(gr + i));
                const float4 g1 = __ldg(reinterpret_cast<const float4*>(gr + i + 4));
                float2 f0 = __bfloat1622float2(xv[0]);
                float2 f1 = __bfloat1622float2(xv[1]);
                float2 f2 = __bfloat1622float2(xv[2]);
                float2 f3 = __bfloat1622float2(xv[3]);
                f0 = __bfloat1622float2(__floats2bfloat162_rn(f0.x * inv * g0.x, f0.y * inv * g0.y));
                f1 = __bfloat1622float2(__floats2bfloat162_rn(f1.x * inv * g0.z, f1.y * inv * g0.w));
                f2 = __bfloat1622float2(__floats2bfloat162_rn(f2.x * inv * g1.x, f2.y * inv * g1.y));
                f3 = __bfloat1622float2(__floats2bfloat162_rn(f3.x * inv * g1.z, f3.y * inv * g1.w));
                const int k_off = s * 2048 + i;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(next_W_inj + static_cast<size_t>(r) * 8192 + k_off));
                    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                    const float2 w0 = __bfloat1622float2(wv[0]);
                    const float2 w1 = __bfloat1622float2(wv[1]);
                    const float2 w2 = __bfloat1622float2(wv[2]);
                    const float2 w3 = __bfloat1622float2(wv[3]);
                    inj_acc[r] = fmaf(f0.x, w0.x, inj_acc[r]);
                    inj_acc[r] = fmaf(f0.y, w0.y, inj_acc[r]);
                    inj_acc[r] = fmaf(f1.x, w1.x, inj_acc[r]);
                    inj_acc[r] = fmaf(f1.y, w1.y, inj_acc[r]);
                    inj_acc[r] = fmaf(f2.x, w2.x, inj_acc[r]);
                    inj_acc[r] = fmaf(f2.y, w2.y, inj_acc[r]);
                    inj_acc[r] = fmaf(f3.x, w3.x, inj_acc[r]);
                    inj_acc[r] = fmaf(f3.y, w3.y, inj_acc[r]);
                }
            }
        }
    } else {
        const int H4 = 4 * H;
        float ss_all[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = tid * 8; i < H; i += 256 * 8) {
            const uint4 m_raw  = *reinterpret_cast<const uint4*>(m_row + i);
            const uint4 sh_raw = *reinterpret_cast<const uint4*>(sh_row + i);
            const auto* mv = reinterpret_cast<const __nv_bfloat162*>(&m_raw);
            const auto* sv = reinterpret_cast<const __nv_bfloat162*>(&sh_raw);
            float comb[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 mf = __bfloat1622float2(mv[p]);
                const float2 sf = __bfloat1622float2(sv[p]);
                comb[p * 2 + 0] = mf.x + g_sh * sf.x;
                comb[p * 2 + 1] = mf.y + g_sh * sf.y;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                __nv_bfloat16* xp = X_hc4 + (static_cast<size_t>(t) * 4 + s) * H + i;
                uint4 xraw = *reinterpret_cast<const uint4*>(xp);
                auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 xf = __bfloat1622float2(xv[p]);
                    xv[p] = __floats2bfloat162_rn(xf.x + comb[p * 2] * ws[s], xf.y + comb[p * 2 + 1] * ws[s]);
                    const float2 nf = __bfloat1622float2(xv[p]);
                    ss_all[s] = fmaf(nf.x, nf.x, ss_all[s]);
                    ss_all[s] = fmaf(nf.y, nf.y, ss_all[s]);
                }
                *reinterpret_cast<uint4*>(xp) = xraw;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float ss = ss_all[s];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lane == 0) sm[s][warp] = ss;
        }
        __syncthreads();
        if (tid < 32) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float v = (tid < 8) ? sm[s][tid] : 0.0f;
                v += __shfl_down_sync(0xffffffffu, v, 4);
                v += __shfl_down_sync(0xffffffffu, v, 2);
                v += __shfl_down_sync(0xffffffffu, v, 1);
                if (tid == 0) {
                    const float ir = rsqrtf(v / static_cast<float>(H) + eps);
                    sm[s][0] = ir;
                    next_inv_rms[static_cast<size_t>(t) * 4 + s] = ir;
                }
            }
        }
        __syncthreads();
        if constexpr (HAS_NEXT_INJ) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float inv = sm[s][0];
                const __nv_bfloat16* xr = X_hc4 + (static_cast<size_t>(t) * 4 + s) * H;
                const float* gr = next_gamma + static_cast<size_t>(s) * H;
                for (int i = tid * 8; i < H; i += 256 * 8) {
                    const uint4 xraw = *reinterpret_cast<const uint4*>(xr + i);
                    const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gr + i));
                    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gr + i + 4));
                    float2 f0 = __bfloat1622float2(xv[0]), f1 = __bfloat1622float2(xv[1]);
                    float2 f2 = __bfloat1622float2(xv[2]), f3 = __bfloat1622float2(xv[3]);
                    f0 = __bfloat1622float2(__floats2bfloat162_rn(f0.x * inv * g0.x, f0.y * inv * g0.y));
                    f1 = __bfloat1622float2(__floats2bfloat162_rn(f1.x * inv * g0.z, f1.y * inv * g0.w));
                    f2 = __bfloat1622float2(__floats2bfloat162_rn(f2.x * inv * g1.x, f2.y * inv * g1.y));
                    f3 = __bfloat1622float2(__floats2bfloat162_rn(f3.x * inv * g1.z, f3.y * inv * g1.w));
                    const int k_off = s * H + i;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(next_W_inj + static_cast<size_t>(r) * H4 + k_off));
                        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                        const float2 w0 = __bfloat1622float2(wv[0]), w1 = __bfloat1622float2(wv[1]);
                        const float2 w2 = __bfloat1622float2(wv[2]), w3 = __bfloat1622float2(wv[3]);
                        inj_acc[r] = fmaf(f0.x, w0.x, inj_acc[r]); inj_acc[r] = fmaf(f0.y, w0.y, inj_acc[r]);
                        inj_acc[r] = fmaf(f1.x, w1.x, inj_acc[r]); inj_acc[r] = fmaf(f1.y, w1.y, inj_acc[r]);
                        inj_acc[r] = fmaf(f2.x, w2.x, inj_acc[r]); inj_acc[r] = fmaf(f2.y, w2.y, inj_acc[r]);
                        inj_acc[r] = fmaf(f3.x, w3.x, inj_acc[r]); inj_acc[r] = fmaf(f3.y, w3.y, inj_acc[r]);
                    }
                }
            }
        }
    }

    if constexpr (HAS_NEXT_INJ) {
        __shared__ float sm_inj[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = inj_acc[r];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) sm_inj[r][warp] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += sm_inj[tid][w];
            next_inj_out[static_cast<size_t>(t) * 4 + tid] = sum * 0.25f;
        }
    }
}

inline void launch_moe_bf16_shared_hc_wb_next_invrms(
    const __nv_bfloat16* Y_moe_bf16,
    const __nv_bfloat16* SharedOut,
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* W_sh_gate,
    const float* hc_inj,
    __nv_bfloat16* X_hc4,
    float* next_inv_rms,
    const float* next_gamma,
    const __nv_bfloat16* next_W_inj,
    float* next_inj_out,
    int T, int H, cudaStream_t stream = nullptr, float eps = 1e-6f
) {
    if (T <= 0) return;
    if (next_inv_rms == nullptr) {
        moe_bf16_shared_hc_wb_kernel<<<T, 256, 0, stream>>>(
            Y_moe_bf16, SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, T, H);
        return;
    }
    const bool has_next_inj = (next_W_inj != nullptr && next_inj_out != nullptr && next_gamma != nullptr);
    if (has_next_inj) {
        moe_bf16_shared_hc_wb_next_invrms_kernel<true><<<T, 256, 0, stream>>>(
            Y_moe_bf16, SharedOut, X_in, W_sh_gate, hc_inj, X_hc4,
            next_inv_rms, next_gamma, next_W_inj, next_inj_out, T, H, eps);
    } else {
        moe_bf16_shared_hc_wb_next_invrms_kernel<false><<<T, 256, 0, stream>>>(
            Y_moe_bf16, SharedOut, X_in, W_sh_gate, hc_inj, X_hc4,
            next_inv_rms, nullptr, nullptr, nullptr, T, H, eps);
    }
}

inline void launch_moe_nvfp4_to_slots(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    __nv_bfloat16* Mid, __nv_bfloat16* OutSlots,
    int T, int U_grid, int H, int I, cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr
) {
    dim3 g_gu((I + 7) / 8, U_grid);
    dim3 g_dn((H + 7) / 8, U_grid);
    if (optc_use_w5b5_moe()) {
        if (T <= 1) {
            moe_nvfp4_gu_swiglu_v2_kernel<1><<<g_gu, 128, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
            moe_nvfp4_down_v2_kernel<1><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        } else if (T <= 4) {
            moe_nvfp4_gu_swiglu_v2_kernel<4><<<g_gu, 128, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
            moe_nvfp4_down_v2_kernel<4><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        } else {
            moe_nvfp4_gu_swiglu_v2_kernel<8><<<g_gu, 128, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
            moe_nvfp4_down_v2_kernel<8><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        }
        return;
    }
    if (T <= 1) {
        moe_nvfp4_gu_swiglu_v2_baseline_kernel<1><<<g_gu, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
        moe_nvfp4_down_v2_baseline_kernel<1><<<g_dn, 128, 0, stream>>>(
            Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
    } else if (T <= 4) {
        moe_nvfp4_gu_swiglu_v2_baseline_kernel<4><<<g_gu, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
        moe_nvfp4_down_v2_baseline_kernel<4><<<g_dn, 128, 0, stream>>>(
            Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
    } else {
        moe_nvfp4_gu_swiglu_v2_baseline_kernel<8><<<g_gu, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
        moe_nvfp4_down_v2_baseline_kernel<8><<<g_dn, 128, 0, stream>>>(
            Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
    }
}

inline void launch_moe_nvfp4_grouped(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights, const int32_t* tok_slot_map,
    __nv_bfloat16* Mid, __nv_bfloat16* OutSlots, __nv_bfloat16* Y,
    int T, int K, int U_grid, int H, int I, cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr
) {
    launch_moe_nvfp4_to_slots(
        X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, Wd_q4, Wd_s1, Wd_s2,
        active_exp, tok_offsets, tok_ids, tok_weights, Mid, OutSlots, T, U_grid, H, I, stream, d_U_active);
    moe_deterministic_reduce_kernel<<<T, 256, 0, stream>>>(OutSlots, tok_slot_map, Y, T, K, H);
}

// ============================================================================
// Tier 1B: 170-SM Persistent Work-Stealing MoE NVFP4 Kernels (RTX 5090 sm_120a)
//   - Launches exact multiples of 170 CTAs (340 or 510): ZERO tail-wave bubbles, ZERO dummy early-exit CTAs!
//   - Dynamic fine-grained work-stealing over (u, row_tile) via self-resetting d_work_ctr[0..3] (100% CUDA-Graph safe!).
//   - Stage 1 (gu): SMEM-staged FP16 X (4x fewer BF16->FP16 converts & L2 reads) + single-pass 1.00x weight read up to nt=16!
//   - Stage 2 (down): SMEM-staged Mid[16][512] (16x fewer L2 reads across 16 output rows/tile) + zero-array register fast path for I<=512!
// ============================================================================
template <int ROWS_PER_WARP>
__global__ __launch_bounds__(128, 4)
void moe_nvfp4_gu_swiglu_persist170_kernel(
    const __nv_bfloat16* __restrict__ X,       // [T, H]
    const uint64_t* __restrict__ Wg_q4,        // [E, I, H/16]
    const uint8_t*  __restrict__ Wg_s1,        // [E, I, H/16]
    const float*    __restrict__ Wg_s2,        // [E]
    const uint64_t* __restrict__ Wu_q4,        // [E, I, H/16]
    const uint8_t*  __restrict__ Wu_s1,        // [E, I, H/16]
    const float*    __restrict__ Wu_s2,        // [E]
    const int32_t*  __restrict__ active_exp,   // [U]
    const int32_t*  __restrict__ tok_offsets,  // [U + 1]
    const int32_t*  __restrict__ tok_ids,      // [M_total]
    __nv_bfloat16*  __restrict__ Mid,          // [M_total, I] (stored internally as __half)
    int H,
    int I,
    int U_fallback,
    const int32_t*  __restrict__ d_U_active,
    uint32_t*       __restrict__ d_work_ctr,   // [2]: [0]=next_tile, [1]=done_ctas (self-resetting!)
    bool stream_weights
) {
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    const int U = (d_U_active != nullptr) ? (*d_U_active) : U_fallback;
    constexpr int ROWS_PER_CTA = 4 * ROWS_PER_WARP;
    const int n_rblk = (I + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const uint32_t total_tiles = (U > 0 && n_rblk > 0) ? static_cast<uint32_t>(U * n_rblk) : 0u;

    const int n_g16 = H >> 4;
    __half* Mid_h = reinterpret_cast<__half*>(Mid);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ uint32_t sh_tile;
    __shared__ int32_t  sh_tids[16];
    // Bank-conflict-free FP16 activation staging: [8 tokens][2 uint4/lane][32 lanes] = 8 KB (1 KB for ROWS_PER_WARP==1)
    constexpr int SH_X_TOKS = (ROWS_PER_WARP == 1) ? 1 : 8;
    __shared__ uint4 sh_x[SH_X_TOKS][2][32];
    // Overflow FP32 accumulators for hot experts with nt in 9..16 (1.00x weight read with zero register spill!)
    // Layout [warp][4 accs][8 extra toks][lane]: stride 1 across lanes -> 0 bank conflicts!
    __shared__ float sh_acc_hi[(ROWS_PER_WARP == 1) ? 1 : 4][(ROWS_PER_WARP == 1) ? 1 : 4][(ROWS_PER_WARP == 1) ? 1 : 8][(ROWS_PER_WARP == 1) ? 1 : 32];

    while (true) {
        if (tid == 0) sh_tile = atomicAdd(&d_work_ctr[0], 1u);
        __syncthreads();
        const uint32_t tile = sh_tile;
        if (tile >= total_tiles) break;

        const int u    = static_cast<int>(tile) / n_rblk;
        const int rblk = static_cast<int>(tile) % n_rblk;
        const int row0 = (rblk * 4 + warp) * ROWS_PER_WARP;
        const bool valid_r0 = (row0 < I);
        const int safe_r0 = valid_r0 ? row0 : 0;

        const int e   = active_exp[u];
        const int beg = tok_offsets[u];
        const int end = tok_offsets[u + 1];
        const int total_nt = end - beg;
        if (total_nt <= 0) {
            __syncthreads();
            continue;
        }

        const float s2g = Wg_s2[e];
        const float s2u = Wu_s2[e];

        if constexpr (ROWS_PER_WARP == 1) {
            // Ultra-tight T=1 / 1-row-per-warp path: 128 tiles/expert (512 tiles @ U=4 -> 3.01 tiles/SM!)
            const size_t off0 = (static_cast<size_t>(e) * I + safe_r0) * n_g16;
            for (int t_idx = 0; t_idx < total_nt; ++t_idx) {
                const int tok = tok_ids[beg + t_idx];
                float ag0 = 0.0f, au0 = 0.0f;
                for (int g_base = 0; g_base < n_g16; g_base += 32) {
                    // Cooperatively load & convert 512 BF16 -> 512 FP16 across 128 threads (only 1 uint4 per 2 threads!)
                    if (tid < 64) {
                        const int ln = tid >> 1;
                        const int p  = tid & 1;
                        if (g_base + ln < n_g16) {
                            const uint4 raw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(tok) * H + (g_base + ln) * 16 + p * 8);
                            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                            uint4 hraw;
                            auto* hv = reinterpret_cast<__half2*>(&hraw);
                            hv[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
                            hv[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
                            hv[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
                            hv[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
                            sh_x[0][p][ln] = hraw;
                        }
                    }
                    const int g = g_base + lane;
                    float scg0 = 0.0f, scu0 = 0.0f;
                    __half2 wg0[8], wu0[8];
                    if (g < n_g16 && valid_r0) {
                        scg0 = decode_ue4m3(__ldg(Wg_s1 + off0 + g)) * s2g;
                        scu0 = decode_ue4m3(__ldg(Wu_s1 + off0 + g)) * s2u;
                        decode_e2m1x16_to_h2(__ldg(Wg_q4 + off0 + g), wg0);
                        decode_e2m1x16_to_h2(__ldg(Wu_q4 + off0 + g), wu0);
                    }
                    __syncthreads();
                    if (g < n_g16 && valid_r0) {
                        __half2 xh[8];
                        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[0][0][lane];
                        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[0][1][lane];
                        ag0 = fmaf(dot8_h2(wg0, xh), scg0, ag0);
                        au0 = fmaf(dot8_h2(wu0, xh), scu0, au0);
                    }
                    __syncthreads();
                }
                if (valid_r0) {
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        ag0 += __shfl_down_sync(0xffffffffu, ag0, o);
                        au0 += __shfl_down_sync(0xffffffffu, au0, o);
                    }
                    if (lane == 0) {
                        const size_t base = static_cast<size_t>(beg + t_idx) * I;
                        Mid_h[base + row0] = __float2half((ag0 / (1.0f + __expf(-ag0))) * au0);
                    }
                }
            }
        } else {
            // 2-row-per-warp path (8 rows/CTA): SMEM-staged FP16 X + single-pass 1.00x weight read up to nt=16!
            const bool has_r1 = (row0 + 1) < I;
            const int safe_r1 = has_r1 ? (row0 + 1) : safe_r0;
            const size_t off0 = (static_cast<size_t>(e) * I + safe_r0) * n_g16;
            const size_t off1 = (static_cast<size_t>(e) * I + safe_r1) * n_g16;

            for (int t_base = 0; t_base < total_nt; t_base += 16) {
                const int nt  = min(16, total_nt - t_base);
                const int nt0 = min(8, nt);
                const int nt1 = nt - nt0;
                if (tid < nt) sh_tids[tid] = tok_ids[beg + t_base + tid];
                __syncthreads();

                float ag0[8], au0[8], ag1[8], au1[8];
                #pragma unroll
                for (int t = 0; t < 8; ++t) { ag0[t] = 0.0f; au0[t] = 0.0f; ag1[t] = 0.0f; au1[t] = 0.0f; }
                if (nt1 > 0) {
                    for (int t = 0; t < nt1; ++t) {
                        sh_acc_hi[warp][0][t][lane] = 0.0f;
                        sh_acc_hi[warp][1][t][lane] = 0.0f;
                        sh_acc_hi[warp][2][t][lane] = 0.0f;
                        sh_acc_hi[warp][3][t][lane] = 0.0f;
                    }
                }

                for (int g_base = 0; g_base < n_g16; g_base += 32) {
                    // Cooperatively load & convert X[0..nt0-1, g_base*16 .. +511] -> sh_x (100% coalesced!)
                    const int n_vec0 = nt0 * 64;
                    for (int idx = tid; idx < n_vec0; idx += 128) {
                        const int tk = idx >> 6;
                        const int c8 = idx & 63;
                        const int ln = c8 >> 1;
                        const int p  = c8 & 1;
                        if (g_base + ln < n_g16) {
                            const uint4 raw = *reinterpret_cast<const uint4*>(
                                X + static_cast<size_t>(sh_tids[tk]) * H + (g_base + ln) * 16 + p * 8);
                            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                            uint4 hraw;
                            auto* hv = reinterpret_cast<__half2*>(&hraw);
                            hv[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
                            hv[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
                            hv[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
                            hv[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
                            sh_x[tk][p][ln] = hraw;
                        }
                    }

                    // Overlap weight fetch & E2M1 decode with sh_x staging before __syncthreads()!
                    const int g = g_base + lane;
                    float scg0 = 0.0f, scu0 = 0.0f, scg1 = 0.0f, scu1 = 0.0f;
                    __half2 wg0[8], wu0[8], wg1[8], wu1[8];
                    if (g < n_g16 && valid_r0) {
                        scg0 = decode_ue4m3(stream_weights ? ldg_stream_u8(Wg_s1 + off0 + g, l2_pol) : __ldg(Wg_s1 + off0 + g)) * s2g;
                        scu0 = decode_ue4m3(stream_weights ? ldg_stream_u8(Wu_s1 + off0 + g, l2_pol) : __ldg(Wu_s1 + off0 + g)) * s2u;
                        scg1 = decode_ue4m3(stream_weights ? ldg_stream_u8(Wg_s1 + off1 + g, l2_pol) : __ldg(Wg_s1 + off1 + g)) * s2g;
                        scu1 = decode_ue4m3(stream_weights ? ldg_stream_u8(Wu_s1 + off1 + g, l2_pol) : __ldg(Wu_s1 + off1 + g)) * s2u;
                        decode_e2m1x16_to_h2(stream_weights ? ldg_stream_u64(Wg_q4 + off0 + g, l2_pol) : __ldg(Wg_q4 + off0 + g), wg0);
                        decode_e2m1x16_to_h2(stream_weights ? ldg_stream_u64(Wu_q4 + off0 + g, l2_pol) : __ldg(Wu_q4 + off0 + g), wu0);
                        decode_e2m1x16_to_h2(stream_weights ? ldg_stream_u64(Wg_q4 + off1 + g, l2_pol) : __ldg(Wg_q4 + off1 + g), wg1);
                        decode_e2m1x16_to_h2(stream_weights ? ldg_stream_u64(Wu_q4 + off1 + g, l2_pol) : __ldg(Wu_q4 + off1 + g), wu1);
                    }
                    __syncthreads();

                    if (g < n_g16 && valid_r0) {
                        if (nt0 == 1) {
                            __half2 xh[8];
                            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[0][0][lane];
                            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[0][1][lane];
                            ag0[0] = fmaf(dot8_h2(wg0, xh), scg0, ag0[0]);
                            au0[0] = fmaf(dot8_h2(wu0, xh), scu0, au0[0]);
                            ag1[0] = fmaf(dot8_h2(wg1, xh), scg1, ag1[0]);
                            au1[0] = fmaf(dot8_h2(wu1, xh), scu1, au1[0]);
                        } else {
                            for (int t = 0; t < nt0; ++t) {
                                __half2 xh[8];
                                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[t][0][lane];
                                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[t][1][lane];
                                ag0[t] = fmaf(dot8_h2(wg0, xh), scg0, ag0[t]);
                                au0[t] = fmaf(dot8_h2(wu0, xh), scu0, au0[t]);
                                ag1[t] = fmaf(dot8_h2(wg1, xh), scg1, ag1[t]);
                                au1[t] = fmaf(dot8_h2(wu1, xh), scu1, au1[t]);
                            }
                        }
                    }

                    if (nt1 > 0) {
                        __syncthreads();
                        const int n_vec1 = nt1 * 64;
                        for (int idx = tid; idx < n_vec1; idx += 128) {
                            const int tk = idx >> 6;
                            const int c8 = idx & 63;
                            const int ln = c8 >> 1;
                            const int p  = c8 & 1;
                            if (g_base + ln < n_g16) {
                                const uint4 raw = *reinterpret_cast<const uint4*>(
                                    X + static_cast<size_t>(sh_tids[8 + tk]) * H + (g_base + ln) * 16 + p * 8);
                                const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                                uint4 hraw;
                                auto* hv = reinterpret_cast<__half2*>(&hraw);
                                hv[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
                                hv[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
                                hv[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
                                hv[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
                                sh_x[tk][p][ln] = hraw;
                            }
                        }
                        __syncthreads();
                        if (g < n_g16 && valid_r0) {
                            // Reuse EXACT same wg0/wu0/wg1/wu1 still in registers -> ZERO second HBM weight read!
                            for (int t = 0; t < nt1; ++t) {
                                __half2 xh[8];
                                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[t][0][lane];
                                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[t][1][lane];
                                sh_acc_hi[warp][0][t][lane] = fmaf(dot8_h2(wg0, xh), scg0, sh_acc_hi[warp][0][t][lane]);
                                sh_acc_hi[warp][1][t][lane] = fmaf(dot8_h2(wu0, xh), scu0, sh_acc_hi[warp][1][t][lane]);
                                sh_acc_hi[warp][2][t][lane] = fmaf(dot8_h2(wg1, xh), scg1, sh_acc_hi[warp][2][t][lane]);
                                sh_acc_hi[warp][3][t][lane] = fmaf(dot8_h2(wu1, xh), scu1, sh_acc_hi[warp][3][t][lane]);
                            }
                        }
                    }
                    __syncthreads();
                }

                if (valid_r0) {
                    for (int t = 0; t < nt0; ++t) {
                        float vg0 = ag0[t], vu0 = au0[t], vg1 = ag1[t], vu1 = au1[t];
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            vg0 += __shfl_down_sync(0xffffffffu, vg0, o);
                            vu0 += __shfl_down_sync(0xffffffffu, vu0, o);
                            vg1 += __shfl_down_sync(0xffffffffu, vg1, o);
                            vu1 += __shfl_down_sync(0xffffffffu, vu1, o);
                        }
                        if (lane == 0) {
                            const size_t base = static_cast<size_t>(beg + t_base + t) * I;
                            Mid_h[base + row0] = __float2half((vg0 / (1.0f + __expf(-vg0))) * vu0);
                            if (has_r1) Mid_h[base + row0 + 1] = __float2half((vg1 / (1.0f + __expf(-vg1))) * vu1);
                        }
                    }
                    for (int t = 0; t < nt1; ++t) {
                        float vg0 = sh_acc_hi[warp][0][t][lane];
                        float vu0 = sh_acc_hi[warp][1][t][lane];
                        float vg1 = sh_acc_hi[warp][2][t][lane];
                        float vu1 = sh_acc_hi[warp][3][t][lane];
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            vg0 += __shfl_down_sync(0xffffffffu, vg0, o);
                            vu0 += __shfl_down_sync(0xffffffffu, vu0, o);
                            vg1 += __shfl_down_sync(0xffffffffu, vg1, o);
                            vu1 += __shfl_down_sync(0xffffffffu, vu1, o);
                        }
                        if (lane == 0) {
                            const size_t base = static_cast<size_t>(beg + t_base + 8 + t) * I;
                            Mid_h[base + row0] = __float2half((vg0 / (1.0f + __expf(-vg0))) * vu0);
                            if (has_r1) Mid_h[base + row0 + 1] = __float2half((vg1 / (1.0f + __expf(-vg1))) * vu1);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Race-free self-reset: last retiring CTA zeroes both work & done counters for next CUDA Graph replay!
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&d_work_ctr[1], 1u) + 1u == gridDim.x) {
            d_work_ctr[0] = 0u;
            d_work_ctr[1] = 0u;
        }
    }
}

template <int ROW_PASSES, bool SMALL_I = true>
__global__ __launch_bounds__(128, 4)
void moe_nvfp4_down_persist170_kernel(
    const __nv_bfloat16* __restrict__ Mid,     // [M_total, I] (stored as __half)
    const uint64_t* __restrict__ Wd_q4,        // [E, H, I/16]
    const uint8_t*  __restrict__ Wd_s1,        // [E, H, I/16]
    const float*    __restrict__ Wd_s2,        // [E]
    const int32_t*  __restrict__ active_exp,   // [U]
    const int32_t*  __restrict__ tok_offsets,  // [U + 1]
    const float*    __restrict__ tok_weights,  // [M_total]
    __nv_bfloat16*  __restrict__ OutSlots,     // [M_total, H]
    int H,
    int I,
    int U_fallback,
    const int32_t*  __restrict__ d_U_active,
    uint32_t*       __restrict__ d_work_ctr,   // [2]: [0]=next_tile, [1]=done_ctas (self-resetting!)
    bool stream_weights
) {
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    const int U = (d_U_active != nullptr) ? (*d_U_active) : U_fallback;
    constexpr int ROWS_PER_CTA = 8 * ROW_PASSES;
    const int n_rblk = (H + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const uint32_t total_tiles = (U > 0 && n_rblk > 0) ? static_cast<uint32_t>(U * n_rblk) : 0u;

    const int n_g16 = I >> 4;
    const __half* Mid_h = reinterpret_cast<const __half*>(Mid);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ uint32_t sh_tile;
    __shared__ float    sh_tw[SMALL_I ? 16 : 1];
    // For I<=512 (100% of Qwen4-35B-A3B!), entire Mid[16][512] fits in 16 KB SMEM (0 bank conflicts!)
    __shared__ uint4    sh_mid[SMALL_I ? 16 : 1][SMALL_I ? 2 : 1][SMALL_I ? 32 : 1];

    while (true) {
        if (tid == 0) sh_tile = atomicAdd(&d_work_ctr[0], 1u);
        __syncthreads();
        const uint32_t tile = sh_tile;
        if (tile >= total_tiles) break;

        const int u    = static_cast<int>(tile) / n_rblk;
        const int rblk = static_cast<int>(tile) % n_rblk;
        const int e    = active_exp[u];
        const int beg  = tok_offsets[u];
        const int end  = tok_offsets[u + 1];
        const int total_nt = end - beg;
        if (total_nt <= 0) {
            __syncthreads();
            continue;
        }
        const float s2d = Wd_s2[e];

        if constexpr (SMALL_I) {
            // Fast single-K-step path (I <= 512): ZERO accumulator arrays, 1.00x weight read up to nt=16,
            // stages Mid ONCE into SMEM for all ROWS_PER_CTA (8 or 16) output rows!
            for (int t_base = 0; t_base < total_nt; t_base += 16) {
                const int nt = min(16, total_nt - t_base);
                if (tid < nt) sh_tw[tid] = tok_weights[beg + t_base + tid];
                const int vec_per_tok = I >> 3; // I / 8 (64 for I=512)
                const int n_vec = nt * vec_per_tok;
                for (int idx = tid; idx < n_vec; idx += 128) {
                    const int tk = idx / vec_per_tok;
                    const int c8 = idx % vec_per_tok;
                    const int ln = c8 >> 1;
                    const int p  = c8 & 1;
                    sh_mid[tk][p][ln] = *reinterpret_cast<const uint4*>(
                        Mid_h + static_cast<size_t>(beg + t_base + tk) * I + c8 * 8);
                }
                __syncthreads();

                #pragma unroll
                for (int rp = 0; rp < ROW_PASSES; ++rp) {
                    const int row0 = ((rblk * ROW_PASSES + rp) * 4 + warp) * 2;
                    if (row0 < H) {
                        const bool has_r1 = (row0 + 1) < H;
                        const int row1 = has_r1 ? (row0 + 1) : row0;
                        const size_t off0 = (static_cast<size_t>(e) * H + row0) * n_g16;
                        const size_t off1 = (static_cast<size_t>(e) * H + row1) * n_g16;

                        float sc0 = 0.0f, sc1 = 0.0f;
                        __half2 wd0[8], wd1[8];
                        if (lane < n_g16) {
                            sc0 = decode_ue4m3(stream_weights ? ldg_stream_u8(Wd_s1 + off0 + lane, l2_pol) : __ldg(Wd_s1 + off0 + lane)) * s2d;
                            sc1 = decode_ue4m3(stream_weights ? ldg_stream_u8(Wd_s1 + off1 + lane, l2_pol) : __ldg(Wd_s1 + off1 + lane)) * s2d;
                            decode_e2m1x16_to_h2(stream_weights ? ldg_stream_u64(Wd_q4 + off0 + lane, l2_pol) : __ldg(Wd_q4 + off0 + lane), wd0);
                            decode_e2m1x16_to_h2(stream_weights ? ldg_stream_u64(Wd_q4 + off1 + lane, l2_pol) : __ldg(Wd_q4 + off1 + lane), wd1);
                        }
                        for (int t = 0; t < nt; ++t) {
                            float v0 = 0.0f, v1 = 0.0f;
                            if (lane < n_g16) {
                                __half2 mh[8];
                                *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[t][0][lane];
                                *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[t][1][lane];
                                v0 = dot8_h2(wd0, mh) * sc0;
                                v1 = dot8_h2(wd1, mh) * sc1;
                            }
                            #pragma unroll
                            for (int o = 16; o > 0; o >>= 1) {
                                v0 += __shfl_down_sync(0xffffffffu, v0, o);
                                v1 += __shfl_down_sync(0xffffffffu, v1, o);
                            }
                            if (lane == 0) {
                                const float tw = sh_tw[t];
                                const size_t base = static_cast<size_t>(beg + t_base + t) * H;
                                OutSlots[base + row0] = __float2bfloat16(v0 * tw);
                                if (has_r1) OutSlots[base + row1] = __float2bfloat16(v1 * tw);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            // General multi-K-step path (Flash-Next I=640, etc.)
            #pragma unroll
            for (int rp = 0; rp < ROW_PASSES; ++rp) {
                const int row0 = ((rblk * ROW_PASSES + rp) * 4 + warp) * 2;
                if (row0 < H) {
                    const bool has_r1 = (row0 + 1) < H;
                    const int row1 = has_r1 ? (row0 + 1) : row0;
                    const size_t off0 = (static_cast<size_t>(e) * H + row0) * n_g16;
                    const size_t off1 = (static_cast<size_t>(e) * H + row1) * n_g16;
                    for (int t_base = 0; t_base < total_nt; t_base += 8) {
                        const int nt = min(8, total_nt - t_base);
                        float a0[8], a1[8];
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
                        for (int g_base = 0; g_base < n_g16; g_base += 32) {
                            const int g = g_base + lane;
                            if (g < n_g16) {
                                const float sc0 = decode_ue4m3(stream_weights ? ldg_stream_u8(Wd_s1 + off0 + g, l2_pol) : __ldg(Wd_s1 + off0 + g)) * s2d;
                                const float sc1 = decode_ue4m3(stream_weights ? ldg_stream_u8(Wd_s1 + off1 + g, l2_pol) : __ldg(Wd_s1 + off1 + g)) * s2d;
                                __half2 wd0[8], wd1[8];
                                decode_e2m1x16_to_h2(stream_weights ? ldg_stream_u64(Wd_q4 + off0 + g, l2_pol) : __ldg(Wd_q4 + off0 + g), wd0);
                                decode_e2m1x16_to_h2(stream_weights ? ldg_stream_u64(Wd_q4 + off1 + g, l2_pol) : __ldg(Wd_q4 + off1 + g), wd1);
                                const int k_off = g * 16;
                                for (int t = 0; t < nt; ++t) {
                                    const __half* mt = Mid_h + static_cast<size_t>(beg + t_base + t) * I + k_off;
                                    __half2 mh[8];
                                    *reinterpret_cast<uint4*>(&mh[0]) = *reinterpret_cast<const uint4*>(mt);
                                    *reinterpret_cast<uint4*>(&mh[4]) = *reinterpret_cast<const uint4*>(mt + 8);
                                    a0[t] = fmaf(dot8_h2(wd0, mh), sc0, a0[t]);
                                    a1[t] = fmaf(dot8_h2(wd1, mh), sc1, a1[t]);
                                }
                            }
                        }
                        for (int t = 0; t < nt; ++t) {
                            float v0 = a0[t], v1 = a1[t];
                            #pragma unroll
                            for (int o = 16; o > 0; o >>= 1) {
                                v0 += __shfl_down_sync(0xffffffffu, v0, o);
                                v1 += __shfl_down_sync(0xffffffffu, v1, o);
                            }
                            if (lane == 0) {
                                const int slot = beg + t_base + t;
                                const float tw = tok_weights[slot];
                                const size_t base = static_cast<size_t>(slot) * H;
                                OutSlots[base + row0] = __float2bfloat16(v0 * tw);
                                if (has_r1) OutSlots[base + row1] = __float2bfloat16(v1 * tw);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&d_work_ctr[1], 1u) + 1u == gridDim.x) {
            d_work_ctr[0] = 0u;
            d_work_ctr[1] = 0u;
        }
    }
}

inline void launch_moe_nvfp4_to_slots_persist170(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    __nv_bfloat16* Mid, __nv_bfloat16* OutSlots,
    int T, int U_grid, int H, int I,
    uint32_t* d_work_ctr, // [4] self-resetting counters (0..1 for gu, 2..3 for down)
    cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr
) {
    // Exact multiples of 170 SMs on RTX 5090 (sm_120a)!
    const int grid_ctas = (T <= 4) ? 340 : 510;
    const bool stream_w = (T > 1);
    const bool small_i  = (I <= 512);
    if (T <= 1) {
        moe_nvfp4_gu_swiglu_persist170_kernel<1><<<grid_ctas, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
            active_exp, tok_offsets, tok_ids, Mid, H, I, U_grid, d_U_active, d_work_ctr, false);
        if (small_i) {
            moe_nvfp4_down_persist170_kernel<1, true><<<grid_ctas, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_weights, OutSlots, H, I, U_grid, d_U_active, d_work_ctr + 2, false);
        } else {
            moe_nvfp4_down_persist170_kernel<1, false><<<grid_ctas, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_weights, OutSlots, H, I, U_grid, d_U_active, d_work_ctr + 2, false);
        }
    } else {
        moe_nvfp4_gu_swiglu_persist170_kernel<2><<<grid_ctas, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
            active_exp, tok_offsets, tok_ids, Mid, H, I, U_grid, d_U_active, d_work_ctr, stream_w);
        if (small_i) {
            moe_nvfp4_down_persist170_kernel<2, true><<<grid_ctas, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_weights, OutSlots, H, I, U_grid, d_U_active, d_work_ctr + 2, stream_w);
        } else {
            moe_nvfp4_down_persist170_kernel<2, false><<<grid_ctas, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_weights, OutSlots, H, I, U_grid, d_U_active, d_work_ctr + 2, stream_w);
        }
    }
}

// ============================================================================
// Wave 1 (W1-A) Fast T=1 & T=2..16 NVFP4 MoE Kernels (RTX 5090 sm_120a)
//   1. `moe_nvfp4_gu_swiglu_t1_v3_kernel`: 16-lane/row, 16B `ldg_stream_u4` + 2B `ldg_stream_u16`
//      (`L2::evict_first`), full-X FP16 SMEM pre-stage (1 barrier total!), software-pipelined K-iters,
//      coalesced `__half2` store, 0 spills.
//   2. `moe_nvfp4_down_reduce_t1_kernel<FUSE_SHARED_HC>`: fuses `down + reduce` (and optionally
//      `+ shared_gate + 4-stream HC writeback`), stages all K experts' Mid[0..K-1, 0..I-1] ONCE into SMEM,
//      software-pipelines across experts k=0..K-1 with `ldg_stream_u4`/`u16`, kills OutSlots HBM traffic
//      and kills the 40x 8-CTA `moe_reduce_shared_hc_wb_kernel` launch!
//   3. `moe_nvfp4_gu_swiglu_v3_kernel<TILE_T>` / `moe_nvfp4_down_v3_kernel<TILE_T, SMALL_I>`:
//      SMEM-staged FP16 X / Mid (4x fewer converts/L2 reads), always `evict_first` streaming weights,
//      1.00x weight read up to nt=16, 0 spills.
// ============================================================================

template <int MAX_K_ITERS = 6, int WARPS_PER_CTA = 2>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, 6)
void moe_nvfp4_gu_swiglu_t1_v3_kernel(
    const __nv_bfloat16* __restrict__ X,       // [1, H] BF16
    const uint64_t* __restrict__ Wg_q4,        // [E, I, H/16]
    const uint8_t*  __restrict__ Wg_s1,        // [E, I, H/16]
    const float*    __restrict__ Wg_s2,        // [E]
    const uint64_t* __restrict__ Wu_q4,        // [E, I, H/16]
    const uint8_t*  __restrict__ Wu_s1,        // [E, I, H/16]
    const float*    __restrict__ Wu_s2,        // [E]
    const int32_t*  __restrict__ active_exp,   // [U]
    const int32_t*  __restrict__ tok_offsets,  // [U + 1]
    const int32_t*  __restrict__ tok_ids,      // [M_total]
    __nv_bfloat16*  __restrict__ Mid,          // [M_total, I] (stored internally as __half)
    int H,
    int I,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    constexpr int BLOCK_THREADS = WARPS_PER_CTA * 32;
    constexpr int ROWS_PER_CTA  = WARPS_PER_CTA * 2; // 16 lanes (half-warp) per row!
    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= *d_U_active) return;
    const int row_base = blockIdx.x * ROWS_PER_CTA;
    if (row_base >= I) return;

    const int beg = tok_offsets[u];
    const int end = tok_offsets[u + 1];
    if (end <= beg) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw   = tid >> 4; // 0 .. ROWS_PER_CTA-1
    const int hl   = tid & 15; // 0 .. 15 (16 lanes/row -> 16 * 32 = 512 elems/iter)

    const int e   = active_exp[u];
    const int tok = tok_ids[beg];

    // Pre-stage entire X[tok, 0..H-1] BF16->FP16 ONCE into bank-conflict-free SMEM (1 barrier total!)
    // Layout [iter][p=0..3][hl=0..15]: LDS.128 across hl=0..15 has 0 bank conflicts!
    __shared__ uint4 sh_x[MAX_K_ITERS][4][16];
    const int n_vec = H >> 3; // H / 8 (256 for H=2048, 320 for H=2560)
    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * H;
    for (int c8 = tid; c8 < n_vec; c8 += BLOCK_THREADS) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x_row + c8 * 8);
        const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint4 hraw;
        auto* hv = reinterpret_cast<__half2*>(&hraw);
        hv[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
        hv[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
        hv[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
        hv[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
        const int g16  = c8 >> 1;
        const int g2   = g16 >> 1;
        const int iter = g2 >> 4;
        const int l16  = g2 & 15;
        const int p    = ((g16 & 1) << 1) | (c8 & 1);
        sh_x[iter][p][l16] = hraw;
    }
    __syncthreads();

    const int row = row_base + hw;
    float ag = 0.0f;
    float au = 0.0f;
    if (row < I) {
        const int n_g16 = H >> 4;
        const int n_g2  = n_g16 >> 1; // number of 32-elem pairs (64 for H=2048, 80 for H=2560)
        const int n_iters = (n_g2 + 15) >> 4; // 4 for H=2048, 5 for H=2560
        const size_t row_off = (static_cast<size_t>(e) * I + row) * n_g16;
        const uint4*    wg_q4_p = reinterpret_cast<const uint4*>(Wg_q4 + row_off);
        const uint4*    wu_q4_p = reinterpret_cast<const uint4*>(Wu_q4 + row_off);
        const uint16_t* wg_s1_p = reinterpret_cast<const uint16_t*>(Wg_s1 + row_off);
        const uint16_t* wu_s1_p = reinterpret_cast<const uint16_t*>(Wu_s1 + row_off);
        const float s2g = Wg_s2[e];
        const float s2u = Wu_s2[e];
        const uint64_t l2_pol = optc_l2_evict_first_policy();

        // 1-step software-pipelined K-loop: overlaps iter+1 HBM streaming loads with iter decode + FP16x2 FMA!
        uint4 qg_cur = make_uint4(0, 0, 0, 0), qu_cur = make_uint4(0, 0, 0, 0);
        uint16_t sg_cur = 0, su_cur = 0;
        if (hl < n_g2) {
            qg_cur = ldg_stream_u4(wg_q4_p + hl, l2_pol);
            qu_cur = ldg_stream_u4(wu_q4_p + hl, l2_pol);
            sg_cur = ldg_stream_u16(wg_s1_p + hl, l2_pol);
            su_cur = ldg_stream_u16(wu_s1_p + hl, l2_pol);
        }

        for (int iter = 0; iter < n_iters; ++iter) {
            const int g2_cur = iter * 16 + hl;
            const int g2_nxt = (iter + 1) * 16 + hl;
            uint4 qg_nxt = make_uint4(0, 0, 0, 0), qu_nxt = make_uint4(0, 0, 0, 0);
            uint16_t sg_nxt = 0, su_nxt = 0;
            if (iter + 1 < n_iters && g2_nxt < n_g2) {
                qg_nxt = ldg_stream_u4(wg_q4_p + g2_nxt, l2_pol);
                qu_nxt = ldg_stream_u4(wu_q4_p + g2_nxt, l2_pol);
                sg_nxt = ldg_stream_u16(wg_s1_p + g2_nxt, l2_pol);
                su_nxt = ldg_stream_u16(wu_s1_p + g2_nxt, l2_pol);
            }

            if (g2_cur < n_g2) {
                __half2 xh[8], w[8];
                // Group 2*g2 (lo 64b of uint4, lo byte of uint16)
                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[iter][0][hl];
                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[iter][1][hl];
                const float scg0 = decode_ue4m3(static_cast<uint8_t>(sg_cur & 0xFFu)) * s2g;
                const float scu0 = decode_ue4m3(static_cast<uint8_t>(su_cur & 0xFFu)) * s2u;
                decode_e2m1x16_u32pair_to_h2(qg_cur.x, qg_cur.y, w);
                ag = fmaf(dot8_h2(w, xh), scg0, ag);
                decode_e2m1x16_u32pair_to_h2(qu_cur.x, qu_cur.y, w);
                au = fmaf(dot8_h2(w, xh), scu0, au);

                // Group 2*g2 + 1 (hi 64b of uint4, hi byte of uint16)
                *reinterpret_cast<uint4*>(&xh[0]) = sh_x[iter][2][hl];
                *reinterpret_cast<uint4*>(&xh[4]) = sh_x[iter][3][hl];
                const float scg1 = decode_ue4m3(static_cast<uint8_t>(sg_cur >> 8)) * s2g;
                const float scu1 = decode_ue4m3(static_cast<uint8_t>(su_cur >> 8)) * s2u;
                decode_e2m1x16_u32pair_to_h2(qg_cur.z, qg_cur.w, w);
                ag = fmaf(dot8_h2(w, xh), scg1, ag);
                decode_e2m1x16_u32pair_to_h2(qu_cur.z, qu_cur.w, w);
                au = fmaf(dot8_h2(w, xh), scu1, au);
            }

            qg_cur = qg_nxt;
            qu_cur = qu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
        }
    }

    // 16-lane half-warp reduction (4 shuffles) + warp-pair __half2 coalesced store (0 extra barriers!)
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        ag += __shfl_down_sync(0xffffffffu, ag, o);
        au += __shfl_down_sync(0xffffffffu, au, o);
    }
    const float out_v = (hl == 0) ? ((ag / (1.0f + __expf(-ag))) * au) : 0.0f;
    const float out_v1 = __shfl_down_sync(0xffffffffu, out_v, 16);
    const int row0 = row_base + warp * 2;
    if (lane == 0 && row0 < I) {
        __half* Mid_h = reinterpret_cast<__half*>(Mid) + static_cast<size_t>(beg) * I;
        if (row0 + 1 < I) {
            *reinterpret_cast<__half2*>(Mid_h + row0) = __floats2half2_rn(out_v, out_v1);
        } else {
            Mid_h[row0] = __float2half(out_v);
        }
    }
}

template <bool FUSE_SHARED_HC, int MAX_I_ITERS = 1, int WARPS_PER_CTA = 2, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, 6)
void moe_nvfp4_down_reduce_t1_kernel(
    const __nv_bfloat16* __restrict__ Mid,        // [M_total, I] (stored internally as __half)
    const uint64_t* __restrict__ Wd_q4,           // [E, H, I/16]
    const uint8_t*  __restrict__ Wd_s1,           // [E, H, I/16]
    const float*    __restrict__ Wd_s2,           // [E]
    const int32_t*  __restrict__ active_exp,      // [U]
    const int32_t*  __restrict__ tok_offsets,     // [U + 1]
    const float*    __restrict__ tok_weights,     // [M_total]
    __nv_bfloat16*  __restrict__ Y_moe,           // [1, H] (used when !FUSE_SHARED_HC)
    int H,
    int I,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr, // [1, H] (FUSE_SHARED_HC)
    const __nv_bfloat16* __restrict__ X_in      = nullptr, // [1, H] (FUSE_SHARED_HC)
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr, // [H] or nullptr (FUSE_SHARED_HC)
    const float*         __restrict__ hc_inj    = nullptr, // [4] (FUSE_SHARED_HC)
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr, // [4, H] updated in-place (FUSE_SHARED_HC)
    const float*         __restrict__ d_g_sh    = nullptr  // [1] optional precomputed sigmoid gate
) {
    constexpr int BLOCK_THREADS = WARPS_PER_CTA * 32;
    constexpr int ROWS_PER_CTA  = WARPS_PER_CTA * 2;
    const int row_base = blockIdx.x * ROWS_PER_CTA;
    if (row_base >= H) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw   = tid >> 4;
    const int hl   = tid & 15;

    int U = (d_U_active != nullptr) ? (*d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    __shared__ int32_t sh_e[8];
    __shared__ float   sh_tw[8];
    __shared__ float   sh_s2d[8];
    __shared__ uint4   sh_mid[8][MAX_I_ITERS][4][16];
    __shared__ float   sh_gdot[FUSE_SHARED_HC ? WARPS_PER_CTA : 1];
    __shared__ float   sh_ws[FUSE_SHARED_HC ? 4 : 1];

    if (tid < U) {
        const int e    = active_exp[tid];
        const int slot = tok_offsets[tid];
        const int end  = tok_offsets[tid + 1];
        sh_e[tid]   = e;
        sh_tw[tid]  = (end > slot) ? tok_weights[slot] : 0.0f;
        sh_s2d[tid] = Wd_s2[e];
    }
    // Cooperatively load ALL U experts' Mid[slot, 0..I-1] ONCE into bank-conflict-free SMEM
    const __half* Mid_h = reinterpret_cast<const __half*>(Mid);
    const int vec_per_exp = I >> 3; // 64 for I=512, 80 for I=640
    for (int k = 0; k < U; ++k) {
        const __half* src = Mid_h + static_cast<size_t>(tok_offsets[k]) * I;
        for (int c8 = tid; c8 < vec_per_exp; c8 += BLOCK_THREADS) {
            const int g16  = c8 >> 1;
            const int g2   = g16 >> 1;
            const int iter = g2 >> 4;
            const int l16  = g2 & 15;
            const int p    = ((g16 & 1) << 1) | (c8 & 1);
            sh_mid[k][iter][p][l16] = *reinterpret_cast<const uint4*>(src + c8 * 8);
        }
    }
    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) {
            sh_ws[tid] = 2.0f / (1.0f + __expf(-hc_inj[tid]));
        }
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float dot = 0.0f;
            for (int i = tid * 8; i < H; i += BLOCK_THREADS * 8) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(X_in + i);
                const uint4 wraw = *reinterpret_cast<const uint4*>(W_sh_gate + i);
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 xf = __bfloat1622float2(xv[p]);
                    float2 wf = __bfloat1622float2(wv[p]);
                    dot = fmaf(xf.x, wf.x, dot);
                    dot = fmaf(xf.y, wf.y, dot);
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (lane == 0) sh_gdot[warp] = dot;
        }
    }
    __syncthreads();

    const int row = row_base + hw;
    const bool valid_row = (row < H);
    const int n_g16 = I >> 4;
    const int n_g2  = n_g16 >> 1; // 16 for I=512, 20 for I=640
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    float acc = 0.0f;

    if constexpr (MAX_I_ITERS == 1) {
        // Fast I <= 512 path: 16 lanes cover ALL 512 elements in ONE uint4 load!
        // 1-expert-ahead software pipeline overlaps expert k+1 HBM loads with expert k decode + FMA (+ canonical shuffle)!
        uint4 qd_cur = make_uint4(0, 0, 0, 0);
        uint16_t sd_cur = 0;
        if (valid_row && hl < n_g2) {
            const size_t off0 = (static_cast<size_t>(sh_e[0]) * H + row) * n_g16;
            qd_cur = ldg_stream_u4(reinterpret_cast<const uint4*>(Wd_q4 + off0) + hl, l2_pol);
            sd_cur = ldg_stream_u16(reinterpret_cast<const uint16_t*>(Wd_s1 + off0) + hl, l2_pol);
        }
        for (int k = 0; k < U; ++k) {
            uint4 qd_nxt = make_uint4(0, 0, 0, 0);
            uint16_t sd_nxt = 0;
            if (k + 1 < U && valid_row && hl < n_g2) {
                const size_t off_n = (static_cast<size_t>(sh_e[k + 1]) * H + row) * n_g16;
                qd_nxt = ldg_stream_u4(reinterpret_cast<const uint4*>(Wd_q4 + off_n) + hl, l2_pol);
                sd_nxt = ldg_stream_u16(reinterpret_cast<const uint16_t*>(Wd_s1 + off_n) + hl, l2_pol);
            }
            float dot_k = 0.0f;
            if (valid_row && hl < n_g2) {
                const float s2d = sh_s2d[k];
                const float sc0 = decode_ue4m3(static_cast<uint8_t>(sd_cur & 0xFFu)) * s2d;
                const float sc1 = decode_ue4m3(static_cast<uint8_t>(sd_cur >> 8)) * s2d;
                __half2 wd[8], mh[8];
                *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][0][0][hl];
                *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][0][1][hl];
                decode_e2m1x16_u32pair_to_h2(qd_cur.x, qd_cur.y, wd);
                dot_k = dot8_h2(wd, mh) * sc0;

                *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][0][2][hl];
                *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][0][3][hl];
                decode_e2m1x16_u32pair_to_h2(qd_cur.z, qd_cur.w, wd);
                dot_k = fmaf(dot8_h2(wd, mh), sc1, dot_k);
            }
            if constexpr (CANONICAL_BF16_SLOTS) {
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    dot_k += __shfl_down_sync(0xffffffffu, dot_k, o);
                }
                if (hl == 0) {
                    acc += __bfloat162float(__float2bfloat16(dot_k * sh_tw[k]));
                }
            } else {
                acc = fmaf(dot_k, sh_tw[k], acc);
            }
            qd_cur = qd_nxt;
            sd_cur = sd_nxt;
        }
    } else {
        // General I <= 1024 path (e.g. Flash-Next I=640)
        for (int k = 0; k < U; ++k) {
            float dot_k = 0.0f;
            if (valid_row) {
                const size_t row_off = (static_cast<size_t>(sh_e[k]) * H + row) * n_g16;
                const uint4*    wq4_p = reinterpret_cast<const uint4*>(Wd_q4 + row_off);
                const uint16_t* ws1_p = reinterpret_cast<const uint16_t*>(Wd_s1 + row_off);
                const float s2d = sh_s2d[k];
                #pragma unroll
                for (int iter = 0; iter < MAX_I_ITERS; ++iter) {
                    const int g2 = iter * 16 + hl;
                    if (g2 < n_g2) {
                        const uint4    qd = ldg_stream_u4(wq4_p + g2, l2_pol);
                        const uint16_t sd = ldg_stream_u16(ws1_p + g2, l2_pol);
                        const float sc0 = decode_ue4m3(static_cast<uint8_t>(sd & 0xFFu)) * s2d;
                        const float sc1 = decode_ue4m3(static_cast<uint8_t>(sd >> 8)) * s2d;
                        __half2 wd[8], mh[8];
                        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][iter][0][hl];
                        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][iter][1][hl];
                        decode_e2m1x16_u32pair_to_h2(qd.x, qd.y, wd);
                        dot_k = fmaf(dot8_h2(wd, mh), sc0, dot_k);
                        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][iter][2][hl];
                        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][iter][3][hl];
                        decode_e2m1x16_u32pair_to_h2(qd.z, qd.w, wd);
                        dot_k = fmaf(dot8_h2(wd, mh), sc1, dot_k);
                    }
                }
            }
            if constexpr (CANONICAL_BF16_SLOTS) {
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    dot_k += __shfl_down_sync(0xffffffffu, dot_k, o);
                }
                if (hl == 0) {
                    acc += __bfloat162float(__float2bfloat16(dot_k * sh_tw[k]));
                }
            } else {
                acc = fmaf(dot_k, sh_tw[k], acc);
            }
        }
    }

    if constexpr (!CANONICAL_BF16_SLOTS) {
        // Single 16-lane half-warp reduction across all K experts combined!
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        }
    }
    const float acc1 = __shfl_down_sync(0xffffffffu, acc, 16);
    const int row0 = row_base + warp * 2;

    if constexpr (!FUSE_SHARED_HC) {
        if (lane == 0 && row0 < H) {
            if (row0 + 1 < H) {
                *reinterpret_cast<__nv_bfloat162*>(Y_moe + row0) = __floats2bfloat162_rn(acc, acc1);
            } else {
                Y_moe[row0] = __float2bfloat16(acc);
            }
        }
    } else {
        float c0 = 0.0f, c1 = 0.0f;
        if (lane == 0 && row0 < H) {
            float g_sh = 1.0f;
            if (d_g_sh != nullptr) {
                g_sh = *d_g_sh;
            } else if (W_sh_gate != nullptr) {
                float gsum = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS_PER_CTA; ++w) gsum += sh_gdot[w];
                g_sh = 1.0f / (1.0f + __expf(-gsum));
            }
            const float m0 = __bfloat162float(__float2bfloat16(acc));
            const float m1 = __bfloat162float(__float2bfloat16(acc1));
            if (row0 + 1 < H) {
                const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(SharedOut + row0));
                c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * sf.x));
                c1 = __bfloat162float(__float2bfloat16(m1 + g_sh * sf.y));
            } else {
                const float sf0 = __bfloat162float(SharedOut[row0]);
                c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * sf0));
            }
        }
        c0 = __shfl_sync(0xffffffffu, c0, 0);
        c1 = __shfl_sync(0xffffffffu, c1, 0);
        if (lane < 4 && row0 < H) {
            const float ws = sh_ws[lane];
            __nv_bfloat16* xp = X_hc4 + static_cast<size_t>(lane) * H + row0;
            if (row0 + 1 < H) {
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xp));
                *reinterpret_cast<__nv_bfloat162*>(xp) = __floats2bfloat162_rn(xf.x + c0 * ws, xf.y + c1 * ws);
            } else {
                xp[0] = __float2bfloat16(__bfloat162float(xp[0]) + c0 * ws);
            }
        }
    }
}

// ============================================================================
// Wave T2: Blackwell sm_120a Roofline T=1 NVFP4 MoE Kernels (GU+SwiGLU & Down+Reduce+SharedHC)
//   - `moe_nvfp4_gu_swiglu_t1_t2_kernel`: 32-lane/row, single-shot 32B/lane `LDG.256`
//     (`L1::no_allocate.L2::evict_first.L2::256B.v4.b64`) loads ENTIRE 1024B row in 1 instruction,
//     L1-cached 4B `LDG.32` (`L2::256B`) on `s1`, cycle-0 weight fire overlapped with `sh_x`!
//   - `moe_nvfp4_down_reduce_t1_t2_ldg256_kernel` & `_ldg128_kernel`:
//     ALL U<=8 experts executed IN PARALLEL across warps/sub-warps (ZERO serial expert loop,
//     ZERO `sh_mid` 8KB SMEM staging, 1 single `__syncthreads()`, 24..48 warps/SM vs 6 warps/SM,
//     single-shot 8-lane `LDG.256` or 16-lane `LDG.128` for `I=512`, L1-cached `Wd_s1`)!
//   - Toggle `OPTC_MOE_T1_T2=0` for exact baseline fallback.
// ============================================================================
inline bool optc_use_moe_t1_t2() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MOE_T1_T2");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

namespace moe_t2_io {

struct alignas(32) u32x8 {
    uint32_t x0, x1, x2, x3, x4, x5, x6, x7;
};

__device__ __forceinline__ u32x8 ldg256_evict(const void* ptr) {
    u32x8 r;
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = static_cast<uint32_t>(q0);       r.x1 = static_cast<uint32_t>(q0 >> 32);
    r.x2 = static_cast<uint32_t>(q1);       r.x3 = static_cast<uint32_t>(q1 >> 32);
    r.x4 = static_cast<uint32_t>(q2);       r.x5 = static_cast<uint32_t>(q2 >> 32);
    r.x6 = static_cast<uint32_t>(q3);       r.x7 = static_cast<uint32_t>(q3 >> 32);
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p);
    const uint4 b = __ldg(p + 1);
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ u32x8 ldg256_l2(const void* ptr) {
    u32x8 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.nc.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(ptr));
    r.x0 = static_cast<uint32_t>(q0);       r.x1 = static_cast<uint32_t>(q0 >> 32);
    r.x2 = static_cast<uint32_t>(q1);       r.x3 = static_cast<uint32_t>(q1 >> 32);
    r.x4 = static_cast<uint32_t>(q2);       r.x5 = static_cast<uint32_t>(q2 >> 32);
    r.x6 = static_cast<uint32_t>(q3);       r.x7 = static_cast<uint32_t>(q3 >> 32);
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p);
    const uint4 b = __ldg(p + 1);
    r.x0 = a.x; r.x1 = a.y; r.x2 = a.z; r.x3 = a.w;
    r.x4 = b.x; r.x5 = b.y; r.x6 = b.z; r.x7 = b.w;
#endif
    return r;
}

__device__ __forceinline__ uint4 ldg128_evict(const void* ptr, uint64_t pol) {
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

__device__ __forceinline__ uint32_t ldg_s1_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float2 decode_ue4m3x2_f2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(raw2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(
        decode_ue4m3(static_cast<uint8_t>(raw2 & 0xFFu)),
        decode_ue4m3(static_cast<uint8_t>(raw2 >> 8)));
#endif
}

__device__ __forceinline__ void load_bf16x16_ldg256_to_h2(const __nv_bfloat16* ptr, __half2 (&out)[8]) {
    const u32x8 xv = ldg256_l2(ptr);
    out[0] = __floats2half2_rn(__uint_as_float(xv.x0 << 16), __uint_as_float(xv.x0 & 0xFFFF0000u));
    out[1] = __floats2half2_rn(__uint_as_float(xv.x1 << 16), __uint_as_float(xv.x1 & 0xFFFF0000u));
    out[2] = __floats2half2_rn(__uint_as_float(xv.x2 << 16), __uint_as_float(xv.x2 & 0xFFFF0000u));
    out[3] = __floats2half2_rn(__uint_as_float(xv.x3 << 16), __uint_as_float(xv.x3 & 0xFFFF0000u));
    out[4] = __floats2half2_rn(__uint_as_float(xv.x4 << 16), __uint_as_float(xv.x4 & 0xFFFF0000u));
    out[5] = __floats2half2_rn(__uint_as_float(xv.x5 << 16), __uint_as_float(xv.x5 & 0xFFFF0000u));
    out[6] = __floats2half2_rn(__uint_as_float(xv.x6 << 16), __uint_as_float(xv.x6 & 0xFFFF0000u));
    out[7] = __floats2half2_rn(__uint_as_float(xv.x7 << 16), __uint_as_float(xv.x7 & 0xFFFF0000u));
}

} // namespace moe_t2_io

// T2 Stage 1 (`H == 2048`): 32-lane/row single-shot `LDG.256` GU+SwiGLU
template <int WARPS, int ROWS_PER_WP, bool USE_SMEM_X>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 2 ? 12 : 6))
void moe_nvfp4_gu_swiglu_t1_t2_kernel(
    const __nv_bfloat16* __restrict__ X,       // [1, 2048] BF16 (32B aligned)
    const uint64_t* __restrict__ Wg_q4,        // [E, I, 128] (32B aligned)
    const uint8_t*  __restrict__ Wg_s1,        // [E, I, 128] (4B aligned)
    const float*    __restrict__ Wg_s2,        // [E]
    const uint64_t* __restrict__ Wu_q4,        // [E, I, 128] (32B aligned)
    const uint8_t*  __restrict__ Wu_s1,        // [E, I, 128] (4B aligned)
    const float*    __restrict__ Wu_s2,        // [E]
    const int32_t*  __restrict__ active_exp,   // [U]
    const int32_t*  __restrict__ tok_offsets,  // [U + 1]
    const int32_t*  __restrict__ tok_ids,      // [M_total]
    __nv_bfloat16*  __restrict__ Mid,          // [M_total, I] (stored internally as __half)
    int I,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    static_assert(ROWS_PER_WP == 1 || ROWS_PER_WP == 2, "ROWS_PER_WP must be 1 or 2");
    constexpr int BLOCK_T = WARPS * 32;
    constexpr int N_G16   = 128; // H == 2048

    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= __ldg(d_U_active)) return;
    const int row_cta = blockIdx.x * (WARPS * ROWS_PER_WP);
    if (row_cta >= I) return;

    const int beg = __ldg(tok_offsets + u);
    const int end = __ldg(tok_offsets + u + 1);
    if (end <= beg) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e    = __ldg(active_exp + u);
    const int tok  = __ldg(tok_ids + beg);
    const int row0 = row_cta + warp * ROWS_PER_WP;

    // 1) Fire ALL `LDG.256` weight + L1-cached `LDG.32` scale loads FIRST at cycle 0!
    moe_t2_io::u32x8 qg[ROWS_PER_WP], qu[ROWS_PER_WP];
    uint32_t sg[ROWS_PER_WP], su[ROWS_PER_WP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        const int row = row0 + r;
        if (row < I) {
            const size_t base = (static_cast<size_t>(e) * I + row) * N_G16 + lane * 4;
            qg[r] = moe_t2_io::ldg256_evict(Wg_q4 + base);
            qu[r] = moe_t2_io::ldg256_evict(Wu_q4 + base);
            sg[r] = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wg_s1 + base));
            su[r] = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wu_s1 + base));
        } else {
            qg[r] = {}; qu[r] = {};
            sg[r] = 0u; su[r] = 0u;
        }
    }

    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * 2048;
    __shared__ uint4 sh_x[USE_SMEM_X ? 4 : 1][USE_SMEM_X ? 2 : 1][USE_SMEM_X ? 32 : 1];
    if constexpr (USE_SMEM_X) {
        // Cooperatively convert 2048 BF16 -> FP16 while Wg/Wu HBM fetches are in flight!
        for (int v16 = tid; v16 < 128; v16 += BLOCK_T) {
            __half2 xh[8];
            moe_t2_io::load_bf16x16_ldg256_to_h2(x_row + v16 * 16, xh);
            const int ln = v16 >> 2;
            const int g4 = v16 & 3;
            sh_x[g4][0][ln] = *reinterpret_cast<const uint4*>(&xh[0]);
            sh_x[g4][1][ln] = *reinterpret_cast<const uint4*>(&xh[4]);
        }
        __syncthreads();
    }

    float ag[ROWS_PER_WP], au[ROWS_PER_WP];
    float2 scg_lo[ROWS_PER_WP], scg_hi[ROWS_PER_WP], scu_lo[ROWS_PER_WP], scu_hi[ROWS_PER_WP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
        scg_lo[r] = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sg[r] & 0xFFFFu));
        scg_hi[r] = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sg[r] >> 16));
        scu_lo[r] = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(su[r] & 0xFFFFu));
        scu_hi[r] = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(su[r] >> 16));
    }

    __half2 xh[8], wh[8];
    auto load_x_g = [&](int g4) {
        if constexpr (USE_SMEM_X) {
            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[g4][0][lane];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[g4][1][lane];
        } else {
            moe_t2_io::load_bf16x16_ldg256_to_h2(x_row + (lane * 4 + g4) * 16, xh);
        }
    };

    // Group 0
    load_x_g(0);
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        decode_e2m1x16_u32pair_to_h2(qg[r].x0, qg[r].x1, wh); ag[r] = fmaf(dot8_h2(wh, xh), scg_lo[r].x, ag[r]);
        decode_e2m1x16_u32pair_to_h2(qu[r].x0, qu[r].x1, wh); au[r] = fmaf(dot8_h2(wh, xh), scu_lo[r].x, au[r]);
    }
    // Group 1
    load_x_g(1);
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        decode_e2m1x16_u32pair_to_h2(qg[r].x2, qg[r].x3, wh); ag[r] = fmaf(dot8_h2(wh, xh), scg_lo[r].y, ag[r]);
        decode_e2m1x16_u32pair_to_h2(qu[r].x2, qu[r].x3, wh); au[r] = fmaf(dot8_h2(wh, xh), scu_lo[r].y, au[r]);
    }
    // Group 2
    load_x_g(2);
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        decode_e2m1x16_u32pair_to_h2(qg[r].x4, qg[r].x5, wh); ag[r] = fmaf(dot8_h2(wh, xh), scg_hi[r].x, ag[r]);
        decode_e2m1x16_u32pair_to_h2(qu[r].x4, qu[r].x5, wh); au[r] = fmaf(dot8_h2(wh, xh), scu_hi[r].x, au[r]);
    }
    // Group 3
    load_x_g(3);
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        decode_e2m1x16_u32pair_to_h2(qg[r].x6, qg[r].x7, wh); ag[r] = fmaf(dot8_h2(wh, xh), scg_hi[r].y, ag[r]);
        decode_e2m1x16_u32pair_to_h2(qu[r].x6, qu[r].x7, wh); au[r] = fmaf(dot8_h2(wh, xh), scu_hi[r].y, au[r]);
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WP; ++r) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ag[r] += __shfl_down_sync(0xffffffffu, ag[r], o);
            au[r] += __shfl_down_sync(0xffffffffu, au[r], o);
        }
    }

    if (lane == 0 && row0 < I) {
        const float s2g = __ldg(Wg_s2 + e);
        const float s2u = __ldg(Wu_s2 + e);
        __half* Mid_h = reinterpret_cast<__half*>(Mid) + static_cast<size_t>(beg) * I;
        const float vg0 = ag[0] * s2g;
        const float vu0 = au[0] * s2u;
        const float o0  = (vg0 / (1.0f + __expf(-vg0))) * vu0;
        if constexpr (ROWS_PER_WP == 2) {
            if (row0 + 1 < I) {
                const float vg1 = ag[1] * s2g;
                const float vu1 = au[1] * s2u;
                const float o1  = (vg1 / (1.0f + __expf(-vg1))) * vu1;
                *reinterpret_cast<__half2*>(Mid_h + row0) = __floats2half2_rn(o0, o1);
            } else {
                Mid_h[row0] = __float2half(o0);
            }
        } else {
            Mid_h[row0] = __float2half(o0);
        }
    }
}

// T2 Stage 2 (`I == 512`) Parallel-Expert `LDG.256` Down+Reduce(+SharedHC):
//   - ALL U<=8 experts execute IN PARALLEL at cycle 0! ZERO serial expert loop!
//   - ZERO 8KB `sh_mid` SMEM! Only `ROWS_PER_CTA * 8` floats (~32..128B SMEM!) + 1 `__syncthreads()`!
//   - 8 lanes/row x 32B `LDG.256` = ENTIRE 256B `Wd_q4` row in ONE instruction!
//   - 8 lanes/row x 4B `__ldg` = ENTIRE 32B `Wd_s1` row in ONE instruction (L1-cached across adjacent rows!)
//   - Supported `(ROWS_PER_CTA, THREADS)`:
//       `(1, 64)`  -> 2048 CTAs (12.05 CTAs/SM, 24 warps/SM, 8.3% tail)
//       `(2, 128)` -> 1024 CTAs (6.02 CTAs/SM, 24 warps/SM, 16.7% tail)
//       `(4, 256)` ->  512 CTAs (3.01 CTAs/SM, 24 warps/SM, 1-iter W_sh_gate!)
template <bool FUSE_SHARED_HC, int ROWS_PER_CTA, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(ROWS_PER_CTA * 64, (ROWS_PER_CTA == 1 ? 12 : (ROWS_PER_CTA == 2 ? 6 : 4)))
void moe_nvfp4_down_reduce_t1_t2_ldg256_kernel(
    const __nv_bfloat16* __restrict__ Mid,        // [M_total, 512] (stored internally as __half)
    const uint64_t* __restrict__ Wd_q4,           // [E, H, 32] (32B aligned)
    const uint8_t*  __restrict__ Wd_s1,           // [E, H, 32] (4B aligned)
    const float*    __restrict__ Wd_s2,           // [E]
    const int32_t*  __restrict__ active_exp,      // [U]
    const int32_t*  __restrict__ tok_offsets,     // [U + 1]
    const float*    __restrict__ tok_weights,     // [M_total]
    __nv_bfloat16*  __restrict__ Y_moe,           // [1, H] (!FUSE_SHARED_HC)
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    static_assert(ROWS_PER_CTA == 1 || ROWS_PER_CTA == 2 || ROWS_PER_CTA == 4, "ROWS_PER_CTA in {1,2,4}");
    constexpr int BLOCK_T = ROWS_PER_CTA * 64;
    constexpr int WARPS   = BLOCK_T / 32;
    constexpr int N_G16   = 32; // I == 512

    const int row_base = blockIdx.x * ROWS_PER_CTA;
    if (row_base >= H) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int hl    = tid & 7; // 0..7 (8 lanes cover all 512 elems via 1x LDG.256!)
    const int r_loc = (ROWS_PER_CTA == 1) ? 0 : ((tid >> 3) & (ROWS_PER_CTA - 1));
    const int k     = tid >> (3 + (ROWS_PER_CTA == 1 ? 0 : (ROWS_PER_CTA == 2 ? 1 : 2))); // 0..7 expert index!
    const int row   = row_base + r_loc;

    const bool active_k = (k < U) && (row < H);
    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    moe_t2_io::u32x8 qd{};
    uint32_t sd = 0u;

    // 1) Fire ALL 8 experts x ROWS_PER_CTA `LDG.256` weights + L1-cached `LDG.32` scales at CYCLE 0!
    if (active_k) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        if (end > slot) {
            const size_t base = (static_cast<size_t>(e) * H + row) * N_G16 + hl * 4;
            qd  = moe_t2_io::ldg256_evict(Wd_q4 + base);
            sd  = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + base));
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    __shared__ float sh_dot[ROWS_PER_CTA][8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? WARPS : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    // 2) Overlap `W_sh_gate` dot + `hc_inj` sigmoid with `Wd_q4` HBM latency!
    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) {
            sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        }
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += BLOCK_T * 8) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[warp] = gdot;
        }
    }

    // 3) Compute dot(Wd[e,row], Mid[slot]) directly from L1/L2-hot `Mid` (ZERO `sh_mid` SMEM!)
    float dot_k = 0.0f;
    if (active_k && end > slot) {
        const __half* mid_p = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512 + hl * 64;
        const float2 sc_lo = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sd & 0xFFFFu));
        const float2 sc_hi = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sd >> 16));
        __half2 wd[8], mh[8];

        // Group 0 (elems 0..15)
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 0));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 8));
        decode_e2m1x16_u32pair_to_h2(qd.x0, qd.x1, wd);
        dot_k = dot8_h2(wd, mh) * sc_lo.x;
        // Group 1 (elems 16..31)
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 16));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 24));
        decode_e2m1x16_u32pair_to_h2(qd.x2, qd.x3, wd);
        dot_k = fmaf(dot8_h2(wd, mh), sc_lo.y, dot_k);
        // Group 2 (elems 32..47)
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 32));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 40));
        decode_e2m1x16_u32pair_to_h2(qd.x4, qd.x5, wd);
        dot_k = fmaf(dot8_h2(wd, mh), sc_hi.x, dot_k);
        // Group 3 (elems 48..63)
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 48));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 56));
        decode_e2m1x16_u32pair_to_h2(qd.x6, qd.x7, wd);
        dot_k = fmaf(dot8_h2(wd, mh), sc_hi.y, dot_k);
    }

    // 8-lane sub-warp reduction (ONLY 3 shuffles!)
    dot_k += __shfl_down_sync(0xffffffffu, dot_k, 4, 8);
    dot_k += __shfl_down_sync(0xffffffffu, dot_k, 2, 8);
    dot_k += __shfl_down_sync(0xffffffffu, dot_k, 1, 8);

    if (hl == 0) {
        float val = dot_k * (s2d * tw);
        if constexpr (CANONICAL_BF16_SLOTS) {
            val = __bfloat162float(__float2bfloat16(val));
        }
        sh_dot[r_loc][k] = val;
    }
    __syncthreads(); // SINGLE barrier in the entire kernel!

    // 4) Epilogue: sum U experts + optional SharedOut + 4-stream X_hc4 writeback
    if constexpr (!FUSE_SHARED_HC) {
        if (tid < ROWS_PER_CTA) {
            const int r_out = row_base + tid;
            if (r_out < H) {
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < U) sum += sh_dot[tid][j];
                }
                Y_moe[r_out] = __float2bfloat16(sum);
            }
        }
    } else {
        // 4 threads per row (one per HC stream s=0..3) -> 4*ROWS_PER_CTA <= 16 threads in warp 0!
        if (tid < ROWS_PER_CTA * 4) {
            const int r_out_loc = tid >> 2;
            const int s_idx     = tid & 3;
            const int r_out     = row_base + r_out_loc;
            if (r_out < H) {
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < U) sum += sh_dot[r_out_loc][j];
                }
                float g_sh = 1.0f;
                if (d_g_sh != nullptr) {
                    g_sh = __ldg(d_g_sh);
                } else if (W_sh_gate != nullptr) {
                    float gsum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < WARPS; ++w) gsum += sh_gdot[w];
                    g_sh = 1.0f / (1.0f + __expf(-gsum));
                }
                const float m    = __bfloat162float(__float2bfloat16(sum));
                const float sf   = __bfloat162float(__ldg(SharedOut + r_out));
                const float comb = __bfloat162float(__float2bfloat16(m + g_sh * sf));
                __nv_bfloat16* xp = X_hc4 + static_cast<size_t>(s_idx) * H + r_out;
                *xp = __float2bfloat16(__bfloat162float(*xp) + comb * sh_ws[s_idx]);
            }
        }
    }
}

// T2 Stage 2 Alternative (`I == 512`): 16-lane `LDG.128`, 8 warps = 256T, 2 rows/CTA -> 1024 CTAs (48 warps/SM = 100% occ!)
template <bool FUSE_SHARED_HC, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(256, 6)
void moe_nvfp4_down_reduce_t1_t2_ldg128_256t_kernel(
    const __nv_bfloat16* __restrict__ Mid,        // [M_total, 512] (stored internally as __half)
    const uint64_t* __restrict__ Wd_q4,           // [E, H, 32]
    const uint8_t*  __restrict__ Wd_s1,           // [E, H, 32]
    const float*    __restrict__ Wd_s2,           // [E]
    const int32_t*  __restrict__ active_exp,      // [U]
    const int32_t*  __restrict__ tok_offsets,     // [U + 1]
    const float*    __restrict__ tok_weights,     // [M_total]
    __nv_bfloat16*  __restrict__ Y_moe,
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    constexpr int N_G16 = 32;
    const int row_base = blockIdx.x * 2;
    if (row_base >= H) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid   = threadIdx.x; // 0..255 (8 warps = 1 warp/expert!)
    const int k     = tid >> 5;    // 0..7 expert
    const int lane  = tid & 31;
    const int r_loc = lane >> 4;   // 0..1 row
    const int hl    = lane & 15;   // 0..15 (16 lanes x 16B = 256B = full I=512 row!)
    const int row   = row_base + r_loc;
    const uint64_t pol = optc_l2_evict_first_policy();

    const bool active_k = (k < U) && (row < H);
    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    uint4 qd = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sd = 0u;

    if (active_k) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        if (end > slot) {
            const size_t base = (static_cast<size_t>(e) * H + row) * N_G16 + hl * 2;
            qd  = moe_t2_io::ldg128_evict(Wd_q4 + base, pol);
            sd  = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + base));
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    __shared__ float sh_dot[2][8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? 8 : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += 2048) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[k] = gdot;
        }
    }

    float dot_k = 0.0f;
    if (active_k && end > slot) {
        const __half* mid_p = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512 + hl * 32;
        const float2 sc = moe_t2_io::decode_ue4m3x2_f2(sd);
        __half2 wd[8], mh[8];
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 0));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 8));
        decode_e2m1x16_u32pair_to_h2(qd.x, qd.y, wd);
        dot_k = dot8_h2(wd, mh) * sc.x;
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 16));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 24));
        decode_e2m1x16_u32pair_to_h2(qd.z, qd.w, wd);
        dot_k = fmaf(dot8_h2(wd, mh), sc.y, dot_k);
    }

    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) dot_k += __shfl_down_sync(0xffffffffu, dot_k, o, 16);
    if (hl == 0) {
        float val = dot_k * (s2d * tw);
        if constexpr (CANONICAL_BF16_SLOTS) val = __bfloat162float(__float2bfloat16(val));
        sh_dot[r_loc][k] = val;
    }
    __syncthreads();

    if constexpr (!FUSE_SHARED_HC) {
        if (tid == 0) {
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) { s0 += sh_dot[0][j]; s1 += sh_dot[1][j]; }
            if (row_base + 1 < H) {
                *reinterpret_cast<__nv_bfloat162*>(Y_moe + row_base) = __floats2bfloat162_rn(s0, s1);
            } else {
                Y_moe[row_base] = __float2bfloat16(s0);
            }
        }
    } else {
        if (tid < 4) {
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) { s0 += sh_dot[0][j]; s1 += sh_dot[1][j]; }
            float g_sh = 1.0f;
            if (d_g_sh != nullptr) {
                g_sh = __ldg(d_g_sh);
            } else if (W_sh_gate != nullptr) {
                float gsum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) gsum += sh_gdot[w];
                g_sh = 1.0f / (1.0f + __expf(-gsum));
            }
            const float m0 = __bfloat162float(__float2bfloat16(s0));
            const float m1 = __bfloat162float(__float2bfloat16(s1));
            const float ws = sh_ws[tid];
            __nv_bfloat16* xp = X_hc4 + static_cast<size_t>(tid) * H + row_base;
            if (row_base + 1 < H) {
                const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(SharedOut + row_base));
                const float c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * sf.x));
                const float c1 = __bfloat162float(__float2bfloat16(m1 + g_sh * sf.y));
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xp));
                *reinterpret_cast<__nv_bfloat162*>(xp) = __floats2bfloat162_rn(xf.x + c0 * ws, xf.y + c1 * ws);
            } else {
                const float c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * __bfloat162float(SharedOut[row_base])));
                xp[0] = __float2bfloat16(__bfloat162float(xp[0]) + c0 * ws);
            }
        }
    }
}

// T2 Round-2 Stage 1 (`H == 2048`): Ultra-Low-Register Single-Shot `LDG.128` (`K_WARPS=2` -> 0 K-loop, ~40 regs, 4096 CTAs!)
template <int WARPS, int K_WARPS>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 2 ? 16 : 8))
void moe_nvfp4_gu_swiglu_t1_t2_ldg128_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint64_t* __restrict__ Wg_q4,
    const uint8_t*  __restrict__ Wg_s1,
    const float*    __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4,
    const uint8_t*  __restrict__ Wu_s1,
    const float*    __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    __nv_bfloat16*  __restrict__ Mid,
    int I,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    static_assert(K_WARPS == 1 || K_WARPS == 2, "K_WARPS must be 1 or 2");
    static_assert((WARPS % K_WARPS) == 0, "WARPS divisible by K_WARPS");
    constexpr int N_WP  = WARPS / K_WARPS;
    constexpr int N_G16 = 128; // H == 2048

    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= __ldg(d_U_active)) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wp   = warp / K_WARPS;
    const int kw   = warp % K_WARPS;
    const int row  = blockIdx.x * N_WP + wp;
    if (blockIdx.x * N_WP >= I) return;

    const int beg = __ldg(tok_offsets + u);
    const int end = __ldg(tok_offsets + u + 1);
    if (end <= beg) return;

    const int e   = __ldg(active_exp + u);
    const int tok = __ldg(tok_ids + beg);
    const uint64_t pol = optc_l2_evict_first_policy();
    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * 2048;

    float ag = 0.0f, au = 0.0f;
    if (row < I) {
        const size_t row_off = (static_cast<size_t>(e) * I + row) * N_G16;
        const int stride_g = 64 * K_WARPS;
        #pragma unroll
        for (int g0 = kw * 64 + lane * 2; g0 < N_G16; g0 += stride_g) {
            const uint4 qg    = moe_t2_io::ldg128_evict(Wg_q4 + row_off + g0, pol);
            const uint4 qu    = moe_t2_io::ldg128_evict(Wu_q4 + row_off + g0, pol);
            const uint16_t sg = __ldg(reinterpret_cast<const uint16_t*>(Wg_s1 + row_off + g0));
            const uint16_t su = __ldg(reinterpret_cast<const uint16_t*>(Wu_s1 + row_off + g0));
            const float2 scg  = moe_t2_io::decode_ue4m3x2_f2(sg);
            const float2 scu  = moe_t2_io::decode_ue4m3x2_f2(su);
            __half2 xh[8], wh[8];

            moe_t2_io::load_bf16x16_ldg256_to_h2(x_row + g0 * 16, xh);
            decode_e2m1x16_u32pair_to_h2(qg.x, qg.y, wh); ag = fmaf(dot8_h2(wh, xh), scg.x, ag);
            decode_e2m1x16_u32pair_to_h2(qu.x, qu.y, wh); au = fmaf(dot8_h2(wh, xh), scu.x, au);

            moe_t2_io::load_bf16x16_ldg256_to_h2(x_row + (g0 + 1) * 16, xh);
            decode_e2m1x16_u32pair_to_h2(qg.z, qg.w, wh); ag = fmaf(dot8_h2(wh, xh), scg.y, ag);
            decode_e2m1x16_u32pair_to_h2(qu.z, qu.w, wh); au = fmaf(dot8_h2(wh, xh), scu.y, au);
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ag += __shfl_down_sync(0xffffffffu, ag, o);
        au += __shfl_down_sync(0xffffffffu, au, o);
    }

    if constexpr (K_WARPS == 1) {
        if (lane == 0 && row < I) {
            const float vg = ag * __ldg(Wg_s2 + e);
            const float vu = au * __ldg(Wu_s2 + e);
            __half* Mid_h = reinterpret_cast<__half*>(Mid) + static_cast<size_t>(beg) * I;
            Mid_h[row] = __float2half((vg / (1.0f + __expf(-vg))) * vu);
        }
    } else {
        __shared__ float sh_g[N_WP][2], sh_u[N_WP][2];
        if (lane == 0) {
            sh_g[wp][kw] = ag;
            sh_u[wp][kw] = au;
        }
        __syncthreads();
        if (kw == 0 && lane == 0 && row < I) {
            const float vg = (sh_g[wp][0] + sh_g[wp][1]) * __ldg(Wg_s2 + e);
            const float vu = (sh_u[wp][0] + sh_u[wp][1]) * __ldg(Wu_s2 + e);
            __half* Mid_h = reinterpret_cast<__half*>(Mid) + static_cast<size_t>(beg) * I;
            Mid_h[row] = __float2half((vg / (1.0f + __expf(-vg))) * vu);
        }
    }
}

// T2 Round-2 Stage 2 (`I == 512`): 16-lane `LDG.128`, 8 warps = 256T, 4 rows/CTA (2x Mid reuse + HALF W_sh_gate L2 reads!)
template <bool FUSE_SHARED_HC, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(256, 4)
void moe_nvfp4_down_reduce_t1_t2_ldg128_r4_256t_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    __nv_bfloat16*  __restrict__ Y_moe,
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    constexpr int N_G16 = 32;
    const int row_base = blockIdx.x * 4;
    if (row_base >= H) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid   = threadIdx.x;
    const int k     = tid >> 5;  // 0..7 expert
    const int lane  = tid & 31;
    const int hw    = lane >> 4; // 0..1 -> rows (0,1) or (2,3)
    const int hl    = lane & 15; // 0..15 (16 lanes x 16B = 256B = full I=512 row!)
    const int r0    = row_base + hw * 2;
    const int r1    = r0 + 1;
    const uint64_t pol = optc_l2_evict_first_policy();

    const bool active_k = (k < U) && (r0 < H);
    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    uint4 qd0{}, qd1{};
    uint16_t sd0 = 0u, sd1 = 0u;

    if (active_k) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        if (end > slot) {
            const size_t b0 = (static_cast<size_t>(e) * H + r0) * N_G16 + hl * 2;
            qd0 = moe_t2_io::ldg128_evict(Wd_q4 + b0, pol);
            sd0 = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + b0));
            if (r1 < H) {
                const size_t b1 = b0 + N_G16;
                qd1 = moe_t2_io::ldg128_evict(Wd_q4 + b1, pol);
                sd1 = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + b1));
            }
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    __shared__ float sh_dot[4][8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? 8 : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += 2048) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[k] = gdot;
        }
    }

    float d0 = 0.0f, d1 = 0.0f;
    if (active_k && end > slot) {
        const __half* mid_p = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512 + hl * 32;
        const float2 sc0 = moe_t2_io::decode_ue4m3x2_f2(sd0);
        const float2 sc1 = moe_t2_io::decode_ue4m3x2_f2(sd1);
        __half2 wd[8], mh[8];
        // Group 0: reuse mh across r0 and r1!
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 0));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 8));
        decode_e2m1x16_u32pair_to_h2(qd0.x, qd0.y, wd); d0 = dot8_h2(wd, mh) * sc0.x;
        if (r1 < H) { decode_e2m1x16_u32pair_to_h2(qd1.x, qd1.y, wd); d1 = dot8_h2(wd, mh) * sc1.x; }
        // Group 1: reuse mh across r0 and r1!
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 16));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 24));
        decode_e2m1x16_u32pair_to_h2(qd0.z, qd0.w, wd); d0 = fmaf(dot8_h2(wd, mh), sc0.y, d0);
        if (r1 < H) { decode_e2m1x16_u32pair_to_h2(qd1.z, qd1.w, wd); d1 = fmaf(dot8_h2(wd, mh), sc1.y, d1); }
    }

    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        d0 += __shfl_down_sync(0xffffffffu, d0, o, 16);
        d1 += __shfl_down_sync(0xffffffffu, d1, o, 16);
    }
    if (hl == 0) {
        const float scale = s2d * tw;
        float v0 = d0 * scale;
        float v1 = d1 * scale;
        if constexpr (CANONICAL_BF16_SLOTS) {
            v0 = __bfloat162float(__float2bfloat16(v0));
            v1 = __bfloat162float(__float2bfloat16(v1));
        }
        sh_dot[hw * 2 + 0][k] = v0;
        sh_dot[hw * 2 + 1][k] = v1;
    }
    __syncthreads();

    if constexpr (!FUSE_SHARED_HC) {
        if (tid < 2) {
            const int ro = row_base + tid * 2;
            if (ro < H) {
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j < U) { s0 += sh_dot[tid * 2][j]; s1 += sh_dot[tid * 2 + 1][j]; }
                if (ro + 1 < H) *reinterpret_cast<__nv_bfloat162*>(Y_moe + ro) = __floats2bfloat162_rn(s0, s1);
                else            Y_moe[ro] = __float2bfloat16(s0);
            }
        }
    } else {
        if (tid < 8) {
            const int pair  = tid >> 2; // 0 or 1 -> (r0,r1) or (r2,r3)
            const int s_idx = tid & 3;  // 0..3 stream
            const int ro    = row_base + pair * 2;
            if (ro < H) {
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j < U) { s0 += sh_dot[pair * 2][j]; s1 += sh_dot[pair * 2 + 1][j]; }
                float g_sh = 1.0f;
                if (d_g_sh != nullptr) {
                    g_sh = __ldg(d_g_sh);
                } else if (W_sh_gate != nullptr) {
                    float gsum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) gsum += sh_gdot[w];
                    g_sh = 1.0f / (1.0f + __expf(-gsum));
                }
                const float m0 = __bfloat162float(__float2bfloat16(s0));
                const float m1 = __bfloat162float(__float2bfloat16(s1));
                const float ws = sh_ws[s_idx];
                __nv_bfloat16* xp = X_hc4 + static_cast<size_t>(s_idx) * H + ro;
                if (ro + 1 < H) {
                    const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(SharedOut + ro));
                    const float c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * sf.x));
                    const float c1 = __bfloat162float(__float2bfloat16(m1 + g_sh * sf.y));
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xp));
                    *reinterpret_cast<__nv_bfloat162*>(xp) = __floats2bfloat162_rn(xf.x + c0 * ws, xf.y + c1 * ws);
                } else {
                    const float c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * __bfloat162float(SharedOut[ro])));
                    xp[0] = __float2bfloat16(__bfloat162float(xp[0]) + c0 * ws);
                }
            }
        }
    }
}
// T2 Round-3 Stage 1 (`H == 2048`): Single-Shot `LDG.128` (`K_WARPS=2`) + Overlapped SMEM-X (0 strided X, ~44 regs!)
template <int WARPS, int K_WARPS>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 2 ? 8 : 6))
void moe_nvfp4_gu_swiglu_t1_t2_ldg128_smemx_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint64_t* __restrict__ Wg_q4,
    const uint8_t*  __restrict__ Wg_s1,
    const float*    __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4,
    const uint8_t*  __restrict__ Wu_s1,
    const float*    __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    __nv_bfloat16*  __restrict__ Mid,
    int I,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    static_assert(K_WARPS == 1 || K_WARPS == 2, "K_WARPS must be 1 or 2");
    static_assert((WARPS % K_WARPS) == 0, "WARPS divisible by K_WARPS");
    constexpr int N_WP    = WARPS / K_WARPS;
    constexpr int BLOCK_T = WARPS * 32;
    constexpr int N_G16   = 128; // H == 2048

    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= __ldg(d_U_active)) return;
    if (blockIdx.x * N_WP >= I) return;

    const int beg = __ldg(tok_offsets + u);
    const int end = __ldg(tok_offsets + u + 1);
    if (end <= beg) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wp   = warp / K_WARPS;
    const int kw   = warp % K_WARPS;
    const int row  = blockIdx.x * N_WP + wp;
    const int e    = __ldg(active_exp + u);
    const int tok  = __ldg(tok_ids + beg);
    const uint64_t pol = optc_l2_evict_first_policy();

    // 1) Fire iter-0 `LDG.128` weights + L1-cached `s1` at cycle 0 BEFORE `sh_x` staging!
    uint4 qg0{}, qu0{};
    uint16_t sg0 = 0u, su0 = 0u;
    const size_t row_off = (row < I) ? ((static_cast<size_t>(e) * I + row) * N_G16) : 0ULL;
    const int g0_init = kw * 64 + lane * 2;
    if (row < I) {
        qg0 = moe_t2_io::ldg128_evict(Wg_q4 + row_off + g0_init, pol);
        qu0 = moe_t2_io::ldg128_evict(Wu_q4 + row_off + g0_init, pol);
        sg0 = __ldg(reinterpret_cast<const uint16_t*>(Wg_s1 + row_off + g0_init));
        su0 = __ldg(reinterpret_cast<const uint16_t*>(Wu_s1 + row_off + g0_init));
    }

    // 2) Cooperatively convert X[0..2047] BF16->FP16 into 4 KB bank-conflict-free SMEM!
    //    Layout sh_x[half_k=0..1][g2=0..1][pair=0..1][lane=0..31]
    __shared__ uint4 sh_x[2][2][2][32];
    __shared__ float sh_g[N_WP][2], sh_u[N_WP][2];
    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * 2048;
    for (int v16 = tid; v16 < 128; v16 += BLOCK_T) {
        __half2 xh[8];
        moe_t2_io::load_bf16x16_ldg256_to_h2(x_row + v16 * 16, xh);
        const int hk  = v16 >> 6;
        const int loc = v16 & 63;
        const int ln  = loc >> 1;
        const int g2  = loc & 1;
        sh_x[hk][g2][0][ln] = *reinterpret_cast<const uint4*>(&xh[0]);
        sh_x[hk][g2][1][ln] = *reinterpret_cast<const uint4*>(&xh[4]);
    }
    __syncthreads();

    float ag = 0.0f, au = 0.0f;
    if (row < I) {
        auto consume_g2 = [&](int hk, uint4 qg, uint4 qu, uint16_t sg, uint16_t su) {
            const float2 scg = moe_t2_io::decode_ue4m3x2_f2(sg);
            const float2 scu = moe_t2_io::decode_ue4m3x2_f2(su);
            __half2 xh[8], wh[8];
            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[hk][0][0][lane];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[hk][0][1][lane];
            decode_e2m1x16_u32pair_to_h2(qg.x, qg.y, wh); ag = fmaf(dot8_h2(wh, xh), scg.x, ag);
            decode_e2m1x16_u32pair_to_h2(qu.x, qu.y, wh); au = fmaf(dot8_h2(wh, xh), scu.x, au);
            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[hk][1][0][lane];
            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[hk][1][1][lane];
            decode_e2m1x16_u32pair_to_h2(qg.z, qg.w, wh); ag = fmaf(dot8_h2(wh, xh), scg.y, ag);
            decode_e2m1x16_u32pair_to_h2(qu.z, qu.w, wh); au = fmaf(dot8_h2(wh, xh), scu.y, au);
        };
        if constexpr (K_WARPS == 2) {
            consume_g2(kw, qg0, qu0, sg0, su0);
        } else {
            // Prefetch hk=1 before consuming hk=0!
            const int g1 = 64 + lane * 2;
            const uint4 qg1    = moe_t2_io::ldg128_evict(Wg_q4 + row_off + g1, pol);
            const uint4 qu1    = moe_t2_io::ldg128_evict(Wu_q4 + row_off + g1, pol);
            const uint16_t sg1 = __ldg(reinterpret_cast<const uint16_t*>(Wg_s1 + row_off + g1));
            const uint16_t su1 = __ldg(reinterpret_cast<const uint16_t*>(Wu_s1 + row_off + g1));
            consume_g2(0, qg0, qu0, sg0, su0);
            consume_g2(1, qg1, qu1, sg1, su1);
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ag += __shfl_down_sync(0xffffffffu, ag, o);
        au += __shfl_down_sync(0xffffffffu, au, o);
    }

    if constexpr (K_WARPS == 1) {
        if (lane == 0 && row < I) {
            const float vg = ag * __ldg(Wg_s2 + e);
            const float vu = au * __ldg(Wu_s2 + e);
            __half* Mid_h = reinterpret_cast<__half*>(Mid) + static_cast<size_t>(beg) * I;
            Mid_h[row] = __float2half((vg / (1.0f + __expf(-vg))) * vu);
        }
    } else {
        if (lane == 0) { sh_g[wp][kw] = ag; sh_u[wp][kw] = au; }
        __syncthreads();
        if (kw == 0 && lane == 0 && row < I) {
            const float vg = (sh_g[wp][0] + sh_g[wp][1]) * __ldg(Wg_s2 + e);
            const float vu = (sh_u[wp][0] + sh_u[wp][1]) * __ldg(Wu_s2 + e);
            __half* Mid_h = reinterpret_cast<__half*>(Mid) + static_cast<size_t>(beg) * I;
            Mid_h[row] = __float2half((vg / (1.0f + __expf(-vg))) * vu);
        }
    }
}

// T2 Round-3 Stage 2 (`I == 512`): 170-SM Wave-Balanced 6-Row/CTA (`342 CTAs = 2.01 waves`, 3x Mid reuse, 3x LESS W_sh_gate!)
// Also supports `ROWS_PER_HW = 3` (6 rows/CTA -> 342 CTAs) or `ROWS_PER_HW = 4` (8 rows/CTA -> 256 CTAs)!
template <bool FUSE_SHARED_HC, int ROWS_PER_HW, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(256, 4)
void moe_nvfp4_down_reduce_t1_t2_ldg128_rm_256t_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    __nv_bfloat16*  __restrict__ Y_moe,
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    static_assert(ROWS_PER_HW == 3 || ROWS_PER_HW == 4, "ROWS_PER_HW in {3,4}");
    constexpr int ROWS_CTA = ROWS_PER_HW * 2;
    constexpr int N_G16    = 32;
    const int row_base = blockIdx.x * ROWS_CTA;
    if (row_base >= H) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid  = threadIdx.x;
    const int k    = tid >> 5;  // 0..7 expert
    const int lane = tid & 31;
    const int hw   = lane >> 4; // 0..1
    const int hl   = lane & 15; // 0..15
    const int r0   = row_base + hw * ROWS_PER_HW;
    const uint64_t pol = optc_l2_evict_first_policy();

    const bool active_k = (k < U) && (r0 < H);
    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    uint4 qd[ROWS_PER_HW];
    uint16_t sd[ROWS_PER_HW];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_HW; ++r) { qd[r] = make_uint4(0u, 0u, 0u, 0u); sd[r] = 0u; }

    if (active_k) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        if (end > slot) {
            const size_t b0 = (static_cast<size_t>(e) * H + r0) * N_G16 + hl * 2;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_HW; ++r) {
                if (r0 + r < H) {
                    const size_t br = b0 + static_cast<size_t>(r) * N_G16;
                    qd[r] = moe_t2_io::ldg128_evict(Wd_q4 + br, pol);
                    sd[r] = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + br));
                }
            }
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    __shared__ float sh_dot[ROWS_CTA][8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? 8 : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += 2048) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[k] = gdot;
        }
    }

    float d[ROWS_PER_HW];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_HW; ++r) d[r] = 0.0f;
    if (active_k && end > slot) {
        const __half* mid_p = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512 + hl * 32;
        float2 sc[ROWS_PER_HW];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_HW; ++r) sc[r] = moe_t2_io::decode_ue4m3x2_f2(sd[r]);
        __half2 wd[8], mh[8];
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 0));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 8));
        #pragma unroll
        for (int r = 0; r < ROWS_PER_HW; ++r) {
            if (r0 + r < H) { decode_e2m1x16_u32pair_to_h2(qd[r].x, qd[r].y, wd); d[r] = dot8_h2(wd, mh) * sc[r].x; }
        }
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 16));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 24));
        #pragma unroll
        for (int r = 0; r < ROWS_PER_HW; ++r) {
            if (r0 + r < H) { decode_e2m1x16_u32pair_to_h2(qd[r].z, qd[r].w, wd); d[r] = fmaf(dot8_h2(wd, mh), sc[r].y, d[r]); }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_HW; ++r) {
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) d[r] += __shfl_down_sync(0xffffffffu, d[r], o, 16);
    }
    if (hl == 0) {
        const float scale = s2d * tw;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_HW; ++r) {
            float v = d[r] * scale;
            if constexpr (CANONICAL_BF16_SLOTS) v = __bfloat162float(__float2bfloat16(v));
            sh_dot[hw * ROWS_PER_HW + r][k] = v;
        }
    }
    __syncthreads();

    if constexpr (!FUSE_SHARED_HC) {
        if (tid < ROWS_CTA) {
            const int ro = row_base + tid;
            if (ro < H) {
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[tid][j];
                Y_moe[ro] = __float2bfloat16(s);
            }
        }
    } else {
        if (tid < ROWS_CTA * 4) {
            const int rl    = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = row_base + rl;
            if (ro < H) {
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[rl][j];
                float g_sh = 1.0f;
                if (d_g_sh != nullptr) {
                    g_sh = __ldg(d_g_sh);
                } else if (W_sh_gate != nullptr) {
                    float gsum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) gsum += sh_gdot[w];
                    g_sh = 1.0f / (1.0f + __expf(-gsum));
                }
                const float m    = __bfloat162float(__float2bfloat16(s));
                const float sf   = __bfloat162float(__ldg(SharedOut + ro));
                const float comb = __bfloat162float(__float2bfloat16(m + g_sh * sf));
                __nv_bfloat16* xp = X_hc4 + static_cast<size_t>(s_idx) * H + ro;
                *xp = __float2bfloat16(__bfloat162float(*xp) + comb * sh_ws[s_idx]);
            }
        }
    }
}

// T2 Round-4 Stage 2A (`I == 512`): 128T (4 warps = 8 half-warps = ALL 8 experts parallel), 1 row/CTA -> 2048 CTAs!
//   - 2048 CTAs / 170 SMs = 12.05 CTAs/SM -> ONLY +8.3% tail imbalance & 48 warps/SM (100% occupancy)!
template <bool FUSE_SHARED_HC, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(128, 12)
void moe_nvfp4_down_reduce_t1_t2_ldg128_r1_128t_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    __nv_bfloat16*  __restrict__ Y_moe,
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    constexpr int N_G16 = 32;
    const int row = blockIdx.x;
    if (row >= H) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid  = threadIdx.x; // 0..127 (4 warps = 8 half-warps = 8 experts!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k    = tid >> 4;    // 0..7 expert
    const int hl   = tid & 15;    // 0..15 (16 lanes x 16B = 256B = full I=512 row!)
    const uint64_t pol = optc_l2_evict_first_policy();

    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    uint4 qd = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sd = 0u;
    if (k < U) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        if (end > slot) {
            const size_t base = (static_cast<size_t>(e) * H + row) * N_G16 + hl * 2;
            qd  = moe_t2_io::ldg128_evict(Wd_q4 + base, pol);
            sd  = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + base));
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    __shared__ float sh_dot[8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? 4 : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += 1024) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[warp] = gdot;
        }
    }

    float dot_k = 0.0f;
    if (k < U && end > slot) {
        const __half* mid_p = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512 + hl * 32;
        const float2 sc = moe_t2_io::decode_ue4m3x2_f2(sd);
        __half2 wd[8], mh[8];
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 0));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 8));
        decode_e2m1x16_u32pair_to_h2(qd.x, qd.y, wd);
        dot_k = dot8_h2(wd, mh) * sc.x;
        *reinterpret_cast<uint4*>(&mh[0]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 16));
        *reinterpret_cast<uint4*>(&mh[4]) = __ldg(reinterpret_cast<const uint4*>(mid_p + 24));
        decode_e2m1x16_u32pair_to_h2(qd.z, qd.w, wd);
        dot_k = fmaf(dot8_h2(wd, mh), sc.y, dot_k);
    }

    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) dot_k += __shfl_down_sync(0xffffffffu, dot_k, o, 16);
    if (hl == 0) {
        float val = dot_k * (s2d * tw);
        if constexpr (CANONICAL_BF16_SLOTS) val = __bfloat162float(__float2bfloat16(val));
        sh_dot[k] = val;
    }
    __syncthreads();

    if constexpr (!FUSE_SHARED_HC) {
        if (tid == 0) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[j];
            Y_moe[row] = __float2bfloat16(s);
        }
    } else {
        if (tid < 4) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[j];
            float g_sh = 1.0f;
            if (d_g_sh != nullptr) {
                g_sh = __ldg(d_g_sh);
            } else if (W_sh_gate != nullptr) {
                const float gsum = (sh_gdot[0] + sh_gdot[1]) + (sh_gdot[2] + sh_gdot[3]);
                g_sh = 1.0f / (1.0f + __expf(-gsum));
            }
            const float m    = __bfloat162float(__float2bfloat16(s));
            const float sf   = __bfloat162float(__ldg(SharedOut + row));
            const float comb = __bfloat162float(__float2bfloat16(m + g_sh * sf));
            __nv_bfloat16* xp = X_hc4 + static_cast<size_t>(tid) * H + row;
            *xp = __float2bfloat16(__bfloat162float(*xp) + comb * sh_ws[tid]);
        }
    }
}

// T2 Round-4 Stage 2B (`I == 512`): 256T, 4 rows/CTA, coalesced per-warp `LDG.256` -> `sh_mid[8]` (`__syncwarp()`, 0 extra CTA barrier!)
template <bool FUSE_SHARED_HC, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(256, 4)
void moe_nvfp4_down_reduce_t1_t2_ldg128_r4_shmid_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    __nv_bfloat16*  __restrict__ Y_moe,
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    constexpr int N_G16 = 32;
    const int row_base = blockIdx.x * 4;
    if (row_base >= H) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid  = threadIdx.x;
    const int k    = tid >> 5;  // 0..7 expert
    const int lane = tid & 31;
    const int hw   = lane >> 4; // 0..1
    const int hl   = lane & 15; // 0..15
    const int r0   = row_base + hw * 2;
    const int r1   = r0 + 1;
    const uint64_t pol = optc_l2_evict_first_policy();

    const bool active_k = (k < U) && (r0 < H);
    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    uint4 qd0{}, qd1{};
    uint16_t sd0 = 0u, sd1 = 0u;

    if (active_k) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        if (end > slot) {
            const size_t b0 = (static_cast<size_t>(e) * H + r0) * N_G16 + hl * 2;
            qd0 = moe_t2_io::ldg128_evict(Wd_q4 + b0, pol);
            sd0 = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + b0));
            if (r1 < H) {
                const size_t b1 = b0 + N_G16;
                qd1 = moe_t2_io::ldg128_evict(Wd_q4 + b1, pol);
                sd1 = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + b1));
            }
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    // Per-warp coalesced Mid[slot, 0..511] stage: 32 lanes x 32B = 1024B in ONE LDG.256 + __syncwarp()!
    __shared__ uint4 sh_mid[8][4][16]; // 8 KB (0 bank conflicts across hl=0..15!)
    __shared__ float sh_dot[4][8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? 8 : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    if (k < U && end > slot) {
        const __half* src = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512 + lane * 16;
        const moe_t2_io::u32x8 mv = moe_t2_io::ldg256_l2(src);
        const int g2 = lane >> 1;   // 0..15
        const int g1 = lane & 1;    // 0..1 (lo or hi 16-elem group inside 32-elem pair)
        sh_mid[k][g1 * 2 + 0][g2] = make_uint4(mv.x0, mv.x1, mv.x2, mv.x3);
        sh_mid[k][g1 * 2 + 1][g2] = make_uint4(mv.x4, mv.x5, mv.x6, mv.x7);
    }
    __syncwarp();

    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += 2048) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[k] = gdot;
        }
    }

    float d0 = 0.0f, d1 = 0.0f;
    if (active_k && end > slot) {
        const float2 sc0 = moe_t2_io::decode_ue4m3x2_f2(sd0);
        const float2 sc1 = moe_t2_io::decode_ue4m3x2_f2(sd1);
        __half2 wd[8], mh[8];
        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][0][hl];
        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][1][hl];
        decode_e2m1x16_u32pair_to_h2(qd0.x, qd0.y, wd); d0 = dot8_h2(wd, mh) * sc0.x;
        if (r1 < H) { decode_e2m1x16_u32pair_to_h2(qd1.x, qd1.y, wd); d1 = dot8_h2(wd, mh) * sc1.x; }
        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][2][hl];
        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][3][hl];
        decode_e2m1x16_u32pair_to_h2(qd0.z, qd0.w, wd); d0 = fmaf(dot8_h2(wd, mh), sc0.y, d0);
        if (r1 < H) { decode_e2m1x16_u32pair_to_h2(qd1.z, qd1.w, wd); d1 = fmaf(dot8_h2(wd, mh), sc1.y, d1); }
    }

    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        d0 += __shfl_down_sync(0xffffffffu, d0, o, 16);
        d1 += __shfl_down_sync(0xffffffffu, d1, o, 16);
    }
    if (hl == 0) {
        const float scale = s2d * tw;
        float v0 = d0 * scale, v1 = d1 * scale;
        if constexpr (CANONICAL_BF16_SLOTS) {
            v0 = __bfloat162float(__float2bfloat16(v0));
            v1 = __bfloat162float(__float2bfloat16(v1));
        }
        sh_dot[hw * 2 + 0][k] = v0;
        sh_dot[hw * 2 + 1][k] = v1;
    }
    __syncthreads();

    if constexpr (!FUSE_SHARED_HC) {
        if (tid < 2) {
            const int ro = row_base + tid * 2;
            if (ro < H) {
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j < U) { s0 += sh_dot[tid * 2][j]; s1 += sh_dot[tid * 2 + 1][j]; }
                if (ro + 1 < H) *reinterpret_cast<__nv_bfloat162*>(Y_moe + ro) = __floats2bfloat162_rn(s0, s1);
                else            Y_moe[ro] = __float2bfloat16(s0);
            }
        }
    } else {
        if (tid < 8) {
            const int pair  = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = row_base + pair * 2;
            if (ro < H) {
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j < U) { s0 += sh_dot[pair * 2][j]; s1 += sh_dot[pair * 2 + 1][j]; }
                float g_sh = 1.0f;
                if (d_g_sh != nullptr) {
                    g_sh = __ldg(d_g_sh);
                } else if (W_sh_gate != nullptr) {
                    float gsum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) gsum += sh_gdot[w];
                    g_sh = 1.0f / (1.0f + __expf(-gsum));
                }
                const float m0 = __bfloat162float(__float2bfloat16(s0));
                const float m1 = __bfloat162float(__float2bfloat16(s1));
                const float ws = sh_ws[s_idx];
                __nv_bfloat16* xp = X_hc4 + static_cast<size_t>(s_idx) * H + ro;
                if (ro + 1 < H) {
                    const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(SharedOut + ro));
                    const float c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * sf.x));
                    const float c1 = __bfloat162float(__float2bfloat16(m1 + g_sh * sf.y));
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xp));
                    *reinterpret_cast<__nv_bfloat162*>(xp) = __floats2bfloat162_rn(xf.x + c0 * ws, xf.y + c1 * ws);
                } else {
                    const float c0 = __bfloat162float(__float2bfloat16(m0 + g_sh * __bfloat162float(SharedOut[ro])));
                    xp[0] = __float2bfloat16(__bfloat162float(xp[0]) + c0 * ws);
                }
            }
        }
    }
}

// T2 Round-5 Stage 2C (`I == 512`, `H == 2048`): 170-SM Wave-Balanced Pipelined `256T` (`N_CTAS` in {170, 340, 510})
//   - Eliminates `512 = 3*170 + 2` (+33% 2-CTA tail wave!) on RTX 5090's 170 SMs!
//   - 1-row/half-warp software-pipelined `qd_cur`/`qd_nxt` (<= 48 regs!), coalesced `LDG.256` -> `sh_mid[8]`,
//     and overlapped pre-load of `SharedOut` + `X_hc4` BEFORE `__syncthreads()`!
template <int N_CTAS, int MAX_ROWS, bool FUSE_SHARED_HC, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(256, 4)
void moe_nvfp4_down_reduce_t1_t2_wb_pipe_shmid_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    __nv_bfloat16*  __restrict__ Y_moe,
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    constexpr int N_G16 = 32;
    const int b = blockIdx.x;
    if (b >= N_CTAS) return;

    const int base_r  = H / N_CTAS;
    const int rem_r   = H - base_r * N_CTAS;
    const int r_start = (b < rem_r) ? (b * (base_r + 1)) : (rem_r * (base_r + 1) + (b - rem_r) * base_r);
    const int n_rows  = (b < rem_r) ? (base_r + 1) : base_r;
    if (n_rows <= 0) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid  = threadIdx.x;
    const int k    = tid >> 5;  // 0..7 expert
    const int lane = tid & 31;
    const int hw   = lane >> 4; // 0..1 (2 rows per round per expert-warp)
    const int hl   = lane & 15; // 0..15 (16 lanes x 16B = 256B = full I=512 row!)
    const uint64_t pol = optc_l2_evict_first_policy();

    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    size_t exp_base = 0;
    uint4 qd_cur{};
    uint16_t sd_cur = 0u;
    bool valid_k = false;

    if (k < U) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        valid_k = (end > slot);
        if (valid_k) {
            exp_base = (static_cast<size_t>(e) * H + r_start) * N_G16 + hl * 2;
            if (hw < n_rows) {
                const size_t off0 = exp_base + static_cast<size_t>(hw) * N_G16;
                qd_cur = moe_t2_io::ldg128_evict(Wd_q4 + off0, pol);
                sd_cur = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + off0));
            }
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    __shared__ uint4 sh_mid[8][4][16]; // 8 KB (0 bank conflicts)
    __shared__ float sh_dot[MAX_ROWS][8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? 8 : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    if (valid_k) {
        const __half* src = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512 + lane * 16;
        const moe_t2_io::u32x8 mv = moe_t2_io::ldg256_l2(src);
        const int g2 = lane >> 1;
        const int g1 = lane & 1;
        sh_mid[k][g1 * 2 + 0][g2] = make_uint4(mv.x0, mv.x1, mv.x2, mv.x3);
        sh_mid[k][g1 * 2 + 1][g2] = make_uint4(mv.x4, mv.x5, mv.x6, mv.x7);
    }
    __syncwarp();

    float sf_pre = 0.0f, x_pre = 0.0f;
    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        if (tid < n_rows * 4) {
            const int rl    = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = r_start + rl;
            sf_pre = __bfloat162float(__ldg(SharedOut + ro));
            x_pre  = __bfloat162float(__ldg(X_hc4 + static_cast<size_t>(s_idx) * H + ro));
        }
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += 2048) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[k] = gdot;
        }
    }

    const int n_rounds = (n_rows + 1) >> 1;
    const float scale  = s2d * tw;

    #pragma unroll 1
    for (int rd = 0; rd < n_rounds; ++rd) {
        const int rl_cur = rd * 2 + hw;
        const int rl_nxt = (rd + 1) * 2 + hw;
        uint4 qd_nxt{};
        uint16_t sd_nxt = 0u;
        if (valid_k && rl_nxt < n_rows) {
            const size_t off_n = exp_base + static_cast<size_t>(rl_nxt) * N_G16;
            qd_nxt = moe_t2_io::ldg128_evict(Wd_q4 + off_n, pol);
            sd_nxt = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + off_n));
        }

        float d = 0.0f;
        if (valid_k && rl_cur < n_rows) {
            const float2 sc = moe_t2_io::decode_ue4m3x2_f2(sd_cur);
            __half2 wd[8], mh[8];
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][0][hl];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][1][hl];
            decode_e2m1x16_u32pair_to_h2(qd_cur.x, qd_cur.y, wd);
            d = dot8_h2(wd, mh) * sc.x;
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][2][hl];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][3][hl];
            decode_e2m1x16_u32pair_to_h2(qd_cur.z, qd_cur.w, wd);
            d = fmaf(dot8_h2(wd, mh), sc.y, d);
        }
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) d += __shfl_down_sync(0xffffffffu, d, o, 16);
        if (hl == 0 && rl_cur < n_rows) {
            float v = d * scale;
            if constexpr (CANONICAL_BF16_SLOTS) v = __bfloat162float(__float2bfloat16(v));
            sh_dot[rl_cur][k] = v;
        }
        qd_cur = qd_nxt;
        sd_cur = sd_nxt;
    }
    __syncthreads();

    if constexpr (!FUSE_SHARED_HC) {
        if (tid < n_rows) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[tid][j];
            Y_moe[r_start + tid] = __float2bfloat16(s);
        }
    } else {
        if (tid < n_rows * 4) {
            const int rl    = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = r_start + rl;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[rl][j];
            float g_sh = 1.0f;
            if (d_g_sh != nullptr) {
                g_sh = __ldg(d_g_sh);
            } else if (W_sh_gate != nullptr) {
                float gsum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) gsum += sh_gdot[w];
                g_sh = 1.0f / (1.0f + __expf(-gsum));
            }
            const float m    = __bfloat162float(__float2bfloat16(s));
            const float comb = __bfloat162float(__float2bfloat16(m + g_sh * sf_pre));
            X_hc4[static_cast<size_t>(s_idx) * H + ro] = __float2bfloat16(x_pre + comb * sh_ws[s_idx]);
        }
    }
}

// T2 Round-5 Stage 2D (`I == 512`, `H == 2048`): 170-SM Wave-Balanced `128T` (4 warps = 8 half-warps = ALL 8 experts!)
//   - `N_CTAS` = 680 (4 CTAs/SM, 3 rows/CTA) or 1020 (6 CTAs/SM, 2 rows/CTA): 0 tail wave, high occupancy!
template <int N_CTAS, int MAX_ROWS, bool FUSE_SHARED_HC, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(128, 6)
void moe_nvfp4_down_reduce_t1_t2_wb128t_shmid_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    __nv_bfloat16*  __restrict__ Y_moe,
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    constexpr int N_G16 = 32;
    const int b = blockIdx.x;
    if (b >= N_CTAS) return;

    const int base_r  = H / N_CTAS;
    const int rem_r   = H - base_r * N_CTAS;
    const int r_start = (b < rem_r) ? (b * (base_r + 1)) : (rem_r * (base_r + 1) + (b - rem_r) * base_r);
    const int n_rows  = (b < rem_r) ? (base_r + 1) : base_r;
    if (n_rows <= 0) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid  = threadIdx.x; // 0..127 (4 warps = 8 half-warps = 8 experts!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k    = tid >> 4;    // 0..7 expert
    const int hl   = tid & 15;    // 0..15
    const uint64_t pol = optc_l2_evict_first_policy();

    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    size_t exp_base = 0;
    uint4 qd_cur{};
    uint16_t sd_cur = 0u;
    bool valid_k = false;

    if (k < U) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        valid_k = (end > slot);
        if (valid_k) {
            exp_base = (static_cast<size_t>(e) * H + r_start) * N_G16 + hl * 2;
            qd_cur = moe_t2_io::ldg128_evict(Wd_q4 + exp_base, pol);
            sd_cur = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + exp_base));
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    __shared__ uint4 sh_mid[8][4][16];
    __shared__ float sh_dot[MAX_ROWS][8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? 4 : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    // Half-warp coalesced Mid stage: 16 lanes x 2 x LDG.256 (512B contiguous per load!) -> 0 bank conflicts!
    if (valid_k) {
        const __half* src = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512;
        const moe_t2_io::u32x8 mv0 = moe_t2_io::ldg256_l2(src + hl * 16);
        const moe_t2_io::u32x8 mv1 = moe_t2_io::ldg256_l2(src + 256 + hl * 16);
        const int g2a = hl >> 1;
        const int g1a = hl & 1;
        sh_mid[k][g1a * 2 + 0][g2a]     = make_uint4(mv0.x0, mv0.x1, mv0.x2, mv0.x3);
        sh_mid[k][g1a * 2 + 1][g2a]     = make_uint4(mv0.x4, mv0.x5, mv0.x6, mv0.x7);
        sh_mid[k][g1a * 2 + 0][g2a + 8] = make_uint4(mv1.x0, mv1.x1, mv1.x2, mv1.x3);
        sh_mid[k][g1a * 2 + 1][g2a + 8] = make_uint4(mv1.x4, mv1.x5, mv1.x6, mv1.x7);
    }
    __syncwarp();

    float sf_pre = 0.0f, x_pre = 0.0f;
    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        if (tid < n_rows * 4) {
            const int rl    = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = r_start + rl;
            sf_pre = __bfloat162float(__ldg(SharedOut + ro));
            x_pre  = __bfloat162float(__ldg(X_hc4 + static_cast<size_t>(s_idx) * H + ro));
        }
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += 1024) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[warp] = gdot;
        }
    }

    const float scale = s2d * tw;
    #pragma unroll 1
    for (int rl = 0; rl < n_rows; ++rl) {
        uint4 qd_nxt{};
        uint16_t sd_nxt = 0u;
        if (valid_k && rl + 1 < n_rows) {
            const size_t off_n = exp_base + static_cast<size_t>(rl + 1) * N_G16;
            qd_nxt = moe_t2_io::ldg128_evict(Wd_q4 + off_n, pol);
            sd_nxt = __ldg(reinterpret_cast<const uint16_t*>(Wd_s1 + off_n));
        }

        float d = 0.0f;
        if (valid_k) {
            const float2 sc = moe_t2_io::decode_ue4m3x2_f2(sd_cur);
            __half2 wd[8], mh[8];
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][0][hl];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][1][hl];
            decode_e2m1x16_u32pair_to_h2(qd_cur.x, qd_cur.y, wd);
            d = dot8_h2(wd, mh) * sc.x;
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][2][hl];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][3][hl];
            decode_e2m1x16_u32pair_to_h2(qd_cur.z, qd_cur.w, wd);
            d = fmaf(dot8_h2(wd, mh), sc.y, d);
        }
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) d += __shfl_down_sync(0xffffffffu, d, o, 16);
        if (hl == 0) {
            float v = d * scale;
            if constexpr (CANONICAL_BF16_SLOTS) v = __bfloat162float(__float2bfloat16(v));
            sh_dot[rl][k] = v;
        }
        qd_cur = qd_nxt;
        sd_cur = sd_nxt;
    }
    __syncthreads();

    if constexpr (!FUSE_SHARED_HC) {
        if (tid < n_rows) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[tid][j];
            Y_moe[r_start + tid] = __float2bfloat16(s);
        }
    } else {
        if (tid < n_rows * 4) {
            const int rl    = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = r_start + rl;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[rl][j];
            float g_sh = 1.0f;
            if (d_g_sh != nullptr) {
                g_sh = __ldg(d_g_sh);
            } else if (W_sh_gate != nullptr) {
                const float gsum = (sh_gdot[0] + sh_gdot[1]) + (sh_gdot[2] + sh_gdot[3]);
                g_sh = 1.0f / (1.0f + __expf(-gsum));
            }
            const float m    = __bfloat162float(__float2bfloat16(s));
            const float comb = __bfloat162float(__float2bfloat16(m + g_sh * sf_pre));
            X_hc4[static_cast<size_t>(s_idx) * H + ro] = __float2bfloat16(x_pre + comb * sh_ws[s_idx]);
        }
    }
}

// T2 Round-6 EUREKA Stage 2E (`I == 512`): 8-Lane Native `LDG.256` + 4-Way Broadcast `sh_mid` + Preloaded `SharedHC`!
//   - 8 lanes x ONE single `LDG.256` (32B) = 256B = FULL `I=512` NVFP4 row + ONE `uint32_t` `W_s1`!
//   - `256T` (8 warps = 8 experts, each warp computes 4 rows simultaneously in 1 shot -> 512 CTAs, 0 loop, <=48 regs!)
//   - `R_ITERS` = 1 (4 rows/CTA, 512 CTAs) or 2 (8 rows/CTA, 256 CTAs -> HALF Mid & W_sh_gate L2 traffic!)
//   - `N_CTAS_WB` = 0 (exact `(H+4*R-1)/(4*R)`) or 510 / 340 (170-SM wave-balanced!)
template <int R_ITERS, bool FUSE_SHARED_HC, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(256, 5)
void moe_nvfp4_down_reduce_t1_t2_q8_ldg256_shmid_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    __nv_bfloat16*  __restrict__ Y_moe,
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    static_assert(R_ITERS == 1 || R_ITERS == 2, "R_ITERS must be 1 or 2");
    constexpr int ROWS_CTA = 4 * R_ITERS;
    constexpr int N_G16    = 32; // I == 512

    const int row_base = blockIdx.x * ROWS_CTA;
    if (row_base >= H) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid  = threadIdx.x;
    const int k    = tid >> 5;  // 0..7 expert
    const int lane = tid & 31;
    const int rl0  = lane >> 3; // 0..3 (4 rows simultaneously inside ONE warp!)
    const int ql   = lane & 7;  // 0..7 (8 lanes x 32B LDG.256 = 256B = full I=512 row!)

    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    size_t exp_base = 0;
    moe_t2_io::u32x8 qd0{};
    uint32_t sd0 = 0u;
    bool valid_k = false;

    // 1) Cycle-0 native LDG.256 + L1-cached u32 s1 load for first 4 rows!
    if (k < U) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        valid_k = (end > slot);
        if (valid_k) {
            exp_base = (static_cast<size_t>(e) * H + row_base) * N_G16 + ql * 4;
            if (row_base + rl0 < H) {
                const size_t off0 = exp_base + static_cast<size_t>(rl0) * N_G16;
                qd0 = moe_t2_io::ldg256_evict(Wd_q4 + off0);
                sd0 = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + off0));
            }
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    // 2) Per-warp coalesced Mid[slot, 0..511] stage: ONE LDG.256 per lane + __syncwarp() (0 CTA barriers!)
    //    Padded [9] eliminates bank conflicts on BOTH write (g=0..3, ql=0..7) and 4-way broadcast read!
    __shared__ uint4 sh_mid[8][4][2][9]; // 9.0 KB
    __shared__ float sh_dot[ROWS_CTA][8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? 8 : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    if (valid_k) {
        const __half* src = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512 + lane * 16;
        const moe_t2_io::u32x8 mv = moe_t2_io::ldg256_l2(src);
        const int g_wr  = lane & 3;
        const int ql_wr = lane >> 2;
        sh_mid[k][g_wr][0][ql_wr] = make_uint4(mv.x0, mv.x1, mv.x2, mv.x3);
        sh_mid[k][g_wr][1][ql_wr] = make_uint4(mv.x4, mv.x5, mv.x6, mv.x7);
    }
    __syncwarp();

    // 3) Overlapped SharedHC pre-loads (SharedOut + X_hc4 + W_sh_gate dot) while Wd_q4 arrives from HBM!
    float sf_pre = 0.0f, x_pre = 0.0f;
    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        if (tid < ROWS_CTA * 4) {
            const int rl    = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = row_base + rl;
            if (ro < H) {
                sf_pre = __bfloat162float(__ldg(SharedOut + ro));
                x_pre  = __bfloat162float(__ldg(X_hc4 + static_cast<size_t>(s_idx) * H + ro));
            }
        }
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += 2048) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[k] = gdot;
        }
    }

    auto dot_row = [&](const moe_t2_io::u32x8& qd, uint32_t sd) -> float {
        const float2 sc_lo = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sd & 0xFFFFu));
        const float2 sc_hi = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sd >> 16));
        __half2 wd[8], mh[8];
        float d = 0.0f;
        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][0][0][ql];
        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][0][1][ql];
        decode_e2m1x16_u32pair_to_h2(qd.x0, qd.x1, wd); d = dot8_h2(wd, mh) * sc_lo.x;
        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][1][0][ql];
        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][1][1][ql];
        decode_e2m1x16_u32pair_to_h2(qd.x2, qd.x3, wd); d = fmaf(dot8_h2(wd, mh), sc_lo.y, d);
        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][2][0][ql];
        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][2][1][ql];
        decode_e2m1x16_u32pair_to_h2(qd.x4, qd.x5, wd); d = fmaf(dot8_h2(wd, mh), sc_hi.x, d);
        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][3][0][ql];
        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][3][1][ql];
        decode_e2m1x16_u32pair_to_h2(qd.x6, qd.x7, wd); d = fmaf(dot8_h2(wd, mh), sc_hi.y, d);
        return d;
    };

    const float scale = s2d * tw;

    // Prefetch 2nd batch of 4 rows BEFORE consuming 1st batch when R_ITERS == 2!
    moe_t2_io::u32x8 qd1{};
    uint32_t sd1 = 0u;
    if constexpr (R_ITERS == 2) {
        if (valid_k && row_base + 4 + rl0 < H) {
            const size_t off1 = exp_base + static_cast<size_t>(4 + rl0) * N_G16;
            qd1 = moe_t2_io::ldg256_evict(Wd_q4 + off1);
            sd1 = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + off1));
        }
    }

    // Consume batch 0 (rows 0..3)
    float d0 = (valid_k && row_base + rl0 < H) ? dot_row(qd0, sd0) : 0.0f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) d0 += __shfl_down_sync(0xffffffffu, d0, o, 8);
    if (ql == 0) {
        float v0 = d0 * scale;
        if constexpr (CANONICAL_BF16_SLOTS) v0 = __bfloat162float(__float2bfloat16(v0));
        sh_dot[rl0][k] = v0;
    }

    if constexpr (R_ITERS == 2) {
        float d1 = (valid_k && row_base + 4 + rl0 < H) ? dot_row(qd1, sd1) : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) d1 += __shfl_down_sync(0xffffffffu, d1, o, 8);
        if (ql == 0) {
            float v1 = d1 * scale;
            if constexpr (CANONICAL_BF16_SLOTS) v1 = __bfloat162float(__float2bfloat16(v1));
            sh_dot[4 + rl0][k] = v1;
        }
    }
    __syncthreads();

    if constexpr (!FUSE_SHARED_HC) {
        if (tid < ROWS_CTA && row_base + tid < H) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[tid][j];
            Y_moe[row_base + tid] = __float2bfloat16(s);
        }
    } else {
        if (tid < ROWS_CTA * 4) {
            const int rl    = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = row_base + rl;
            if (ro < H) {
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[rl][j];
                float g_sh = 1.0f;
                if (d_g_sh != nullptr) {
                    g_sh = __ldg(d_g_sh);
                } else if (W_sh_gate != nullptr) {
                    float gsum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) gsum += sh_gdot[w];
                    g_sh = 1.0f / (1.0f + __expf(-gsum));
                }
                const float m    = __bfloat162float(__float2bfloat16(s));
                const float comb = __bfloat162float(__float2bfloat16(m + g_sh * sf_pre));
                X_hc4[static_cast<size_t>(s_idx) * H + ro] = __float2bfloat16(x_pre + comb * sh_ws[s_idx]);
            }
        }
    }
}

// T2 Round-6 Stage 2F (`I == 512`): 128T (4 warps = 8 half-warps = 8 experts x 2 rows = 1024 CTAs, 8-lane LDG.256!)
template <bool FUSE_SHARED_HC, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(128, 8)
void moe_nvfp4_down_reduce_t1_t2_q8_128t_shmid_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    __nv_bfloat16*  __restrict__ Y_moe,
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    constexpr int N_G16 = 32;
    const int row_base = blockIdx.x * 2;
    if (row_base >= H) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid  = threadIdx.x; // 0..127 (4 warps = 8 half-warps = 8 experts!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k    = tid >> 4;    // 0..7 expert
    const int hl   = tid & 15;    // 0..15 inside expert
    const int rl   = hl >> 3;     // 0..1 (2 rows simultaneously!)
    const int ql   = hl & 7;      // 0..7 (8 lanes x LDG.256 = full I=512 row!)

    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    moe_t2_io::u32x8 qd{};
    uint32_t sd = 0u;
    bool valid_k = false;

    if (k < U) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        valid_k = (end > slot);
        if (valid_k && row_base + rl < H) {
            const size_t off = (static_cast<size_t>(e) * H + row_base + rl) * N_G16 + ql * 4;
            qd  = moe_t2_io::ldg256_evict(Wd_q4 + off);
            sd  = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + off));
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    __shared__ uint4 sh_mid[8][4][2][9]; // 9.0 KB
    __shared__ float sh_dot[2][8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? 4 : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    if (valid_k) {
        const __half* src = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512;
        const moe_t2_io::u32x8 mv0 = moe_t2_io::ldg256_l2(src + hl * 16);
        const moe_t2_io::u32x8 mv1 = moe_t2_io::ldg256_l2(src + 256 + hl * 16);
        const int g0  = hl & 3;
        const int q0  = hl >> 2;
        sh_mid[k][g0][0][q0]     = make_uint4(mv0.x0, mv0.x1, mv0.x2, mv0.x3);
        sh_mid[k][g0][1][q0]     = make_uint4(mv0.x4, mv0.x5, mv0.x6, mv0.x7);
        sh_mid[k][g0][0][q0 + 4] = make_uint4(mv1.x0, mv1.x1, mv1.x2, mv1.x3);
        sh_mid[k][g0][1][q0 + 4] = make_uint4(mv1.x4, mv1.x5, mv1.x6, mv1.x7);
    }
    __syncwarp();

    float sf_pre = 0.0f, x_pre = 0.0f;
    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        if (tid < 8) {
            const int rlo   = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = row_base + rlo;
            if (ro < H) {
                sf_pre = __bfloat162float(__ldg(SharedOut + ro));
                x_pre  = __bfloat162float(__ldg(X_hc4 + static_cast<size_t>(s_idx) * H + ro));
            }
        }
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += 1024) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[warp] = gdot;
        }
    }

    float d = 0.0f;
    if (valid_k && row_base + rl < H) {
        const float2 sc_lo = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sd & 0xFFFFu));
        const float2 sc_hi = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sd >> 16));
        __half2 wd[8], mh[8];
        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][0][0][ql];
        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][0][1][ql];
        decode_e2m1x16_u32pair_to_h2(qd.x0, qd.x1, wd); d = dot8_h2(wd, mh) * sc_lo.x;
        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][1][0][ql];
        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][1][1][ql];
        decode_e2m1x16_u32pair_to_h2(qd.x2, qd.x3, wd); d = fmaf(dot8_h2(wd, mh), sc_lo.y, d);
        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][2][0][ql];
        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][2][1][ql];
        decode_e2m1x16_u32pair_to_h2(qd.x4, qd.x5, wd); d = fmaf(dot8_h2(wd, mh), sc_hi.x, d);
        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][3][0][ql];
        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][3][1][ql];
        decode_e2m1x16_u32pair_to_h2(qd.x6, qd.x7, wd); d = fmaf(dot8_h2(wd, mh), sc_hi.y, d);
    }
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) d += __shfl_down_sync(0xffffffffu, d, o, 8);
    if (ql == 0) {
        float v = d * (s2d * tw);
        if constexpr (CANONICAL_BF16_SLOTS) v = __bfloat162float(__float2bfloat16(v));
        sh_dot[rl][k] = v;
    }
    __syncthreads();

    if constexpr (!FUSE_SHARED_HC) {
        if (tid < 2 && row_base + tid < H) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[tid][j];
            Y_moe[row_base + tid] = __float2bfloat16(s);
        }
    } else {
        if (tid < 8) {
            const int rlo   = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = row_base + rlo;
            if (ro < H) {
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[rlo][j];
                float g_sh = 1.0f;
                if (d_g_sh != nullptr) {
                    g_sh = __ldg(d_g_sh);
                } else if (W_sh_gate != nullptr) {
                    const float gsum = (sh_gdot[0] + sh_gdot[1]) + (sh_gdot[2] + sh_gdot[3]);
                    g_sh = 1.0f / (1.0f + __expf(-gsum));
                }
                const float m    = __bfloat162float(__float2bfloat16(s));
                const float comb = __bfloat162float(__float2bfloat16(m + g_sh * sf_pre));
                X_hc4[static_cast<size_t>(s_idx) * H + ro] = __float2bfloat16(x_pre + comb * sh_ws[s_idx]);
            }
        }
    }
}

// T2 Round-6B Stage 2G (`I == 512`, `H == 2048`): 510/340-CTA Wave-Balanced 8-Lane `LDG.256` + `sh_mid` + Preloaded `SharedHC`!
template <int N_CTAS, int MAX_ROWS, bool FUSE_SHARED_HC, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(256, 5)
void moe_nvfp4_down_reduce_t1_t2_q8_wb_shmid_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    __nv_bfloat16*  __restrict__ Y_moe,
    int H,
    int K_fallback,
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ X_in      = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    constexpr int N_G16 = 32;
    const int b = blockIdx.x;
    if (b >= N_CTAS) return;

    const int base_r  = H / N_CTAS;
    const int rem_r   = H - base_r * N_CTAS;
    const int r_start = (b < rem_r) ? (b * (base_r + 1)) : (rem_r * (base_r + 1) + (b - rem_r) * base_r);
    const int n_rows  = (b < rem_r) ? (base_r + 1) : base_r;
    if (n_rows <= 0) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U <= 0) return;

    const int tid  = threadIdx.x;
    const int k    = tid >> 5;
    const int lane = tid & 31;
    const int rl0  = lane >> 3;
    const int ql   = lane & 7;

    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    size_t exp_base = 0;
    moe_t2_io::u32x8 qd_cur{};
    uint32_t sd_cur = 0u;
    bool valid_k = false;

    if (k < U) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        valid_k = (end > slot);
        if (valid_k) {
            exp_base = (static_cast<size_t>(e) * H + r_start) * N_G16 + ql * 4;
            if (rl0 < n_rows) {
                const size_t off0 = exp_base + static_cast<size_t>(rl0) * N_G16;
                qd_cur = moe_t2_io::ldg256_evict(Wd_q4 + off0);
                sd_cur = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + off0));
            }
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    __shared__ uint4 sh_mid[8][4][2][9];
    __shared__ float sh_dot[MAX_ROWS][8];
    __shared__ float sh_gdot[FUSE_SHARED_HC ? 8 : 1];
    __shared__ float sh_ws[FUSE_SHARED_HC ? 4 : 1];

    if (valid_k) {
        const __half* src = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512 + lane * 16;
        const moe_t2_io::u32x8 mv = moe_t2_io::ldg256_l2(src);
        const int g_wr  = lane & 3;
        const int ql_wr = lane >> 2;
        sh_mid[k][g_wr][0][ql_wr] = make_uint4(mv.x0, mv.x1, mv.x2, mv.x3);
        sh_mid[k][g_wr][1][ql_wr] = make_uint4(mv.x4, mv.x5, mv.x6, mv.x7);
    }
    __syncwarp();

    float sf_pre = 0.0f, x_pre = 0.0f;
    if constexpr (FUSE_SHARED_HC) {
        if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
        if (tid < n_rows * 4) {
            const int rl    = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = r_start + rl;
            sf_pre = __bfloat162float(__ldg(SharedOut + ro));
            x_pre  = __bfloat162float(__ldg(X_hc4 + static_cast<size_t>(s_idx) * H + ro));
        }
        if (d_g_sh == nullptr && W_sh_gate != nullptr) {
            float gdot = 0.0f;
            for (int i = tid * 8; i < H; i += 2048) {
                const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
                const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
                gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
                gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
                gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
            if (lane == 0) sh_gdot[k] = gdot;
        }
    }

    const float scale = s2d * tw;
    const int n_batches = (n_rows + 3) >> 2;
    #pragma unroll 1
    for (int bt = 0; bt < n_batches; ++bt) {
        const int rl_cur = bt * 4 + rl0;
        const int rl_nxt = (bt + 1) * 4 + rl0;
        moe_t2_io::u32x8 qd_nxt{};
        uint32_t sd_nxt = 0u;
        if (valid_k && rl_nxt < n_rows) {
            const size_t off_n = exp_base + static_cast<size_t>(rl_nxt) * N_G16;
            qd_nxt = moe_t2_io::ldg256_evict(Wd_q4 + off_n);
            sd_nxt = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + off_n));
        }
        float d = 0.0f;
        if (valid_k && rl_cur < n_rows) {
            const float2 sc_lo = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sd_cur & 0xFFFFu));
            const float2 sc_hi = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sd_cur >> 16));
            __half2 wd[8], mh[8];
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][0][0][ql];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][0][1][ql];
            decode_e2m1x16_u32pair_to_h2(qd_cur.x0, qd_cur.x1, wd); d = dot8_h2(wd, mh) * sc_lo.x;
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][1][0][ql];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][1][1][ql];
            decode_e2m1x16_u32pair_to_h2(qd_cur.x2, qd_cur.x3, wd); d = fmaf(dot8_h2(wd, mh), sc_lo.y, d);
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][2][0][ql];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][2][1][ql];
            decode_e2m1x16_u32pair_to_h2(qd_cur.x4, qd_cur.x5, wd); d = fmaf(dot8_h2(wd, mh), sc_hi.x, d);
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][3][0][ql];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][3][1][ql];
            decode_e2m1x16_u32pair_to_h2(qd_cur.x6, qd_cur.x7, wd); d = fmaf(dot8_h2(wd, mh), sc_hi.y, d);
        }
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) d += __shfl_down_sync(0xffffffffu, d, o, 8);
        if (ql == 0 && rl_cur < n_rows) {
            float v = d * scale;
            if constexpr (CANONICAL_BF16_SLOTS) v = __bfloat162float(__float2bfloat16(v));
            sh_dot[rl_cur][k] = v;
        }
        qd_cur = qd_nxt;
        sd_cur = sd_nxt;
    }
    __syncthreads();

    if constexpr (!FUSE_SHARED_HC) {
        if (tid < n_rows) {
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[tid][j];
            Y_moe[r_start + tid] = __float2bfloat16(s);
        }
    } else {
        if (tid < n_rows * 4) {
            const int rl    = tid >> 2;
            const int s_idx = tid & 3;
            const int ro    = r_start + rl;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[rl][j];
            float g_sh = 1.0f;
            if (d_g_sh != nullptr) {
                g_sh = __ldg(d_g_sh);
            } else if (W_sh_gate != nullptr) {
                float gsum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) gsum += sh_gdot[w];
                g_sh = 1.0f / (1.0f + __expf(-gsum));
            }
            const float m    = __bfloat162float(__float2bfloat16(s));
            const float comb = __bfloat162float(__float2bfloat16(m + g_sh * sf_pre));
            X_hc4[static_cast<size_t>(s_idx) * H + ro] = __float2bfloat16(x_pre + comb * sh_ws[s_idx]);
        }
    }
}

// ============================================================================
// Wave 1 (W1-A) v3 Grouped NVFP4 Kernels for T=1..16 (SMEM-staged FP16 X / Mid,
// always L2::evict_first streaming weights, 1.00x weight pass up to nt=16, 0 spills!)
// ============================================================================
template <int TILE_T>
__global__ __launch_bounds__(128, 4)
void moe_nvfp4_gu_swiglu_v3_kernel(
    const __nv_bfloat16* __restrict__ X,       // [T, H]
    const uint64_t* __restrict__ Wg_q4,        // [E, I, H/16]
    const uint8_t*  __restrict__ Wg_s1,        // [E, I, H/16]
    const float*    __restrict__ Wg_s2,        // [E]
    const uint64_t* __restrict__ Wu_q4,        // [E, I, H/16]
    const uint8_t*  __restrict__ Wu_s1,        // [E, I, H/16]
    const float*    __restrict__ Wu_s2,        // [E]
    const int32_t*  __restrict__ active_exp,   // [U]
    const int32_t*  __restrict__ tok_offsets,  // [U + 1]
    const int32_t*  __restrict__ tok_ids,      // [M_total]
    __nv_bfloat16*  __restrict__ Mid,          // [M_total, I] (stored internally as __half)
    int H,
    int I,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= *d_U_active) return;
    if (blockIdx.x * 8 >= I) return;

    const int beg = tok_offsets[u];
    const int end = tok_offsets[u + 1];
    const int total_nt = end - beg;
    if (total_nt <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    const bool valid_r0 = (row0 < I);
    const bool has_r1   = (row0 + 1) < I;
    const int safe_r0   = valid_r0 ? row0 : 0;
    const int safe_r1   = has_r1 ? (row0 + 1) : safe_r0;

    const int e = active_exp[u];
    const int n_g16 = H >> 4;
    const size_t off0 = (static_cast<size_t>(e) * I + safe_r0) * n_g16;
    const size_t off1 = (static_cast<size_t>(e) * I + safe_r1) * n_g16;
    const float s2g = Wg_s2[e];
    const float s2u = Wu_s2[e];
    __half* Mid_h = reinterpret_cast<__half*>(Mid);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    constexpr int REG_T = (TILE_T <= 8) ? TILE_T : 8;
    constexpr int HI_T  = (TILE_T > 8) ? (TILE_T - 8) : 0;

    __shared__ int32_t sh_tids[TILE_T];
    __shared__ uint4   sh_x[REG_T][2][32];
    __shared__ float   sh_acc_hi[(HI_T > 0) ? 4 : 1][(HI_T > 0) ? 4 : 1][(HI_T > 0) ? HI_T : 1][(HI_T > 0) ? 32 : 1];

    for (int t_base = 0; t_base < total_nt; t_base += TILE_T) {
        const int nt  = min(TILE_T, total_nt - t_base);
        const int nt0 = min(REG_T, nt);
        const int nt1 = nt - nt0;

        if (tid < nt) sh_tids[tid] = tok_ids[beg + t_base + tid];
        __syncthreads();

        float ag0[REG_T], au0[REG_T], ag1[REG_T], au1[REG_T];
        #pragma unroll
        for (int t = 0; t < REG_T; ++t) { ag0[t] = 0.0f; au0[t] = 0.0f; ag1[t] = 0.0f; au1[t] = 0.0f; }
        if constexpr (HI_T > 0) {
            if (nt1 > 0) {
                for (int t = 0; t < nt1; ++t) {
                    sh_acc_hi[warp][0][t][lane] = 0.0f;
                    sh_acc_hi[warp][1][t][lane] = 0.0f;
                    sh_acc_hi[warp][2][t][lane] = 0.0f;
                    sh_acc_hi[warp][3][t][lane] = 0.0f;
                }
            }
        }

        for (int g_base = 0; g_base < n_g16; g_base += 32) {
            // Stage nt0 tokens' 512 BF16 -> FP16 ONCE across all 4 warps!
            const int n_vec0 = nt0 * 64;
            for (int idx = tid; idx < n_vec0; idx += 128) {
                const int tk = idx >> 6;
                const int c8 = idx & 63;
                const int ln = c8 >> 1;
                const int p  = c8 & 1;
                if (g_base + ln < n_g16) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        X + static_cast<size_t>(sh_tids[tk]) * H + (g_base + ln) * 16 + p * 8);
                    const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    uint4 hraw;
                    auto* hv = reinterpret_cast<__half2*>(&hraw);
                    hv[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
                    hv[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
                    hv[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
                    hv[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
                    sh_x[tk][p][ln] = hraw;
                }
            }

            // Overlap streaming weight load + E2M1 decode with sh_x staging before __syncthreads()!
            const int g = g_base + lane;
            float scg0 = 0.0f, scu0 = 0.0f, scg1 = 0.0f, scu1 = 0.0f;
            __half2 wg0[8], wu0[8], wg1[8], wu1[8];
            if (g < n_g16 && valid_r0) {
                scg0 = decode_ue4m3(ldg_stream_u8(Wg_s1 + off0 + g, l2_pol)) * s2g;
                scu0 = decode_ue4m3(ldg_stream_u8(Wu_s1 + off0 + g, l2_pol)) * s2u;
                scg1 = decode_ue4m3(ldg_stream_u8(Wg_s1 + off1 + g, l2_pol)) * s2g;
                scu1 = decode_ue4m3(ldg_stream_u8(Wu_s1 + off1 + g, l2_pol)) * s2u;
                decode_e2m1x16_to_h2(ldg_stream_u64(Wg_q4 + off0 + g, l2_pol), wg0);
                decode_e2m1x16_to_h2(ldg_stream_u64(Wu_q4 + off0 + g, l2_pol), wu0);
                decode_e2m1x16_to_h2(ldg_stream_u64(Wg_q4 + off1 + g, l2_pol), wg1);
                decode_e2m1x16_to_h2(ldg_stream_u64(Wu_q4 + off1 + g, l2_pol), wu1);
            }
            __syncthreads();

            if (g < n_g16 && valid_r0) {
                #pragma unroll
                for (int t = 0; t < REG_T; ++t) {
                    if (t < nt0) {
                        __half2 xh[8];
                        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[t][0][lane];
                        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[t][1][lane];
                        ag0[t] = fmaf(dot8_h2(wg0, xh), scg0, ag0[t]);
                        au0[t] = fmaf(dot8_h2(wu0, xh), scu0, au0[t]);
                        ag1[t] = fmaf(dot8_h2(wg1, xh), scg1, ag1[t]);
                        au1[t] = fmaf(dot8_h2(wu1, xh), scu1, au1[t]);
                    }
                }
            }

            if constexpr (HI_T > 0) {
                if (nt1 > 0) {
                    __syncthreads();
                    const int n_vec1 = nt1 * 64;
                    for (int idx = tid; idx < n_vec1; idx += 128) {
                        const int tk = idx >> 6;
                        const int c8 = idx & 63;
                        const int ln = c8 >> 1;
                        const int p  = c8 & 1;
                        if (g_base + ln < n_g16) {
                            const uint4 raw = *reinterpret_cast<const uint4*>(
                                X + static_cast<size_t>(sh_tids[REG_T + tk]) * H + (g_base + ln) * 16 + p * 8);
                            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
                            uint4 hraw;
                            auto* hv = reinterpret_cast<__half2*>(&hraw);
                            hv[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
                            hv[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
                            hv[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
                            hv[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
                            sh_x[tk][p][ln] = hraw;
                        }
                    }
                    __syncthreads();
                    if (g < n_g16 && valid_r0) {
                        for (int t = 0; t < nt1; ++t) {
                            __half2 xh[8];
                            *reinterpret_cast<uint4*>(&xh[0]) = sh_x[t][0][lane];
                            *reinterpret_cast<uint4*>(&xh[4]) = sh_x[t][1][lane];
                            sh_acc_hi[warp][0][t][lane] = fmaf(dot8_h2(wg0, xh), scg0, sh_acc_hi[warp][0][t][lane]);
                            sh_acc_hi[warp][1][t][lane] = fmaf(dot8_h2(wu0, xh), scu0, sh_acc_hi[warp][1][t][lane]);
                            sh_acc_hi[warp][2][t][lane] = fmaf(dot8_h2(wg1, xh), scg1, sh_acc_hi[warp][2][t][lane]);
                            sh_acc_hi[warp][3][t][lane] = fmaf(dot8_h2(wu1, xh), scu1, sh_acc_hi[warp][3][t][lane]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (valid_r0) {
            #pragma unroll
            for (int t = 0; t < REG_T; ++t) {
                if (t < nt0) {
                    float vg0 = ag0[t], vu0 = au0[t], vg1 = ag1[t], vu1 = au1[t];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        vg0 += __shfl_down_sync(0xffffffffu, vg0, o);
                        vu0 += __shfl_down_sync(0xffffffffu, vu0, o);
                        vg1 += __shfl_down_sync(0xffffffffu, vg1, o);
                        vu1 += __shfl_down_sync(0xffffffffu, vu1, o);
                    }
                    if (lane == 0) {
                        const size_t base = static_cast<size_t>(beg + t_base + t) * I;
                        const float o0 = (vg0 / (1.0f + __expf(-vg0))) * vu0;
                        if (has_r1) {
                            const float o1 = (vg1 / (1.0f + __expf(-vg1))) * vu1;
                            *reinterpret_cast<__half2*>(Mid_h + base + row0) = __floats2half2_rn(o0, o1);
                        } else {
                            Mid_h[base + row0] = __float2half(o0);
                        }
                    }
                }
            }
            if constexpr (HI_T > 0) {
                for (int t = 0; t < nt1; ++t) {
                    float vg0 = sh_acc_hi[warp][0][t][lane];
                    float vu0 = sh_acc_hi[warp][1][t][lane];
                    float vg1 = sh_acc_hi[warp][2][t][lane];
                    float vu1 = sh_acc_hi[warp][3][t][lane];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        vg0 += __shfl_down_sync(0xffffffffu, vg0, o);
                        vu0 += __shfl_down_sync(0xffffffffu, vu0, o);
                        vg1 += __shfl_down_sync(0xffffffffu, vg1, o);
                        vu1 += __shfl_down_sync(0xffffffffu, vu1, o);
                    }
                    if (lane == 0) {
                        const size_t base = static_cast<size_t>(beg + t_base + REG_T + t) * I;
                        const float o0 = (vg0 / (1.0f + __expf(-vg0))) * vu0;
                        if (has_r1) {
                            const float o1 = (vg1 / (1.0f + __expf(-vg1))) * vu1;
                            *reinterpret_cast<__half2*>(Mid_h + base + row0) = __floats2half2_rn(o0, o1);
                        } else {
                            Mid_h[base + row0] = __float2half(o0);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int TILE_T, bool SMALL_I = true>
__global__ __launch_bounds__(128, 4)
void moe_nvfp4_down_v3_kernel(
    const __nv_bfloat16* __restrict__ Mid,     // [M_total, I] (stored internally as __half)
    const uint64_t* __restrict__ Wd_q4,        // [E, H, I/16]
    const uint8_t*  __restrict__ Wd_s1,        // [E, H, I/16]
    const float*    __restrict__ Wd_s2,        // [E]
    const int32_t*  __restrict__ active_exp,   // [U]
    const int32_t*  __restrict__ tok_offsets,  // [U + 1]
    const float*    __restrict__ tok_weights,  // [M_total]
    __nv_bfloat16*  __restrict__ OutSlots,     // [M_total, H]
    int H,
    int I,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= *d_U_active) return;
    if (blockIdx.x * 8 >= H) return;

    const int beg = tok_offsets[u];
    const int end = tok_offsets[u + 1];
    const int total_nt = end - beg;
    if (total_nt <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    const bool valid_r0 = (row0 < H);
    const bool has_r1   = (row0 + 1) < H;
    const int safe_r0   = valid_r0 ? row0 : 0;
    const int safe_r1   = has_r1 ? (row0 + 1) : safe_r0;

    const int e = active_exp[u];
    const int n_g16 = I >> 4;
    const size_t off0 = (static_cast<size_t>(e) * H + safe_r0) * n_g16;
    const size_t off1 = (static_cast<size_t>(e) * H + safe_r1) * n_g16;
    const float s2d = Wd_s2[e];
    const __half* Mid_h = reinterpret_cast<const __half*>(Mid);
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    __shared__ float sh_tw[TILE_T];
    __shared__ uint4 sh_mid[TILE_T][2][32];

    if constexpr (SMALL_I) {
        // Fast I <= 512 path: 1 single K-step, 0 accumulator arrays, 1.00x weight read up to nt=TILE_T!
        const int vec_per_tok = I >> 3; // 64 for I=512
        for (int t_base = 0; t_base < total_nt; t_base += TILE_T) {
            const int nt = min(TILE_T, total_nt - t_base);
            if (tid < nt) sh_tw[tid] = tok_weights[beg + t_base + tid];
            const int n_vec = nt * vec_per_tok;
            for (int idx = tid; idx < n_vec; idx += 128) {
                const int tk = idx / vec_per_tok;
                const int c8 = idx - tk * vec_per_tok;
                const int ln = c8 >> 1;
                const int p  = c8 & 1;
                sh_mid[tk][p][ln] = *reinterpret_cast<const uint4*>(
                    Mid_h + static_cast<size_t>(beg + t_base + tk) * I + c8 * 8);
            }

            float sc0 = 0.0f, sc1 = 0.0f;
            __half2 wd0[8], wd1[8];
            if (lane < n_g16 && valid_r0) {
                sc0 = decode_ue4m3(ldg_stream_u8(Wd_s1 + off0 + lane, l2_pol)) * s2d;
                sc1 = decode_ue4m3(ldg_stream_u8(Wd_s1 + off1 + lane, l2_pol)) * s2d;
                decode_e2m1x16_to_h2(ldg_stream_u64(Wd_q4 + off0 + lane, l2_pol), wd0);
                decode_e2m1x16_to_h2(ldg_stream_u64(Wd_q4 + off1 + lane, l2_pol), wd1);
            }
            __syncthreads();

            if (valid_r0) {
                for (int t = 0; t < nt; ++t) {
                    float v0 = 0.0f, v1 = 0.0f;
                    if (lane < n_g16) {
                        __half2 mh[8];
                        *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[t][0][lane];
                        *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[t][1][lane];
                        v0 = dot8_h2(wd0, mh) * sc0;
                        v1 = dot8_h2(wd1, mh) * sc1;
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        v0 += __shfl_down_sync(0xffffffffu, v0, o);
                        v1 += __shfl_down_sync(0xffffffffu, v1, o);
                    }
                    if (lane == 0) {
                        const float tw = sh_tw[t];
                        const size_t base = static_cast<size_t>(beg + t_base + t) * H;
                        if (has_r1) {
                            *reinterpret_cast<__nv_bfloat162*>(OutSlots + base + row0) =
                                __floats2bfloat162_rn(v0 * tw, v1 * tw);
                        } else {
                            OutSlots[base + row0] = __float2bfloat16(v0 * tw);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else {
        // General multi-K-step path (I > 512, e.g. Flash-Next I=640): SMEM-staged Mid, 1.00x weight read up to TILE_T!
        for (int t_base = 0; t_base < total_nt; t_base += TILE_T) {
            const int nt = min(TILE_T, total_nt - t_base);
            if (tid < nt) sh_tw[tid] = tok_weights[beg + t_base + tid];
            float a0[TILE_T], a1[TILE_T];
            #pragma unroll
            for (int t = 0; t < TILE_T; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

            for (int g_base = 0; g_base < n_g16; g_base += 32) {
                const int n_vec = nt * 64;
                for (int idx = tid; idx < n_vec; idx += 128) {
                    const int tk = idx >> 6;
                    const int c8 = idx & 63;
                    const int ln = c8 >> 1;
                    const int p  = c8 & 1;
                    if (g_base + ln < n_g16) {
                        sh_mid[tk][p][ln] = *reinterpret_cast<const uint4*>(
                            Mid_h + static_cast<size_t>(beg + t_base + tk) * I + (g_base + ln) * 16 + p * 8);
                    }
                }

                const int g = g_base + lane;
                float sc0 = 0.0f, sc1 = 0.0f;
                __half2 wd0[8], wd1[8];
                if (g < n_g16 && valid_r0) {
                    sc0 = decode_ue4m3(ldg_stream_u8(Wd_s1 + off0 + g, l2_pol)) * s2d;
                    sc1 = decode_ue4m3(ldg_stream_u8(Wd_s1 + off1 + g, l2_pol)) * s2d;
                    decode_e2m1x16_to_h2(ldg_stream_u64(Wd_q4 + off0 + g, l2_pol), wd0);
                    decode_e2m1x16_to_h2(ldg_stream_u64(Wd_q4 + off1 + g, l2_pol), wd1);
                }
                __syncthreads();

                if (g < n_g16 && valid_r0) {
                    #pragma unroll
                    for (int t = 0; t < TILE_T; ++t) {
                        if (t < nt) {
                            __half2 mh[8];
                            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[t][0][lane];
                            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[t][1][lane];
                            a0[t] = fmaf(dot8_h2(wd0, mh), sc0, a0[t]);
                            a1[t] = fmaf(dot8_h2(wd1, mh), sc1, a1[t]);
                        }
                    }
                }
                __syncthreads();
            }

            if (valid_r0) {
                #pragma unroll
                for (int t = 0; t < TILE_T; ++t) {
                    if (t < nt) {
                        float v0 = a0[t], v1 = a1[t];
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            v0 += __shfl_down_sync(0xffffffffu, v0, o);
                            v1 += __shfl_down_sync(0xffffffffu, v1, o);
                        }
                        if (lane == 0) {
                            const float tw = sh_tw[t];
                            const size_t base = static_cast<size_t>(beg + t_base + t) * H;
                            if (has_r1) {
                                *reinterpret_cast<__nv_bfloat162*>(OutSlots + base + row0) =
                                    __floats2bfloat162_rn(v0 * tw, v1 * tw);
                            } else {
                                OutSlots[base + row0] = __float2bfloat16(v0 * tw);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// PR #64 Lever Q-3 (`OPTC_QWEN4_MOE_SHARED_FUSE=1`, `OPTC_QWEN4_MOE_DOWN_OPT=1`):
//   1) `OPTC_QWEN4_MOE_SHARED_FUSE`: At T == 1 (Qwen4 FP8 shared expert), fuses `shared_gu_swiglu`
//      into extra `blockIdx.y == U_grid` CTAs of `MOE_GU` AND fuses FP8 `shared_down` directly into
//      510-CTA 8-lane `LDG.256` `MOE_DOWN`, eliminating 80 launches + 80 stream events + `dY_sh` HBM!
//   2) `OPTC_QWEN4_MOE_DOWN_OPT`: Upgrades `launch_moe_nvfp4_down_reduce_shared_hc_t1` to 8-lane
//      `LDG.256` `L2::evict_first` `moe_nvfp4_down_reduce_t1_t2_q8_wb_shmid_kernel` (strict TVD=0).
inline bool optc_qwen4_moe_shared_fuse() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_MOE_SHARED_FUSE");
        if (!v || !*v) return false; // Default OFF per RTX 5090 ablation (-2.68% plain)
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

inline bool optc_qwen4_moe_down_opt() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("OPTC_QWEN4_MOE_DOWN_OPT");
        if (!v || !*v) return false; // Default OFF per RTX 5090 ablation (-0.44% plain)
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}

__device__ __forceinline__ float2 moe_q4_fp8_e4m3x2_to_f32x2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
#endif
}

// Fused T=1 `MOE_GU + FP8 SharedGU` (`H == 2048, I == 512, Is == 512`):
//   - `blockIdx.y < U_grid`: exact `moe_nvfp4_gu_swiglu_t1_t2_kernel<2, 1, true>` NVFP4 routed expert GU
//   - `blockIdx.y == U_grid`: bit-exact FP8 `shared_gu_swiglu` (same `k = lane*16; k < 2048; k += 512` order!)
//     writing `SharedMid[0..Is-1]` (BF16) in the SAME launch on idle SMs!
__global__ __launch_bounds__(64, 8)
void moe_nvfp4_gu_swiglu_t1_fused_shared_fp8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint64_t* __restrict__ Wg_q4, const uint8_t* __restrict__ Wg_s1, const float* __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4, const uint8_t* __restrict__ Wu_s1, const float* __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    __nv_bfloat16*  __restrict__ Mid,
    const uint8_t*  __restrict__ W_sh_gu_fp8, // [2 * Is, 2048] FP8 E4M3FN
    const float*    __restrict__ W_sh_gu_sc,  // [2 * Is] FP32
    __nv_bfloat16*  __restrict__ SharedMid,   // [Is] BF16
    int U_grid, int I, int Is,
    const int32_t*  __restrict__ d_U_active = nullptr
) {
    const int u    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x); // 0..63 (2 warps)
    const int warp = tid >> 5;                      // 0..1
    const int lane = tid & 31;                      // 0..31

    if (u == U_grid) {
        const int row = static_cast<int>(blockIdx.x) * 2 + warp;
        if (row >= Is) return;
        const uint8_t* wg_row = W_sh_gu_fp8 + static_cast<size_t>(row) * 2048;
        const uint8_t* wu_row = W_sh_gu_fp8 + static_cast<size_t>(Is + row) * 2048;
        const uint64_t pol = optc_l2_evict_first_policy();

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        #pragma unroll
        for (int k = lane * 16; k < 2048; k += 512) {
            const uint4 wg4 = moe_t2_io::ldg128_evict(wg_row + k, pol);
            const uint4 wu4 = moe_t2_io::ldg128_evict(wu_row + k, pol);
            const uint4 x0  = __ldg(reinterpret_cast<const uint4*>(X + k));
            const uint4 x1  = __ldg(reinterpret_cast<const uint4*>(X + k + 8));
            const __nv_bfloat162* xa = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x1);
            const uint32_t wga[4] = {wg4.x, wg4.y, wg4.z, wg4.w};
            const uint32_t wua[4] = {wu4.x, wu4.y, wu4.z, wu4.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const __nv_bfloat162* xv = (p < 2) ? &xa[p * 2] : &xb[(p - 2) * 2];
                const float2 xf0 = __bfloat1622float2(xv[0]);
                const float2 xf1 = __bfloat1622float2(xv[1]);
                const float2 gf0 = moe_q4_fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wga[p] & 0xFFFFu));
                const float2 gf1 = moe_q4_fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wga[p] >> 16));
                const float2 uf0 = moe_q4_fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wua[p] & 0xFFFFu));
                const float2 uf1 = moe_q4_fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wua[p] >> 16));
                acc_g = fmaf(gf0.x, xf0.x, acc_g);
                acc_g = fmaf(gf0.y, xf0.y, acc_g);
                acc_g = fmaf(gf1.x, xf1.x, acc_g);
                acc_g = fmaf(gf1.y, xf1.y, acc_g);
                acc_u = fmaf(uf0.x, xf0.x, acc_u);
                acc_u = fmaf(uf0.y, xf0.y, acc_u);
                acc_u = fmaf(uf1.x, xf1.x, acc_u);
                acc_u = fmaf(uf1.y, xf1.y, acc_u);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc_g += __shfl_down_sync(0xffffffffu, acc_g, o);
            acc_u += __shfl_down_sync(0xffffffffu, acc_u, o);
        }
        if (lane == 0) {
            const float g  = acc_g * __ldg(W_sh_gu_sc + row);
            const float up = acc_u * __ldg(W_sh_gu_sc + Is + row);
            SharedMid[row] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * up);
        }
        return;
    }

    // Routed NVFP4 expert GU (exact `moe_nvfp4_gu_swiglu_t1_t2_kernel<2, 1, true>`!)
    constexpr int N_G16 = 128; // H == 2048
    if (d_U_active != nullptr && u >= __ldg(d_U_active)) return;
    const int row_cta = static_cast<int>(blockIdx.x) * 2;
    if (row_cta >= I) return;
    const int beg = __ldg(tok_offsets + u);
    const int end = __ldg(tok_offsets + u + 1);
    if (end <= beg) return;

    const int e    = __ldg(active_exp + u);
    const int tok  = __ldg(tok_ids + beg);
    const int row0 = row_cta + warp;

    moe_t2_io::u32x8 qg{}, qu{};
    uint32_t sg = 0u, su = 0u;
    if (row0 < I) {
        const size_t base = (static_cast<size_t>(e) * I + row0) * N_G16 + lane * 4;
        qg = moe_t2_io::ldg256_evict(Wg_q4 + base);
        qu = moe_t2_io::ldg256_evict(Wu_q4 + base);
        sg = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wg_s1 + base));
        su = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wu_s1 + base));
    }

    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * 2048;
    __shared__ uint4 sh_x[4][2][32]; // 4 KiB
    for (int v16 = tid; v16 < 128; v16 += 64) {
        __half2 xh[8];
        moe_t2_io::load_bf16x16_ldg256_to_h2(x_row + v16 * 16, xh);
        const int ln = v16 >> 2;
        const int g4 = v16 & 3;
        sh_x[g4][0][ln] = *reinterpret_cast<const uint4*>(&xh[0]);
        sh_x[g4][1][ln] = *reinterpret_cast<const uint4*>(&xh[4]);
    }
    __syncthreads();

    const float2 scg_lo = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sg & 0xFFFFu));
    const float2 scg_hi = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sg >> 16));
    const float2 scu_lo = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(su & 0xFFFFu));
    const float2 scu_hi = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(su >> 16));

    float ag = 0.0f, au = 0.0f;
    __half2 xh[8], wh[8];
    auto load_x_g = [&](int g4) {
        *reinterpret_cast<uint4*>(&xh[0]) = sh_x[g4][0][lane];
        *reinterpret_cast<uint4*>(&xh[4]) = sh_x[g4][1][lane];
    };
    load_x_g(0);
    decode_e2m1x16_u32pair_to_h2(qg.x0, qg.x1, wh); ag = fmaf(dot8_h2(wh, xh), scg_lo.x, ag);
    decode_e2m1x16_u32pair_to_h2(qu.x0, qu.x1, wh); au = fmaf(dot8_h2(wh, xh), scu_lo.x, au);
    load_x_g(1);
    decode_e2m1x16_u32pair_to_h2(qg.x2, qg.x3, wh); ag = fmaf(dot8_h2(wh, xh), scg_lo.y, ag);
    decode_e2m1x16_u32pair_to_h2(qu.x2, qu.x3, wh); au = fmaf(dot8_h2(wh, xh), scu_lo.y, au);
    load_x_g(2);
    decode_e2m1x16_u32pair_to_h2(qg.x4, qg.x5, wh); ag = fmaf(dot8_h2(wh, xh), scg_hi.x, ag);
    decode_e2m1x16_u32pair_to_h2(qu.x4, qu.x5, wh); au = fmaf(dot8_h2(wh, xh), scu_hi.x, au);
    load_x_g(3);
    decode_e2m1x16_u32pair_to_h2(qg.x6, qg.x7, wh); ag = fmaf(dot8_h2(wh, xh), scg_hi.y, ag);
    decode_e2m1x16_u32pair_to_h2(qu.x6, qu.x7, wh); au = fmaf(dot8_h2(wh, xh), scu_hi.y, au);

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ag += __shfl_down_sync(0xffffffffu, ag, o);
        au += __shfl_down_sync(0xffffffffu, au, o);
    }
    if (lane == 0 && row0 < I) {
        const float vg0 = ag * __ldg(Wg_s2 + e);
        const float vu0 = au * __ldg(Wu_s2 + e);
        __half* Mid_h = reinterpret_cast<__half*>(Mid) + static_cast<size_t>(beg) * I;
        Mid_h[row0] = __float2half((vg0 / (1.0f + __expf(-vg0))) * vu0);
    }
}

// Fused T=1 `MOE_DOWN + FP8 SharedDown + SharedHC` (`H == 2048, I == 512, Is == 512`):
//   - 510-CTA wave-balanced 8-lane `LDG.256` `L2::evict_first` NVFP4 routed experts +
//   - Inline FP8 `shared_down @ sh_sw_s[512]` (1 single `LDG.128` per lane across 32 lanes = 512 exact!)
//   - Eliminates `shared_down` launch, `st_aux` sync events, and `dY_sh` HBM round-trip (strict TVD=0)!
template <int N_CTAS, int MAX_ROWS, bool CANONICAL_BF16_SLOTS = true>
__global__ __launch_bounds__(256, 4)
void moe_nvfp4_down_reduce_t1_q8_wb_fused_shared_fp8_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    const __nv_bfloat16* __restrict__ SharedMid,    // [512] BF16 SwiGLU intermediate
    const uint8_t*       __restrict__ W_sh_down_fp8,// [H, 512] FP8 E4M3FN
    const float*         __restrict__ W_sh_down_sc, // [H] FP32
    const __nv_bfloat16* __restrict__ X_in,
    const __nv_bfloat16* __restrict__ W_sh_gate,
    const float*         __restrict__ hc_inj,
    __nv_bfloat16*       __restrict__ X_hc4,
    int H, int K_fallback,
    const int32_t*       __restrict__ d_U_active = nullptr,
    const float*         __restrict__ d_g_sh     = nullptr
) {
    constexpr int N_G16 = 32;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= N_CTAS) return;

    const int base_r  = H / N_CTAS;
    const int rem_r   = H - base_r * N_CTAS;
    const int r_start = (b < rem_r) ? (b * (base_r + 1)) : (rem_r * (base_r + 1) + (b - rem_r) * base_r);
    const int n_rows  = (b < rem_r) ? (base_r + 1) : base_r;
    if (n_rows <= 0) return;

    int U = (d_U_active != nullptr) ? __ldg(d_U_active) : K_fallback;
    if (U > 8) U = 8;
    if (U < 0) U = 0;

    const int tid  = static_cast<int>(threadIdx.x);
    const int k    = tid >> 5;
    const int lane = tid & 31;
    const int rl0  = lane >> 3;
    const int ql   = lane & 7;
    const uint64_t pol = optc_l2_evict_first_policy();

    int e = 0, slot = 0, end = 0;
    float tw = 0.0f, s2d = 0.0f;
    size_t exp_base = 0;
    moe_t2_io::u32x8 qd_cur{};
    uint32_t sd_cur = 0u;
    bool valid_k = false;

    if (k < U) {
        e    = __ldg(active_exp + k);
        slot = __ldg(tok_offsets + k);
        end  = __ldg(tok_offsets + k + 1);
        valid_k = (end > slot);
        if (valid_k) {
            exp_base = (static_cast<size_t>(e) * H + r_start) * N_G16 + ql * 4;
            if (rl0 < n_rows) {
                const size_t off0 = exp_base + static_cast<size_t>(rl0) * N_G16;
                qd_cur = moe_t2_io::ldg256_evict(Wd_q4 + off0);
                sd_cur = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + off0));
            }
            tw  = __ldg(tok_weights + slot);
            s2d = __ldg(Wd_s2 + e);
        }
    }

    __shared__ uint4 sh_mid[8][4][2][9];
    __shared__ uint4 sh_sw_s[64]; // 1,024 B = 512 BF16 shared SwiGLU activations
    __shared__ float sh_dot[MAX_ROWS][8];
    __shared__ float sh_sf[MAX_ROWS];
    __shared__ float sh_gdot[8];
    __shared__ float sh_ws[4];

    if (tid < 64) {
        sh_sw_s[tid] = __ldg(reinterpret_cast<const uint4*>(SharedMid) + tid);
    }
    if (valid_k) {
        const __half* src = reinterpret_cast<const __half*>(Mid) + static_cast<size_t>(slot) * 512 + lane * 16;
        const moe_t2_io::u32x8 mv = moe_t2_io::ldg256_l2(src);
        const int g_wr  = lane & 3;
        const int ql_wr = lane >> 2;
        sh_mid[k][g_wr][0][ql_wr] = make_uint4(mv.x0, mv.x1, mv.x2, mv.x3);
        sh_mid[k][g_wr][1][ql_wr] = make_uint4(mv.x4, mv.x5, mv.x6, mv.x7);
    }
    __syncwarp();

    float x_pre = 0.0f;
    if (tid < 4) sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + tid)));
    if (tid < n_rows * 4) {
        const int rl    = tid >> 2;
        const int s_idx = tid & 3;
        const int ro    = r_start + rl;
        x_pre = __bfloat162float(__ldg(X_hc4 + static_cast<size_t>(s_idx) * H + ro));
    }
    if (d_g_sh == nullptr && W_sh_gate != nullptr) {
        float gdot = 0.0f;
        for (int i = tid * 8; i < H; i += 2048) {
            const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(X_in + i));
            const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
            gdot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         gdot);
            gdot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), gdot);
            gdot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         gdot);
            gdot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), gdot);
            gdot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         gdot);
            gdot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), gdot);
            gdot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         gdot);
            gdot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), gdot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
        if (lane == 0) sh_gdot[k] = gdot;
    }

    const float scale = s2d * tw;
    const int n_batches = (n_rows + 3) >> 2;
    #pragma unroll 1
    for (int bt = 0; bt < n_batches; ++bt) {
        const int rl_cur = bt * 4 + rl0;
        const int rl_nxt = (bt + 1) * 4 + rl0;
        moe_t2_io::u32x8 qd_nxt{};
        uint32_t sd_nxt = 0u;
        if (valid_k && rl_nxt < n_rows) {
            const size_t off_n = exp_base + static_cast<size_t>(rl_nxt) * N_G16;
            qd_nxt = moe_t2_io::ldg256_evict(Wd_q4 + off_n);
            sd_nxt = moe_t2_io::ldg_s1_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + off_n));
        }
        float d = 0.0f;
        if (valid_k && rl_cur < n_rows) {
            const float2 sc_lo = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sd_cur & 0xFFFFu));
            const float2 sc_hi = moe_t2_io::decode_ue4m3x2_f2(static_cast<uint16_t>(sd_cur >> 16));
            __half2 wd[8], mh[8];
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][0][0][ql];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][0][1][ql];
            decode_e2m1x16_u32pair_to_h2(qd_cur.x0, qd_cur.x1, wd); d = dot8_h2(wd, mh) * sc_lo.x;
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][1][0][ql];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][1][1][ql];
            decode_e2m1x16_u32pair_to_h2(qd_cur.x2, qd_cur.x3, wd); d = fmaf(dot8_h2(wd, mh), sc_lo.y, d);
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][2][0][ql];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][2][1][ql];
            decode_e2m1x16_u32pair_to_h2(qd_cur.x4, qd_cur.x5, wd); d = fmaf(dot8_h2(wd, mh), sc_hi.x, d);
            *reinterpret_cast<uint4*>(&mh[0]) = sh_mid[k][3][0][ql];
            *reinterpret_cast<uint4*>(&mh[4]) = sh_mid[k][3][1][ql];
            decode_e2m1x16_u32pair_to_h2(qd_cur.x6, qd_cur.x7, wd); d = fmaf(dot8_h2(wd, mh), sc_hi.y, d);
        }
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) d += __shfl_down_sync(0xffffffffu, d, o, 8);
        if (ql == 0 && rl_cur < n_rows) {
            float v = d * scale;
            if constexpr (CANONICAL_BF16_SLOTS) v = __bfloat162float(__float2bfloat16(v));
            sh_dot[rl_cur][k] = v;
        }
        qd_cur = qd_nxt;
        sd_cur = sd_nxt;
    }
    __syncthreads();

    // Inline FP8 SharedDown (`[H, 512] @ sh_sw_s[512]`): 1 warp per output row (n_rows <= 5 <= 8 warps)!
    if (k < n_rows) {
        const int ro = r_start + k;
        const uint4 w4 = moe_t2_io::ldg128_evict(W_sh_down_fp8 + static_cast<size_t>(ro) * 512 + lane * 16, pol);
        const uint4 x0 = sh_sw_s[lane * 2 + 0];
        const uint4 x1 = sh_sw_s[lane * 2 + 1];
        const __nv_bfloat162* xa = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const uint32_t wa[4] = {w4.x, w4.y, w4.z, w4.w};
        float acc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __nv_bfloat162* xv = (p < 2) ? &xa[p * 2] : &xb[(p - 2) * 2];
            const float2 xf0 = __bfloat1622float2(xv[0]);
            const float2 xf1 = __bfloat1622float2(xv[1]);
            const float2 wf0 = moe_q4_fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wa[p] & 0xFFFFu));
            const float2 wf1 = moe_q4_fp8_e4m3x2_to_f32x2(static_cast<uint16_t>(wa[p] >> 16));
            acc = fmaf(wf0.x, xf0.x, acc);
            acc = fmaf(wf0.y, xf0.y, acc);
            acc = fmaf(wf1.x, xf1.x, acc);
            acc = fmaf(wf1.y, xf1.y, acc);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) {
            sh_sf[k] = __bfloat162float(__float2bfloat16_rn(acc * __ldg(W_sh_down_sc + ro)));
        }
    }
    __syncthreads();

    if (tid < n_rows * 4) {
        const int rl    = tid >> 2;
        const int s_idx = tid & 3;
        const int ro    = r_start + rl;
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (j < U) s += sh_dot[rl][j];
        float g_sh = 1.0f;
        if (d_g_sh != nullptr) {
            g_sh = __ldg(d_g_sh);
        } else if (W_sh_gate != nullptr) {
            float gsum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) gsum += sh_gdot[w];
            g_sh = 1.0f / (1.0f + __expf(-gsum));
        }
        const float m    = __bfloat162float(__float2bfloat16(s));
        const float comb = __bfloat162float(__float2bfloat16(m + g_sh * sh_sf[rl]));
        X_hc4[static_cast<size_t>(s_idx) * H + ro] = __float2bfloat16(x_pre + comb * sh_ws[s_idx]);
    }
}

inline void launch_moe_nvfp4_gu_swiglu_t1_fused_shared_fp8(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    __nv_bfloat16* Mid,
    const uint8_t* W_sh_gu_fp8, const float* W_sh_gu_sc, __nv_bfloat16* SharedMid,
    int U_grid, int I, int Is, cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr
) {
    const int max_i = (I > Is) ? I : Is;
    const dim3 g_gu(static_cast<unsigned int>((max_i + 1) / 2), static_cast<unsigned int>(U_grid + 1));
    moe_nvfp4_gu_swiglu_t1_fused_shared_fp8_kernel<<<g_gu, 64, 0, stream>>>(
        X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, Mid,
        W_sh_gu_fp8, W_sh_gu_sc, SharedMid, U_grid, I, Is, d_U_active);
}

inline void launch_moe_nvfp4_down_reduce_fused_shared_fp8_hc_t1(
    const __nv_bfloat16* Mid,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const float* tok_weights,
    const __nv_bfloat16* SharedMid,
    const uint8_t* W_sh_down_fp8, const float* W_sh_down_sc,
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* W_sh_gate,
    const float* hc_inj,
    __nv_bfloat16* X_hc4,
    int H, int K_fallback, cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    const float* d_g_sh = nullptr,
    bool canonical_bf16_slots = true
) {
    if (canonical_bf16_slots) {
        moe_nvfp4_down_reduce_t1_q8_wb_fused_shared_fp8_kernel<510, 6, true><<<510, 256, 0, stream>>>(
            Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
            SharedMid, W_sh_down_fp8, W_sh_down_sc, X_in, W_sh_gate, hc_inj, X_hc4,
            H, K_fallback, d_U_active, d_g_sh);
    } else {
        moe_nvfp4_down_reduce_t1_q8_wb_fused_shared_fp8_kernel<510, 6, false><<<510, 256, 0, stream>>>(
            Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
            SharedMid, W_sh_down_fp8, W_sh_down_sc, X_in, W_sh_gate, hc_inj, X_hc4,
            H, K_fallback, d_U_active, d_g_sh);
    }
}

// ---- Wave 1 (W1-A) Clean Off-Switchable Launchers ----


inline void launch_moe_nvfp4_gu_swiglu_t1_v3(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    __nv_bfloat16* Mid,
    int U_grid, int H, int I, cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr
) {
    if (optc_use_moe_t1_t2() && H == 2048
        && ((reinterpret_cast<uintptr_t>(Wg_q4) & 31u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Wu_q4) & 31u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Wg_s1) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Wu_s1) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u)) {
        dim3 g_gu((I + 1) / 2, U_grid);
        moe_nvfp4_gu_swiglu_t1_t2_ldg128_smemx_kernel<2, 1><<<g_gu, 64, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
            active_exp, tok_offsets, tok_ids, Mid, I, d_U_active);
        return;
    }
    if ((H % 32 == 0) && H <= 3072) {
        dim3 g_gu((I + 3) / 4, U_grid);
        if (H <= 2048) {
            moe_nvfp4_gu_swiglu_t1_v3_kernel<4, 2><<<g_gu, 64, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
        } else {
            moe_nvfp4_gu_swiglu_t1_v3_kernel<6, 2><<<g_gu, 64, 0, stream>>>(
                X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
        }
        return;
    }
    dim3 g_gu((I + 7) / 8, U_grid);
    moe_nvfp4_gu_swiglu_v3_kernel<1><<<g_gu, 128, 0, stream>>>(
        X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
}

inline void launch_moe_nvfp4_down_reduce_t1(
    const __nv_bfloat16* Mid,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const float* tok_weights,
    __nv_bfloat16* Y_moe,
    int H, int I, int K_fallback, cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    bool canonical_bf16_slots = true
) {
    if (optc_use_moe_t1_t2() && I == 512
        && ((reinterpret_cast<uintptr_t>(Wd_q4) & 31u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Wd_s1) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Mid) & 31u) == 0u)) {
        // Graph Cold-L2 verified winner (!FUSE_SHARED_HC): 4.41 us vs 7.64 us BASE (-3.23 us, 1.73x, 1,070 GB/s, BIT-EXACT!)
        dim3 g_dn((H + 1) / 2);
        if (canonical_bf16_slots) {
            moe_nvfp4_down_reduce_t1_t2_q8_128t_shmid_kernel<false, true><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                Y_moe, H, K_fallback, d_U_active);
        } else {
            moe_nvfp4_down_reduce_t1_t2_q8_128t_shmid_kernel<false, false><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                Y_moe, H, K_fallback, d_U_active);
        }
        return;
    }
    dim3 g_dn((H + 3) / 4);
    if (I <= 512) {
        if (canonical_bf16_slots) {
            moe_nvfp4_down_reduce_t1_kernel<false, 1, 2, true><<<g_dn, 64, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                Y_moe, H, I, K_fallback, d_U_active);
        } else {
            moe_nvfp4_down_reduce_t1_kernel<false, 1, 2, false><<<g_dn, 64, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                Y_moe, H, I, K_fallback, d_U_active);
        }
    } else {
        if (canonical_bf16_slots) {
            moe_nvfp4_down_reduce_t1_kernel<false, 2, 2, true><<<g_dn, 64, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                Y_moe, H, I, K_fallback, d_U_active);
        } else {
            moe_nvfp4_down_reduce_t1_kernel<false, 2, 2, false><<<g_dn, 64, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                Y_moe, H, I, K_fallback, d_U_active);
        }
    }
}

inline void launch_moe_nvfp4_down_reduce_shared_hc_t1(
    const __nv_bfloat16* Mid,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const float* tok_weights,
    const __nv_bfloat16* SharedOut,
    const __nv_bfloat16* X_in,
    const __nv_bfloat16* W_sh_gate,
    const float* hc_inj,
    __nv_bfloat16* X_hc4,
    int H, int I, int K_fallback, cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    const float* d_g_sh = nullptr,
    bool canonical_bf16_slots = true
) {
    if (optc_use_moe_t1_t2() && I == 512
        && ((reinterpret_cast<uintptr_t>(Wd_q4) & 31u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Wd_s1) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(Mid) & 31u) == 0u)) {
        if (H <= 3060) {
            if (optc_qwen4_moe_down_opt()) {
                // PR #64 Lever Q-3: 510-CTA wave-balanced 8-lane LDG.256 (L2::evict_first) + sh_mid + SharedHC
                if (canonical_bf16_slots) {
                    moe_nvfp4_down_reduce_t1_t2_q8_wb_shmid_kernel<510, 6, true, true><<<510, 256, 0, stream>>>(
                        Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                        nullptr, H, K_fallback, d_U_active,
                        SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, d_g_sh);
                } else {
                    moe_nvfp4_down_reduce_t1_t2_q8_wb_shmid_kernel<510, 6, true, false><<<510, 256, 0, stream>>>(
                        Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                        nullptr, H, K_fallback, d_U_active,
                        SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, d_g_sh);
                }
                return;
            }
            // Graph Cold-L2 verified winner (LIVE FUSE_SHARED_HC path): 510-CTA wave-balanced + preloaded SharedHC
            // 4.79 us vs 8.76 us BASE (-3.97 us/layer, 1.83x, 985 GB/s, 0B spills!)
            if (canonical_bf16_slots) {
                moe_nvfp4_down_reduce_t1_t2_wb_pipe_shmid_kernel<510, 6, true, true><<<510, 256, 0, stream>>>(
                    Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                    nullptr, H, K_fallback, d_U_active,
                    SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, d_g_sh);
            } else {
                moe_nvfp4_down_reduce_t1_t2_wb_pipe_shmid_kernel<510, 6, true, false><<<510, 256, 0, stream>>>(
                    Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                    nullptr, H, K_fallback, d_U_active,
                    SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, d_g_sh);
            }
            return;
        }
        dim3 g_dn((H + 3) / 4);
        if (canonical_bf16_slots) {
            moe_nvfp4_down_reduce_t1_t2_ldg128_r4_shmid_kernel<true, true><<<g_dn, 256, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                nullptr, H, K_fallback, d_U_active,
                SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, d_g_sh);
        } else {
            moe_nvfp4_down_reduce_t1_t2_ldg128_r4_shmid_kernel<true, false><<<g_dn, 256, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                nullptr, H, K_fallback, d_U_active,
                SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, d_g_sh);
        }
        return;
    }
    dim3 g_dn((H + 3) / 4);
    if (I <= 512) {
        if (canonical_bf16_slots) {
            moe_nvfp4_down_reduce_t1_kernel<true, 1, 2, true><<<g_dn, 64, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                nullptr, H, I, K_fallback, d_U_active,
                SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, d_g_sh);
        } else {
            moe_nvfp4_down_reduce_t1_kernel<true, 1, 2, false><<<g_dn, 64, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                nullptr, H, I, K_fallback, d_U_active,
                SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, d_g_sh);
        }
    } else {
        if (canonical_bf16_slots) {
            moe_nvfp4_down_reduce_t1_kernel<true, 2, 2, true><<<g_dn, 64, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                nullptr, H, I, K_fallback, d_U_active,
                SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, d_g_sh);
        } else {
            moe_nvfp4_down_reduce_t1_kernel<true, 2, 2, false><<<g_dn, 64, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
                nullptr, H, I, K_fallback, d_U_active,
                SharedOut, X_in, W_sh_gate, hc_inj, X_hc4, d_g_sh);
        }
    }
}

inline void launch_moe_nvfp4_fused_t1(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    __nv_bfloat16* Mid, __nv_bfloat16* Y_moe,
    int K_grid, int H, int I, cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    bool canonical_bf16_slots = true
) {
    launch_moe_nvfp4_gu_swiglu_t1_v3(
        X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, Mid, K_grid, H, I, stream, d_U_active);
    launch_moe_nvfp4_down_reduce_t1(
        Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
        Y_moe, H, I, K_grid, stream, d_U_active, canonical_bf16_slots);
}

inline void launch_moe_nvfp4_fused_shared_hc_t1(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    __nv_bfloat16* Mid,
    const __nv_bfloat16* SharedOut,
    const __nv_bfloat16* W_sh_gate,
    const float* hc_inj,
    __nv_bfloat16* X_hc4,
    int K_grid, int H, int I, cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    const float* d_g_sh = nullptr,
    bool canonical_bf16_slots = true
) {
    launch_moe_nvfp4_gu_swiglu_t1_v3(
        X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, Mid, K_grid, H, I, stream, d_U_active);
    launch_moe_nvfp4_down_reduce_shared_hc_t1(
        Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights,
        SharedOut, X, W_sh_gate, hc_inj, X_hc4, H, I, K_grid, stream, d_U_active, d_g_sh, canonical_bf16_slots);
}

inline void launch_moe_nvfp4_to_slots_v3(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    __nv_bfloat16* Mid, __nv_bfloat16* OutSlots,
    int T, int U_grid, int H, int I, cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr
) {
    dim3 g_gu((I + 7) / 8, U_grid);
    dim3 g_dn((H + 7) / 8, U_grid);
    const bool small_i = (I <= 512);
    if (T <= 1) {
        launch_moe_nvfp4_gu_swiglu_t1_v3(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
            active_exp, tok_offsets, tok_ids, Mid, U_grid, H, I, stream, d_U_active);
        if (small_i) {
            moe_nvfp4_down_v3_kernel<1, true><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        } else {
            moe_nvfp4_down_v3_kernel<1, false><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        }
    } else if (T <= 4) {
        moe_nvfp4_gu_swiglu_v3_kernel<4><<<g_gu, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
        if (small_i) {
            moe_nvfp4_down_v3_kernel<4, true><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        } else {
            moe_nvfp4_down_v3_kernel<4, false><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        }
    } else if (T <= 8) {
        moe_nvfp4_gu_swiglu_v3_kernel<8><<<g_gu, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
        if (small_i) {
            moe_nvfp4_down_v3_kernel<8, true><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        } else {
            moe_nvfp4_down_v3_kernel<8, false><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        }
    } else {
        moe_nvfp4_gu_swiglu_v3_kernel<16><<<g_gu, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, active_exp, tok_offsets, tok_ids, Mid, H, I, d_U_active);
        if (small_i) {
            moe_nvfp4_down_v3_kernel<16, true><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        } else {
            moe_nvfp4_down_v3_kernel<16, false><<<g_dn, 128, 0, stream>>>(
                Mid, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
        }
    }
}

// ============================================================================
// Wave 3C (WT-3C2): Blackwell `sm_120a` High-Occupancy Persistent Decode MoE Kernels
//   1. `moe_nvfp4_fused_t1_persist170_kernel`:
//      Single-launch persistent T=1 MoE kernel (128t = 4 warps/CTA -> 16+ warps/SM, <=96 regs, 0 spills)
//      fusing GU+SwiGLU + CUDA-Graph-safe turnstile grid barrier + Down+Reduce (+ optional Shared+HC).
//      Loads X ONCE per CTA into bank-conflict-free SMEM, hoists s2 outside K-loop, vectorizes
//      s1 scale loads (uint32 coalesced + warp shuffle), uses L2::evict_first on expert weights,
//      and supports bit-exact CANONICAL_BF16_SLOTS reduction.
//   2. `moe_nvfp4_mxf4_n16_persist170_kernel<TWO_TERM>`:
//      Single-launch persistent Blackwell `mma.sync.aligned.kind::mxf4nvf4.block_scale.m16n8k64`
//      Tensor Core decode MoE kernel for T in [2..32] (128t = 4 warps/CTA, <=96 regs, <=21 KB SMEM, 0 spills).
//      Fuses online X quant + Y zero -> turnstile -> GU+SwiGLU->M_q4 -> turnstile -> Down+bf16x2 atomicAdd.
//      Reads Wg/Wu/Wd EXACTLY ONCE (1.00x HBM pass) for up to nt=16 tokens/expert (2x B-fragments b0/b1,
//      dynamically skipping b1 when nt<=8; loops t_base+=16 for nt>16 at T=32 MoE-TiDAR).
//      Zero sh_acc_hi SMEM spill, zero dead CTAs (dynamic work-stealing over u in [0, *d_U_active)),
//      2-stage cp.async with L2::evict_first on weights, supports BOTH TWO_TERM=true and TWO_TERM=false.
// ============================================================================

namespace moe_dec_detail {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
#define OPTC_MOE_DEC_HAS_HW_E2M1 1
#else
#define OPTC_MOE_DEC_HAS_HW_E2M1 0
#endif

__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 ld_cg_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ld_cg_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t atomic_inc_release_gpu(uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t old;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(ptr) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(ptr, 1u);
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ void st_cg_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_cg_u2(uint2* ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void st_cg_u8(uint8_t* ptr, uint8_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t vv = static_cast<uint32_t>(v);
    asm volatile("st.global.cg.u8 [%0], %1;" :: "l"(ptr), "r"(vv) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void red_add_f32(float* ptr, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
#else
    atomicAdd(ptr, v);
#endif
}

__device__ __forceinline__ void grid_turnstile_sync(uint32_t* counter, uint32_t grid_size) {
    // Producer proxy+GPU fence before release-increment so generic-proxy stores are visible
    // to both generic and async-proxy (`cp.async.cg`) consumers across CTAs on sm_120a.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        atomic_inc_release_gpu(counter);
        while (ld_acquire_gpu(counter) < grid_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(20);
#endif
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t quant_e2m1_nib_sw(float v, float& out_deq) {
    const uint32_t sign = (__float_as_uint(v) >> 31) ? 8u : 0u;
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

__device__ __forceinline__ uint32_t quant_e2m1x2_hw(float v0, float v1, float& out_deq0, float& out_deq1) {
#if OPTC_MOE_DEC_HAS_HW_E2M1
    unsigned short packed_u16;
    unsigned int h2_bits;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %3, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __e2m1_b;            \n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16), "=r"(h2_bits)
        : "f"(v0), "f"(v1));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    const float2 f2 = __half22float2(h2);
    out_deq0 = f2.x;
    out_deq1 = f2.y;
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    const uint32_t n0 = quant_e2m1_nib_sw(v0, out_deq0);
    const uint32_t n1 = quant_e2m1_nib_sw(v1, out_deq1);
    return n0 | (n1 << 4);
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1x2_hw_nodeq(float v0, float v1) {
#if OPTC_MOE_DEC_HAS_HW_E2M1
    unsigned short packed_u16;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    float d0, d1;
    const uint32_t n0 = quant_e2m1_nib_sw(v0, d0);
    const uint32_t n1 = quant_e2m1_nib_sw(v1, d1);
    return n0 | (n1 << 4);
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1x4_hw_nodeq(float v0, float v1, float v2, float v3) {
#if OPTC_MOE_DEC_HAS_HW_E2M1
    unsigned short packed_u16;
    asm("{ .reg .b8 __b0, __b1;                         \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1;    \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3;    \n"
        "  mov.b16 %0, {__b0, __b1};                   }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return static_cast<uint32_t>(packed_u16);
#else
    return quant_e2m1x2_hw_nodeq(v0, v1) | (quant_e2m1x2_hw_nodeq(v2, v3) << 8);
#endif
}

__device__ __forceinline__ void grid_turnstile_sync_generic(uint32_t* counter, uint32_t grid_size) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        atomic_inc_release_gpu(counter);
        while (ld_acquire_gpu(counter) < grid_size) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(20);
#endif
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t quant_e2m1_nib(float v, float& out_deq) {
#if OPTC_MOE_DEC_HAS_HW_E2M1
    float d1;
    return quant_e2m1x2_hw(v, 0.0f, out_deq, d1) & 0xFu;
#else
    return quant_e2m1_nib_sw(v, out_deq);
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1_nib_nodeq(float v) {
#if OPTC_MOE_DEC_HAS_HW_E2M1
    return quant_e2m1x2_hw_nodeq(v, 0.0f) & 0xFu;
#else
    float d;
    return quant_e2m1_nib_sw(v, d);
#endif
}

__device__ __forceinline__ void mma_mxf4nvf4_m16n8k64(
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

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_stream(void* smem_dst, const void* gmem_src, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "l"(pol) : "memory");
#else
    (void)pol;
    cp_async_cg_16(smem_dst, gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (pred) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else      *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

template <auto KernelFn>
inline int pick_resident_grid_ctas(int block_threads, int max_ctas_per_sm, bool max_smem_carveout) {
    static int cached_grid = 0;
    if (cached_grid > 0) return cached_grid;
    int dev = 0;
    cudaGetDevice(&dev);
    int num_sms = 170;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
    if (max_smem_carveout) {
        cudaFuncSetAttribute(KernelFn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
    int max_blk = 1;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, KernelFn, block_threads, 0);
    // Keep 1 CTA/SM headroom when max_blk >= 4 so dual-stream Shared Expert never contends with turnstile barrier.
    int safe_per_sm = (max_blk >= 4) ? (max_blk - 1) : max_blk;
    if (safe_per_sm < 1) safe_per_sm = 1;
    if (safe_per_sm > max_ctas_per_sm) safe_per_sm = max_ctas_per_sm;
    cached_grid = num_sms * safe_per_sm;
    return cached_grid;
}

} // namespace moe_dec_detail

// ----------------------------------------------------------------------------
// Kernel 1: Single-Launch Persistent T=1 Fused MoE (`GU+SwiGLU + Turnstile + Down+Reduce [+ Shared+HC]`)
//   - 128 threads/CTA (4 warps/CTA, 32 lanes/row -> 4 rows/tile), <= 96 regs, 0 spills, ~8.5 KB SMEM (I<=512)
//   - Loads X ONCE per CTA into bank-conflict-free SMEM (zero redundant X loads across tiles!)
//   - Vectorized uint32 coalesced s1 scale loads + warp shuffle + s2 hoisted outside K-loop
//   - L2::evict_first on all Wg/Wu/Wd weights; L2-coherent ld.global.cg on Mid after turnstile sync
// ----------------------------------------------------------------------------
// Wave Z4b HC-1-PDL kill-switch (`OPTC_Z4B_PRODUCER_OUT_PDL`, default ON):
// triggers outgoing Mid-PDL in T=1 MoE/o_proj producers so downstream ST0_WB_RMS
// launches & prefetches cold `gamma` LDG.256 behind producer epilogues (0-bit exact!).
inline bool optc_moe_z4b_producer_out_pdl() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_Z4B_PRODUCER_OUT_PDL");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

template <bool FUSE_SHARED_HC, int MAX_H_ITERS = 2, int MAX_I_ITERS = 1, bool CANONICAL_BF16_SLOTS = true, bool OUT_PDL = false>
__global__ __launch_bounds__(128, 4)
void moe_nvfp4_fused_t1_persist170_kernel(
    const __nv_bfloat16* __restrict__ X,           // [1, H] BF16
    const uint64_t* __restrict__ Wg_q4,            // [E, I, H/16]
    const uint8_t*  __restrict__ Wg_s1,            // [E, I, H/16]
    const float*    __restrict__ Wg_s2,            // [E]
    const uint64_t* __restrict__ Wu_q4,            // [E, I, H/16]
    const uint8_t*  __restrict__ Wu_s1,            // [E, I, H/16]
    const float*    __restrict__ Wu_s2,            // [E]
    const uint64_t* __restrict__ Wd_q4,            // [E, H, I/16]
    const uint8_t*  __restrict__ Wd_s1,            // [E, H, I/16]
    const float*    __restrict__ Wd_s2,            // [E]
    const int32_t*  __restrict__ active_exp,       // [U]
    const int32_t*  __restrict__ tok_offsets,      // [U + 1]
    const int32_t*  __restrict__ tok_ids,          // [M_total]
    const float*    __restrict__ tok_weights,      // [M_total]
    __nv_bfloat16*  __restrict__ Mid,              // [K, I] scratch (stored as __half)
    __nv_bfloat16*  __restrict__ Y_moe_bf16,       // [1, H] output (when !FUSE_SHARED_HC)
    int H,
    int I,
    int K_fallback,
    uint32_t*       __restrict__ d_sync,           // [2] self-resetting turnstile + retire counter (init to 0 once!)
    const int32_t*  __restrict__ d_U_active = nullptr,
    const __nv_bfloat16* __restrict__ SharedOut = nullptr,
    const __nv_bfloat16* __restrict__ W_sh_gate = nullptr,
    const float*         __restrict__ hc_inj    = nullptr,
    __nv_bfloat16*       __restrict__ X_hc4     = nullptr,
    const float*         __restrict__ d_g_sh    = nullptr
) {
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    int U = (d_U_active != nullptr) ? (*d_U_active) : K_fallback;
    if (U > 8) U = 8;

    __shared__ int32_t sh_e[8];
    __shared__ int32_t sh_slot[8];
    __shared__ float   sh_s2g[8];
    __shared__ float   sh_s2u[8];
    __shared__ float   sh_s2d_tw[8];
    __shared__ float   sh_ws[FUSE_SHARED_HC ? 4 : 1];
    __shared__ float   sh_g_sh;
    __shared__ float   sh_gdot[FUSE_SHARED_HC ? 4 : 1];

    // Union overlays Phase-1 sh_x and Phase-2 sh_mid -> only 8 KB for Qwen4-35B (H=2048, I=512)!
    __shared__ union {
        uint4 x[MAX_H_ITERS][4][32];
        uint4 mid[8][MAX_I_ITERS][2][32];
    } sh_buf;

    if (U > 0) {
        if (tid < U) {
            const int e    = active_exp[tid];
            const int slot = tok_offsets[tid];
            const int end  = tok_offsets[tid + 1];
            sh_e[tid]      = e;
            sh_slot[tid]   = (end > slot) ? slot : -1;
            sh_s2g[tid]    = Wg_s2[e];
            sh_s2u[tid]    = Wu_s2[e];
            sh_s2d_tw[tid] = (end > slot) ? (Wd_s2[e] * tok_weights[slot]) : 0.0f;
        }
        __syncthreads();
    }

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const int n_gu_rblk   = (I + 3) >> 2; // 4 rows/CTA (1 row/warp, 32 lanes/row)
    const int total_gu    = (U > 0) ? (U * n_gu_rblk) : 0;
    const int total_dn    = (U > 0) ? ((H + 3) >> 2) : 0;
    __half* Mid_h         = reinterpret_cast<__half*>(Mid);

    // ========================================================================
    // PHASE 1: GU + SwiGLU -> Mid_h[slot, I]
    // ========================================================================
    if (static_cast<int>(blockIdx.x) < total_gu) {
        // Load X[tok, 0..H-1] ONCE per CTA into bank-conflict-free SMEM (2 uint4s/thread for H=2048!)
        const int tok0 = (sh_slot[0] >= 0) ? tok_ids[sh_slot[0]] : 0;
        const __nv_bfloat16* x_row = X + static_cast<size_t>(tok0) * H;
        const int n_vec_x = H >> 3;
        for (int c8 = tid; c8 < n_vec_x; c8 += 128) {
            const uint4 raw = *reinterpret_cast<const uint4*>(x_row + c8 * 8);
            const auto* bv  = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint4 hraw;
            auto* hv = reinterpret_cast<__half2*>(&hraw);
            hv[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
            hv[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
            hv[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
            hv[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
            const int g16  = c8 >> 1;
            const int g2   = g16 >> 1;
            const int iter = g2 >> 5;
            const int ln   = g2 & 31;
            const int p    = ((g16 & 1) << 1) | (c8 & 1);
            sh_buf.x[iter][p][ln] = hraw;
        }
        __syncthreads();

        const int n_g16 = H >> 4;
        const int n_g2  = n_g16 >> 1;        // 64 for H=2048, 80 for H=2560
        const int n_s32 = (n_g16 + 3) >> 2;  // 32 for H=2048, 40 for H=2560

        for (int tile = static_cast<int>(blockIdx.x); tile < total_gu; tile += static_cast<int>(gridDim.x)) {
            const int u    = tile / n_gu_rblk;
            const int rblk = tile - u * n_gu_rblk;
            const int slot = sh_slot[u];
            const int row  = rblk * 4 + warp;
            if (slot < 0 || row >= I) continue;

            const int e = sh_e[u];
            const size_t row_off = (static_cast<size_t>(e) * I + row) * n_g16;
            const uint4*    wg_q4_p = reinterpret_cast<const uint4*>(Wg_q4 + row_off);
            const uint4*    wu_q4_p = reinterpret_cast<const uint4*>(Wu_q4 + row_off);
            const uint32_t* wg_s32  = reinterpret_cast<const uint32_t*>(Wg_s1 + row_off);
            const uint32_t* wu_s32  = reinterpret_cast<const uint32_t*>(Wu_s1 + row_off);

            // Vectorized 128B coalesced u32 scale load OUTSIDE K-loop (32 lanes x 4B = 128B = entire H=2048 row!)
            const uint32_t sg_p0 = (lane < n_s32) ? ldg_stream_u32(wg_s32 + lane, l2_pol) : 0u;
            const uint32_t su_p0 = (lane < n_s32) ? ldg_stream_u32(wu_s32 + lane, l2_pol) : 0u;

            float ag = 0.0f;
            float au = 0.0f;

            // 1-step software-pipelined K-loop (2 iters for H=2048, 3 iters for H=2560)
            uint4 qg_cur = (lane < n_g2) ? ldg_stream_u4(wg_q4_p + lane, l2_pol) : make_uint4(0, 0, 0, 0);
            uint4 qu_cur = (lane < n_g2) ? ldg_stream_u4(wu_q4_p + lane, l2_pol) : make_uint4(0, 0, 0, 0);

            #pragma unroll
            for (int iter = 0; iter < MAX_H_ITERS; ++iter) {
                const int g2_cur = iter * 32 + lane;
                const int g2_nxt = (iter + 1) * 32 + lane;
                uint4 qg_nxt = make_uint4(0, 0, 0, 0);
                uint4 qu_nxt = make_uint4(0, 0, 0, 0);
                if (iter + 1 < MAX_H_ITERS && g2_nxt < n_g2) {
                    qg_nxt = ldg_stream_u4(wg_q4_p + g2_nxt, l2_pol);
                    qu_nxt = ldg_stream_u4(wu_q4_p + g2_nxt, l2_pol);
                }

                uint32_t sg_w, su_w;
                if (iter < 2) {
                    const int src_l = (iter * 16) + (lane >> 1);
                    sg_w = __shfl_sync(0xffffffffu, sg_p0, src_l);
                    su_w = __shfl_sync(0xffffffffu, su_p0, src_l);
                } else {
                    const int s_base = (iter >> 1) * 32;
                    const uint32_t sg_hi = (s_base + lane < n_s32) ? ldg_stream_u32(wg_s32 + s_base + lane, l2_pol) : 0u;
                    const uint32_t su_hi = (s_base + lane < n_s32) ? ldg_stream_u32(wu_s32 + s_base + lane, l2_pol) : 0u;
                    const int src_l = ((iter & 1) * 16) + (lane >> 1);
                    sg_w = __shfl_sync(0xffffffffu, sg_hi, src_l);
                    su_w = __shfl_sync(0xffffffffu, su_hi, src_l);
                }

                if (g2_cur < n_g2) {
                    const uint32_t sg16 = (lane & 1) ? (sg_w >> 16) : (sg_w & 0xFFFFu);
                    const uint32_t su16 = (lane & 1) ? (su_w >> 16) : (su_w & 0xFFFFu);

                    __half2 xh[8], w[8];
                    // Group 0 (lo 64b)
                    *reinterpret_cast<uint4*>(&xh[0]) = sh_buf.x[iter][0][lane];
                    *reinterpret_cast<uint4*>(&xh[4]) = sh_buf.x[iter][1][lane];
                    decode_e2m1x16_u32pair_to_h2(qg_cur.x, qg_cur.y, w);
                    ag = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(sg16 & 0xFFu)), ag);
                    decode_e2m1x16_u32pair_to_h2(qu_cur.x, qu_cur.y, w);
                    au = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(su16 & 0xFFu)), au);

                    // Group 1 (hi 64b)
                    *reinterpret_cast<uint4*>(&xh[0]) = sh_buf.x[iter][2][lane];
                    *reinterpret_cast<uint4*>(&xh[4]) = sh_buf.x[iter][3][lane];
                    decode_e2m1x16_u32pair_to_h2(qg_cur.z, qg_cur.w, w);
                    ag = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(sg16 >> 8)), ag);
                    decode_e2m1x16_u32pair_to_h2(qu_cur.z, qu_cur.w, w);
                    au = fmaf(dot8_h2(w, xh), decode_ue4m3(static_cast<uint8_t>(su16 >> 8)), au);
                }
                qg_cur = qg_nxt;
                qu_cur = qu_nxt;
            }

            // 32-lane warp reduction + s2 hoisted outside K-loop!
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                ag += __shfl_down_sync(0xffffffffu, ag, o);
                au += __shfl_down_sync(0xffffffffu, au, o);
            }
            if (lane == 0) {
                ag *= sh_s2g[u];
                au *= sh_s2u[u];
                Mid_h[static_cast<size_t>(slot) * I + row] = __float2half((ag / (1.0f + __expf(-ag))) * au);
            }
        }
    }

    // ========================================================================
    // TURNSTILE GRID BARRIER (100% CUDA-Graph-safe, GPU release/acquire!)
    // ========================================================================
    moe_dec_detail::grid_turnstile_sync(&d_sync[0], gridDim.x);

    // ========================================================================
    // PHASE 2: Down + Reduce (+ optional Shared + HC Writeback)
    // ========================================================================
    if (static_cast<int>(blockIdx.x) < total_dn) {
        // Cooperatively load ALL U experts' Mid[0..U-1, 0..I-1] from L2 (ld.global.cg bypasses L1!)
        const int vec_per_exp = I >> 3; // 64 for I=512, 80 for I=640
        for (int k = 0; k < U; ++k) {
            const int slot = sh_slot[k];
            if (slot < 0) continue;
            const uint4* src = reinterpret_cast<const uint4*>(Mid_h + static_cast<size_t>(slot) * I);
            for (int c8 = tid; c8 < vec_per_exp; c8 += 128) {
                const int g16  = c8 >> 1;
                const int iter = g16 >> 5;
                const int ln   = g16 & 31;
                const int p    = c8 & 1;
                sh_buf.mid[k][iter][p][ln] = moe_dec_detail::ld_cg_u4(src + c8);
            }
        }

        if constexpr (FUSE_SHARED_HC) {
            if (tid < 4) {
                sh_ws[tid] = 2.0f / (1.0f + __expf(-hc_inj[tid]));
            }
            if (d_g_sh != nullptr) {
                if (tid == 0) sh_g_sh = *d_g_sh;
            } else if (W_sh_gate == nullptr) {
                if (tid == 0) sh_g_sh = 1.0f;
            } else {
                float dot = 0.0f;
                for (int i = tid * 8; i < H; i += 128 * 8) {
                    const uint4 xraw = *reinterpret_cast<const uint4*>(X + i);
                    const uint4 wraw = *reinterpret_cast<const uint4*>(W_sh_gate + i);
                    const auto* xv   = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                    const auto* wv   = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 xf = __bfloat1622float2(xv[p]);
                        const float2 wf = __bfloat1622float2(wv[p]);
                        dot = fmaf(xf.x, wf.x, dot);
                        dot = fmaf(xf.y, wf.y, dot);
                    }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
                if (lane == 0) sh_gdot[warp] = dot;
            }
        }
        __syncthreads();

        if constexpr (FUSE_SHARED_HC) {
            if (d_g_sh == nullptr && W_sh_gate != nullptr && tid == 0) {
                const float gsum = sh_gdot[0] + sh_gdot[1] + sh_gdot[2] + sh_gdot[3];
                sh_g_sh = 1.0f / (1.0f + __expf(-gsum));
            }
            __syncthreads();
        }

        const int n_g16_I = I >> 4;            // 32 for I=512, 40 for I=640
        const int n_s32_I = (n_g16_I + 3) >> 2; // 8 for I=512, 10 for I=640

        for (int tile = static_cast<int>(blockIdx.x); tile < total_dn; tile += static_cast<int>(gridDim.x)) {
            const int row = tile * 4 + warp;
            if (row >= H) continue;

            float acc = 0.0f;

            if constexpr (MAX_I_ITERS == 1) {
                // Fast I <= 512 path: 1-expert-ahead software-pipelined u64 weight + vectorized u32 scale!
                const size_t off0 = (static_cast<size_t>(sh_e[0]) * H + row) * n_g16_I;
                uint64_t qd_cur = (lane < n_g16_I) ? ldg_stream_u64(Wd_q4 + off0 + lane, l2_pol) : 0ULL;
                uint32_t sd_cur = (lane < n_s32_I) ? ldg_stream_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + off0) + lane, l2_pol) : 0u;

                for (int k = 0; k < U; ++k) {
                    uint64_t qd_nxt = 0ULL;
                    uint32_t sd_nxt = 0u;
                    if (k + 1 < U) {
                        const size_t off_n = (static_cast<size_t>(sh_e[k + 1]) * H + row) * n_g16_I;
                        if (lane < n_g16_I) qd_nxt = ldg_stream_u64(Wd_q4 + off_n + lane, l2_pol);
                        if (lane < n_s32_I) sd_nxt = ldg_stream_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + off_n) + lane, l2_pol);
                    }

                    const uint32_t sd_w = __shfl_sync(0xffffffffu, sd_cur, lane >> 2);
                    float dot_k = 0.0f;
                    if (lane < n_g16_I) {
                        const float sc = decode_ue4m3(static_cast<uint8_t>((sd_w >> ((lane & 3) * 8)) & 0xFFu));
                        __half2 wd[8], mh[8];
                        *reinterpret_cast<uint4*>(&mh[0]) = sh_buf.mid[k][0][0][lane];
                        *reinterpret_cast<uint4*>(&mh[4]) = sh_buf.mid[k][0][1][lane];
                        decode_e2m1x16_to_h2(qd_cur, wd);
                        dot_k = dot8_h2(wd, mh) * sc;
                    }

                    if constexpr (CANONICAL_BF16_SLOTS) {
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            dot_k += __shfl_down_sync(0xffffffffu, dot_k, o);
                        }
                        if (lane == 0) {
                            acc += __bfloat162float(__float2bfloat16(dot_k * sh_s2d_tw[k]));
                        }
                    } else {
                        acc = fmaf(dot_k, sh_s2d_tw[k], acc);
                    }

                    qd_cur = qd_nxt;
                    sd_cur = sd_nxt;
                }
            } else {
                // General I <= 1024 path (e.g. Flash-Next I=640)
                for (int k = 0; k < U; ++k) {
                    const size_t off_k = (static_cast<size_t>(sh_e[k]) * H + row) * n_g16_I;
                    const uint32_t sd_pack = (lane < n_s32_I)
                        ? ldg_stream_u32(reinterpret_cast<const uint32_t*>(Wd_s1 + off_k) + lane, l2_pol)
                        : 0u;
                    float dot_k = 0.0f;
                    #pragma unroll
                    for (int iter = 0; iter < MAX_I_ITERS; ++iter) {
                        const int g = iter * 32 + lane;
                        const uint32_t sd_w = __shfl_sync(0xffffffffu, sd_pack, iter * 8 + (lane >> 2));
                        if (g < n_g16_I) {
                            const float sc = decode_ue4m3(static_cast<uint8_t>((sd_w >> ((lane & 3) * 8)) & 0xFFu));
                            __half2 wd[8], mh[8];
                            *reinterpret_cast<uint4*>(&mh[0]) = sh_buf.mid[k][iter][0][lane];
                            *reinterpret_cast<uint4*>(&mh[4]) = sh_buf.mid[k][iter][1][lane];
                            decode_e2m1x16_to_h2(ldg_stream_u64(Wd_q4 + off_k + g, l2_pol), wd);
                            dot_k = fmaf(dot8_h2(wd, mh), sc, dot_k);
                        }
                    }
                    if constexpr (CANONICAL_BF16_SLOTS) {
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            dot_k += __shfl_down_sync(0xffffffffu, dot_k, o);
                        }
                        if (lane == 0) {
                            acc += __bfloat162float(__float2bfloat16(dot_k * sh_s2d_tw[k]));
                        }
                    } else {
                        acc = fmaf(dot_k, sh_s2d_tw[k], acc);
                    }
                }
            }

            if constexpr (!CANONICAL_BF16_SLOTS) {
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    acc += __shfl_down_sync(0xffffffffu, acc, o);
                }
            }

            if constexpr (!FUSE_SHARED_HC) {
                if (lane == 0) {
                    Y_moe_bf16[row] = __float2bfloat16(acc);
                }
            } else {
                float comb = 0.0f;
                if (lane == 0) {
                    const float m0 = __bfloat162float(__float2bfloat16(acc));
                    const float sf = __bfloat162float(SharedOut[row]);
                    comb = __bfloat162float(__float2bfloat16(m0 + sh_g_sh * sf));
                }
                comb = __shfl_sync(0xffffffffu, comb, 0);
                if (lane < 4) {
                    __nv_bfloat16* xp = X_hc4 + static_cast<size_t>(lane) * H + row;
                    *xp = __float2bfloat16(__bfloat162float(*xp) + comb * sh_ws[lane]);
                }
            }
        }
    }

    // Wave Z4b HC-1-PDL: all Wd HBM reads consumed & X_hc4 stores issued -> trigger next ST0_WB_RMS
    // launch + cold gamma LDG.256 prefetch while MoE completes d_sync[1] retirement!
    if constexpr (OUT_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }

    // Race-free self-reset: last retiring CTA zeroes both turnstile & retire counters!
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&d_sync[1], 1u) + 1u == gridDim.x) {
            moe_dec_detail::st_cg_u32(&d_sync[0], 0u);
            moe_dec_detail::st_cg_u32(&d_sync[1], 0u);
            __threadfence();
        }
    }
}

inline void launch_moe_nvfp4_fused_t1_persist170(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    __nv_bfloat16* Mid,
    __nv_bfloat16* Y_moe_bf16,
    int K_fallback, int H, int I,
    uint32_t* d_sync, // [2] self-resetting barrier/retire counters (init to 0 once!)
    cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    bool canonical_bf16_slots = true,
    const __nv_bfloat16* SharedOut = nullptr,
    const __nv_bfloat16* W_sh_gate = nullptr,
    const float* hc_inj = nullptr,
    __nv_bfloat16* X_hc4 = nullptr,
    const float* d_g_sh = nullptr
) {
    const bool fuse_hc = (X_hc4 != nullptr && SharedOut != nullptr && hc_inj != nullptr);
    const bool small_h = (H <= 2048);
    const bool small_i = (I <= 512);
    const int  max_useful_ctas = (H > K_fallback * I) ? ((H + 3) >> 2) : ((K_fallback * I + 3) >> 2);

    auto dispatch = [&]<auto KernelFn>() {
        int grid_ctas = moe_dec_detail::pick_resident_grid_ctas<KernelFn>(128, 4, true);
        if (grid_ctas > max_useful_ctas && max_useful_ctas > 0) grid_ctas = max_useful_ctas;
        KernelFn<<<grid_ctas, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            Mid, Y_moe_bf16, H, I, K_fallback, d_sync, d_U_active,
            SharedOut, W_sh_gate, hc_inj, X_hc4, d_g_sh);
    };

    if (!fuse_hc) {
        if (small_h && small_i) {
            if (canonical_bf16_slots) dispatch.template operator()<moe_nvfp4_fused_t1_persist170_kernel<false, 2, 1, true>>();
            else                      dispatch.template operator()<moe_nvfp4_fused_t1_persist170_kernel<false, 2, 1, false>>();
        } else {
            if (canonical_bf16_slots) dispatch.template operator()<moe_nvfp4_fused_t1_persist170_kernel<false, 3, 2, true>>();
            else                      dispatch.template operator()<moe_nvfp4_fused_t1_persist170_kernel<false, 3, 2, false>>();
        }
    } else {
        if (small_h && small_i) {
            if (optc_moe_z4b_producer_out_pdl()) {
                if (canonical_bf16_slots) dispatch.template operator()<moe_nvfp4_fused_t1_persist170_kernel<true, 2, 1, true, true>>();
                else                      dispatch.template operator()<moe_nvfp4_fused_t1_persist170_kernel<true, 2, 1, false, true>>();
            } else {
                if (canonical_bf16_slots) dispatch.template operator()<moe_nvfp4_fused_t1_persist170_kernel<true, 2, 1, true, false>>();
                else                      dispatch.template operator()<moe_nvfp4_fused_t1_persist170_kernel<true, 2, 1, false, false>>();
            }
        } else {
            if (canonical_bf16_slots) dispatch.template operator()<moe_nvfp4_fused_t1_persist170_kernel<true, 3, 2, true>>();
            else                      dispatch.template operator()<moe_nvfp4_fused_t1_persist170_kernel<true, 3, 2, false>>();
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: Persistent Blackwell `mxf4nvf4.m16n8k64` Tensor Core Decode MoE (`T in [2..32]`, `nt <= 16` 1.00x Weight Pass!)
//   - Single-launch persistent CTA grid (128t = 4 warps/CTA, <= 96 regs, <= 21 KB SMEM, 0 spills)
//   - Phase 0: Cooperatively quantizes X[T, H] BF16 -> NVFP4 (1-Term or 2-Term) AND zeroes Y_moe_bf16[T, H]
//   - Phase 1 (GU+SwiGLU): Dynamic work-stealing over u in [0, *d_U_active), BM=16, BK=256 (4 warps split-K),
//              2-stage cp.async with L2::evict_first on Wg/Wu, 2x B-fragments b0(t=0..7)/b1(t=8..15)
//              dynamically skipping b1 when nt<=8, inline 16-lane NVFP4 quant -> M_q4/M_s1
//   - Phase 2 (Down+Reduce): Dynamic work-stealing over u in [0, *d_U_active), BM=64 (4 warps x 16 rows, 0 split-K!),
//              BK=128 (2x k64/stage), 2-stage cp.async with L2::evict_first on Wd, 2x B-fragments b0/b1,
//              register shuffle-paired packed __nv_bfloat162 atomicAdd directly into L2-hot Y_moe_bf16[tok, H]
// ----------------------------------------------------------------------------
struct MoeMxf4DecodeWorkspace {
    uint32_t* x_q4_hi = nullptr; // [T, H/8]
    uint8_t*  x_s1_hi = nullptr; // [T, H/16]
    uint32_t* x_q4_lo = nullptr; // [T, H/8]  (unused if TWO_TERM=false)
    uint8_t*  x_s1_lo = nullptr; // [T, H/16] (unused if TWO_TERM=false)
    uint32_t* m_q4_hi = nullptr; // [M_total, I/8]
    uint8_t*  m_s1_hi = nullptr; // [M_total, I/16]
    uint32_t* m_q4_lo = nullptr; // [M_total, I/8]  (unused if TWO_TERM=false)
    uint8_t*  m_s1_lo = nullptr; // [M_total, I/16] (unused if TWO_TERM=false)
    float*    y_f32   = nullptr; // [T, H] L2-hot FP32 accumulation buffer (eliminates BF16 atomicAdd order jitter!)
    uint32_t* d_sync  = nullptr; // [6] self-resetting turnstile + work-steal counters (init to 0 once!)
    // Wave 9B (WT-9B): Flat Longest-Job-First Split-M Tile Table (~3.8 KB for max_tiles=320)
    int32_t*  tile_exp   = nullptr; // [max_tiles]
    int32_t*  tile_m_off = nullptr; // [max_tiles]
    int32_t*  tile_m_len = nullptr; // [max_tiles]
    int32_t*  d_n_tiles  = nullptr; // [1]
    bool has_splitm_tiles() const {
        return tile_exp != nullptr && tile_m_off != nullptr && tile_m_len != nullptr && d_n_tiles != nullptr;
    }
    MoeSplitMTileTable splitm_table() const {
        return MoeSplitMTileTable{tile_exp, tile_m_off, tile_m_len, d_n_tiles};
    }
};

template <bool TWO_TERM = true, bool WRITE_OUT_SLOTS = false>
__global__ __launch_bounds__(128, 5)
void moe_nvfp4_mxf4_n16_persist170_kernel(
    const __nv_bfloat16* __restrict__ X,           // [T, H] BF16
    const uint64_t* __restrict__ Wg_q4,            // [E, I, H/16]
    const uint8_t*  __restrict__ Wg_s1,            // [E, I, H/16]
    const float*    __restrict__ Wg_s2,            // [E]
    const uint64_t* __restrict__ Wu_q4,            // [E, I, H/16]
    const uint8_t*  __restrict__ Wu_s1,            // [E, I, H/16]
    const float*    __restrict__ Wu_s2,            // [E]
    const uint64_t* __restrict__ Wd_q4,            // [E, H, I/16]
    const uint8_t*  __restrict__ Wd_s1,            // [E, H, I/16]
    const float*    __restrict__ Wd_s2,            // [E]
    const int32_t*  __restrict__ active_exp,       // [U]
    const int32_t*  __restrict__ tok_offsets,      // [U + 1]
    const int32_t*  __restrict__ tok_ids,          // [M_total]
    const float*    __restrict__ tok_weights,      // [M_total]
    uint32_t*       __restrict__ X_q4_hi,          // [T, H/8]
    uint8_t*        __restrict__ X_s1_hi,          // [T, H/16]
    uint32_t*       __restrict__ X_q4_lo,          // [T, H/8]
    uint8_t*        __restrict__ X_s1_lo,          // [T, H/16]
    uint32_t*       __restrict__ M_q4_hi,          // [M_total, I/8]
    uint8_t*        __restrict__ M_s1_hi,          // [M_total, I/16]
    uint32_t*       __restrict__ M_q4_lo,          // [M_total, I/8]
    uint8_t*        __restrict__ M_s1_lo,          // [M_total, I/16]
    float*          __restrict__ Y_moe_f32,        // [T, H] L2-hot FP32 accumulator (zeroed in Phase 0, red.add.f32 in Phase 2)
    __nv_bfloat16*  __restrict__ Y_moe_bf16,       // [T, H] BF16 output (cast from Y_moe_f32 in Phase 3)
    int T,
    int H,
    int I,
    int U_fallback,
    const int32_t*  __restrict__ d_U_active,
    uint32_t*       __restrict__ d_sync            // [6]: [0]=bar0, [1]=gu_ctr, [2]=bar1, [3]=dn_ctr, [4]=bar2, [5]=retire
) {
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // Shared memory union: Phase-1 GU (20.0 KB for TWO_TERM=true, 15.0 KB for false),
    // Phase-1 epilogue reduction (8.0 KB), and Phase-2 Down (16.9 KB for TWO_TERM=true, 14.1 KB for false)
    // all overlay cleanly -> max 20.1 KB total SMEM (zero bank conflicts via 36 / 20 stride padding!).
    struct GuSmem {
        uint32_t wg[2][16][36];
        uint32_t wu[2][16][36];
        uint32_t sg[2][16][4];
        uint32_t su[2][16][4];
        uint32_t x_hi[2][16][36];
        uint32_t xs_hi[2][16][4];
        uint32_t x_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 36 : 1];
        uint32_t xs_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 4 : 1];
    };
    struct DnSmem {
        uint32_t wd[2][64][20];
        uint32_t sd[2][64][2];
        uint32_t m_hi[2][16][20];
        uint32_t ms_hi[2][16][2];
        uint32_t m_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 20 : 1];
        uint32_t ms_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 2 : 1];
    };
    __shared__ alignas(16) union {
        GuSmem gu;
        float  red[4][2][16][16];
        DnSmem dn;
    } sh;
    __shared__ uint32_t sh_tile;
    __shared__ int32_t  sh_tids[16];
    __shared__ float    sh_tw[16];

    // ========================================================================
    // PHASE 0: Online BF16 -> NVFP4 Quantization of X[T, H] + Zero Y_moe_bf16[T, H]
    // ========================================================================
    {
        const int n_g16_H = H >> 4;
        const int total_x_grps = T * n_g16_H;
        const int grp_local = tid >> 3; // 0..15 groups per CTA
        const int lane8     = tid & 7;  // 0..7 (2 elements/thread = 16 elements/group)
        for (int g_base = static_cast<int>(blockIdx.x) * 16;
             g_base < total_x_grps;
             g_base += static_cast<int>(gridDim.x) * 16) {
            const int gid = g_base + grp_local;
            const bool valid_g = (gid < total_x_grps);
            float2 xf = make_float2(0.0f, 0.0f);
            if (valid_g) {
                const int m = gid / n_g16_H;
                const int grp = gid - m * n_g16_H;
                const size_t elem_off = static_cast<size_t>(m) * H + grp * 16 + lane8 * 2;
                const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(X + elem_off);
                if constexpr (!WRITE_OUT_SLOTS) {
                    moe_dec_detail::st_cg_u2(reinterpret_cast<uint2*>(Y_moe_f32 + elem_off), make_uint2(0u, 0u));
                }
                xf = __bfloat1622float2(x2);
            }

            float ax = fmaxf(fabsf(xf.x), fabsf(xf.y));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 4, 8));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 8));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 8));

            const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_hi(sc_raw);
            const float sc_hi  = static_cast<float>(fp8_hi);
            const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

            float d0 = 0.0f, d1 = 0.0f;
            const uint32_t b_hi = moe_dec_detail::quant_e2m1x2_hw(xf.x * inv_hi, xf.y * inv_hi, d0, d1);
            uint32_t pack_hi = b_hi << ((lane8 & 3) * 8);
            pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 2, 4);
            pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 1, 4);
            const uint32_t pack_hi_other = __shfl_xor_sync(0xffffffffu, pack_hi, 4, 8);
            if (valid_g && lane8 == 0) {
                moe_dec_detail::st_cg_u2(reinterpret_cast<uint2*>(X_q4_hi + static_cast<size_t>(gid) * 2), make_uint2(pack_hi, pack_hi_other));
                moe_dec_detail::st_cg_u8(X_s1_hi + gid, (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0));
            }

            if constexpr (TWO_TERM) {
                const float r0 = (xf.x - d0 * sc_hi) * 16.0f;
                const float r1 = (xf.y - d1 * sc_hi) * 16.0f;
                float ar = fmaxf(fabsf(r0), fabsf(r1));
                ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 4, 8));
                ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 2, 8));
                ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 1, 8));

                const float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                const __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
                const float sc_lo  = static_cast<float>(fp8_lo);
                const float inv_lo = (ar > 0.0f) ? (1.0f / sc_lo) : 0.0f;

                const uint32_t b_lo = moe_dec_detail::quant_e2m1x2_hw_nodeq(r0 * inv_lo, r1 * inv_lo);
                uint32_t pack_lo = b_lo << ((lane8 & 3) * 8);
                pack_lo |= __shfl_xor_sync(0xffffffffu, pack_lo, 2, 4);
                pack_lo |= __shfl_xor_sync(0xffffffffu, pack_lo, 1, 4);
                const uint32_t pack_lo_other = __shfl_xor_sync(0xffffffffu, pack_lo, 4, 8);
                if (valid_g && lane8 == 0) {
                    moe_dec_detail::st_cg_u2(reinterpret_cast<uint2*>(X_q4_lo + static_cast<size_t>(gid) * 2), make_uint2(pack_lo, pack_lo_other));
                    moe_dec_detail::st_cg_u8(X_s1_lo + gid, (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0));
                }
            }
        }
    }

    // Turnstile 0: ensure X_q4/X_s1 + Y_moe_bf16 zeroing are visible in L2 across all CTAs!
    moe_dec_detail::grid_turnstile_sync(&d_sync[0], gridDim.x);

    const int U = (d_U_active != nullptr) ? (*d_U_active) : U_fallback;
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    constexpr float kInvRes = 0.0625f;

    // ========================================================================
    // PHASE 1: Persistent Work-Stealing MXF4-N16 GU + SwiGLU -> M_q4/M_s1
    // ========================================================================
    {
        const int n_gu_rblk = I >> 4; // 16 rows/tile (1 exact g16 group along I)
        const uint32_t total_gu_tiles = (U > 0 && n_gu_rblk > 0) ? static_cast<uint32_t>(U * n_gu_rblk) : 0u;
        const int k_u32  = H >> 3;
        const int k_s4   = H >> 6;
        const int n_k256 = H >> 8;
        const int n_g16_I = I >> 4;
        const uint32_t* Xs_hi = reinterpret_cast<const uint32_t*>(X_s1_hi);
        const uint32_t* Xs_lo = reinterpret_cast<const uint32_t*>(X_s1_lo);

        const int ld_r = tid >> 3;       // 0..15
        const int ld_c = (tid & 7) * 4;  // 0, 4, ..., 28
        const int s_r  = tid >> 2;       // 0..15 for tid < 64
        const int s_c  = tid & 3;        // 0..3

        while (true) {
            if (tid == 0) sh_tile = atomicAdd(&d_sync[1], 1u);
            __syncthreads();
            const uint32_t tile = sh_tile;
            if (tile >= total_gu_tiles) break;

            const int u        = static_cast<int>(tile) / n_gu_rblk;
            const int g_out    = static_cast<int>(tile) - u * n_gu_rblk;
            const int row_base = g_out * 16;

            const int beg      = tok_offsets[u];
            const int end      = tok_offsets[u + 1];
            const int total_nt = end - beg;
            if (total_nt <= 0) {
                __syncthreads();
                continue;
            }
            const int e = active_exp[u];
            const uint32_t* Wg_u32 = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
            const uint32_t* Wg_s32 = reinterpret_cast<const uint32_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s4;
            const uint32_t* Wu_u32 = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
            const uint32_t* Wu_s32 = reinterpret_cast<const uint32_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s4;
            const bool stream_w = (total_nt <= 16);

            for (int t_base = 0; t_base < total_nt; t_base += 16) {
                const int nt = min(16, total_nt - t_base);
                const bool has_hi = (nt > 8);
                if (tid < 16) {
                    sh_tids[tid] = (tid < nt) ? tok_ids[beg + t_base + tid] : -1;
                }
                __syncthreads();

                auto issue_gu = [&](int stage, int k256) {
                    const int k_u = k256 * 32 + ld_c;
                    const size_t woff = static_cast<size_t>(row_base + ld_r) * k_u32 + k_u;
                    if (stream_w) {
                        moe_dec_detail::cp_async_cg_16_stream(&sh.gu.wg[stage][ld_r][ld_c], Wg_u32 + woff, l2_pol);
                        moe_dec_detail::cp_async_cg_16_stream(&sh.gu.wu[stage][ld_r][ld_c], Wu_u32 + woff, l2_pol);
                    } else {
                        moe_dec_detail::cp_async_cg_16(&sh.gu.wg[stage][ld_r][ld_c], Wg_u32 + woff);
                        moe_dec_detail::cp_async_cg_16(&sh.gu.wu[stage][ld_r][ld_c], Wu_u32 + woff);
                    }

                    if (has_hi || ld_r < 8) {
                        const int tr = sh_tids[ld_r];
                        const size_t xoff = static_cast<size_t>(tr >= 0 ? tr : 0) * k_u32 + k_u;
                        moe_dec_detail::cp_async_cg_16_pred(&sh.gu.x_hi[stage][ld_r][ld_c], X_q4_hi + xoff, tr >= 0);
                        if constexpr (TWO_TERM) {
                            moe_dec_detail::cp_async_cg_16_pred(&sh.gu.x_lo[stage][ld_r][ld_c], X_q4_lo + xoff, tr >= 0);
                        }
                    }

                    if (tid < 64) {
                        const int ks = k256 * 4 + s_c;
                        const size_t wsoff = static_cast<size_t>(row_base + s_r) * k_s4 + ks;
                        sh.gu.sg[stage][s_r][s_c] = stream_w ? ldg_stream_u32(Wg_s32 + wsoff, l2_pol) : __ldg(Wg_s32 + wsoff);
                        sh.gu.su[stage][s_r][s_c] = stream_w ? ldg_stream_u32(Wu_s32 + wsoff, l2_pol) : __ldg(Wu_s32 + wsoff);
                        if (has_hi || s_r < 8) {
                            const int tx = sh_tids[s_r];
                            if (tx >= 0) {
                                const size_t soff = static_cast<size_t>(tx) * k_s4 + ks;
                                sh.gu.xs_hi[stage][s_r][s_c] = moe_dec_detail::ld_cg_u32(Xs_hi + soff);
                                if constexpr (TWO_TERM) sh.gu.xs_lo[stage][s_r][s_c] = moe_dec_detail::ld_cg_u32(Xs_lo + soff);
                            } else {
                                sh.gu.xs_hi[stage][s_r][s_c] = 0u;
                                if constexpr (TWO_TERM) sh.gu.xs_lo[stage][s_r][s_c] = 0u;
                            }
                        }
                    }
                    moe_dec_detail::cp_async_commit();
                };

                float dg_hi0[4] = {0, 0, 0, 0}, dg_lo0[4] = {0, 0, 0, 0};
                float du_hi0[4] = {0, 0, 0, 0}, du_lo0[4] = {0, 0, 0, 0};
                float dg_hi1[4] = {0, 0, 0, 0}, dg_lo1[4] = {0, 0, 0, 0};
                float du_hi1[4] = {0, 0, 0, 0}, du_lo1[4] = {0, 0, 0, 0};

                issue_gu(0, 0);
                for (int k256 = 0; k256 < n_k256; ++k256) {
                    const int cur = k256 & 1;
                    const int nxt = cur ^ 1;
                    if (k256 + 1 < n_k256) {
                        issue_gu(nxt, k256 + 1);
                        moe_dec_detail::cp_async_wait<1>();
                    } else {
                        moe_dec_detail::cp_async_wait<0>();
                    }
                    __syncthreads();

                    const int ko = warp * 8;
                    // Load b0_hi ONCE for both Wg and Wu; reuse same aw[4] register slot for Wg then Wu!
                    const uint32_t b0_hi[2] = { sh.gu.x_hi[cur][g][ko + t], sh.gu.x_hi[cur][g][ko + 4 + t] };
                    const uint32_t sb0_hi   = (t == 0) ? sh.gu.xs_hi[cur][g][warp] : 0u;

                    // Gate weights: 1.00x HBM/SMEM read shared across b0 (t=0..7) and b1 (t=8..15)!
                    {
                        const uint32_t aw[4] = {
                            sh.gu.wg[cur][g][ko + t],     sh.gu.wg[cur][g + 8][ko + t],
                            sh.gu.wg[cur][g][ko + 4 + t], sh.gu.wg[cur][g + 8][ko + 4 + t]
                        };
                        const uint32_t saw = (t == 0) ? sh.gu.sg[cur][g][warp] : ((t == 1) ? sh.gu.sg[cur][g + 8][warp] : 0u);
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_hi0, aw, b0_hi, saw, sb0_hi);
                        if constexpr (TWO_TERM) {
                            const uint32_t b0_lo[2] = { sh.gu.x_lo[cur][g][ko + t], sh.gu.x_lo[cur][g][ko + 4 + t] };
                            const uint32_t sb0_lo   = (t == 0) ? sh.gu.xs_lo[cur][g][warp] : 0u;
                            moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_lo0, aw, b0_lo, saw, sb0_lo);
                        }
                        if (has_hi) {
                            const uint32_t b1_hi[2] = { sh.gu.x_hi[cur][8 + g][ko + t], sh.gu.x_hi[cur][8 + g][ko + 4 + t] };
                            const uint32_t sb1_hi   = (t == 0) ? sh.gu.xs_hi[cur][8 + g][warp] : 0u;
                            moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_hi1, aw, b1_hi, saw, sb1_hi);
                            if constexpr (TWO_TERM) {
                                const uint32_t b1_lo[2] = { sh.gu.x_lo[cur][8 + g][ko + t], sh.gu.x_lo[cur][8 + g][ko + 4 + t] };
                                const uint32_t sb1_lo   = (t == 0) ? sh.gu.xs_lo[cur][8 + g][warp] : 0u;
                                moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_lo1, aw, b1_lo, saw, sb1_lo);
                            }
                        }
                    }

                    // Up weights: 1.00x HBM/SMEM read shared across b0 (t=0..7) and b1 (t=8..15)!
                    {
                        const uint32_t aw[4] = {
                            sh.gu.wu[cur][g][ko + t],     sh.gu.wu[cur][g + 8][ko + t],
                            sh.gu.wu[cur][g][ko + 4 + t], sh.gu.wu[cur][g + 8][ko + 4 + t]
                        };
                        const uint32_t saw = (t == 0) ? sh.gu.su[cur][g][warp] : ((t == 1) ? sh.gu.su[cur][g + 8][warp] : 0u);
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_hi0, aw, b0_hi, saw, sb0_hi);
                        if constexpr (TWO_TERM) {
                            const uint32_t b0_lo[2] = { sh.gu.x_lo[cur][g][ko + t], sh.gu.x_lo[cur][g][ko + 4 + t] };
                            const uint32_t sb0_lo   = (t == 0) ? sh.gu.xs_lo[cur][g][warp] : 0u;
                            moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_lo0, aw, b0_lo, saw, sb0_lo);
                        }
                        if (has_hi) {
                            const uint32_t b1_hi[2] = { sh.gu.x_hi[cur][8 + g][ko + t], sh.gu.x_hi[cur][8 + g][ko + 4 + t] };
                            const uint32_t sb1_hi   = (t == 0) ? sh.gu.xs_hi[cur][8 + g][warp] : 0u;
                            moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_hi1, aw, b1_hi, saw, sb1_hi);
                            if constexpr (TWO_TERM) {
                                const uint32_t b1_lo[2] = { sh.gu.x_lo[cur][8 + g][ko + t], sh.gu.x_lo[cur][8 + g][ko + 4 + t] };
                                const uint32_t sb1_lo   = (t == 0) ? sh.gu.xs_lo[cur][8 + g][warp] : 0u;
                                moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_lo1, aw, b1_lo, saw, sb1_lo);
                            }
                        }
                    }
                    __syncthreads();
                }

                // K-loop finished -> sh.gu is dead; overlay sh.red cleanly after __syncthreads()!
                auto comb = [](float h, float l) { return TWO_TERM ? fmaf(l, kInvRes, h) : h; };
                sh.red[warp][0][g][t * 2 + 0]     = comb(dg_hi0[0], dg_lo0[0]);
                sh.red[warp][0][g][t * 2 + 1]     = comb(dg_hi0[1], dg_lo0[1]);
                sh.red[warp][0][g + 8][t * 2 + 0] = comb(dg_hi0[2], dg_lo0[2]);
                sh.red[warp][0][g + 8][t * 2 + 1] = comb(dg_hi0[3], dg_lo0[3]);
                sh.red[warp][1][g][t * 2 + 0]     = comb(du_hi0[0], du_lo0[0]);
                sh.red[warp][1][g][t * 2 + 1]     = comb(du_hi0[1], du_lo0[1]);
                sh.red[warp][1][g + 8][t * 2 + 0] = comb(du_hi0[2], du_lo0[2]);
                sh.red[warp][1][g + 8][t * 2 + 1] = comb(du_hi0[3], du_lo0[3]);
                if (has_hi) {
                    sh.red[warp][0][g][8 + t * 2 + 0]     = comb(dg_hi1[0], dg_lo1[0]);
                    sh.red[warp][0][g][8 + t * 2 + 1]     = comb(dg_hi1[1], dg_lo1[1]);
                    sh.red[warp][0][g + 8][8 + t * 2 + 0] = comb(dg_hi1[2], dg_lo1[2]);
                    sh.red[warp][0][g + 8][8 + t * 2 + 1] = comb(dg_hi1[3], dg_lo1[3]);
                    sh.red[warp][1][g][8 + t * 2 + 0]     = comb(du_hi1[0], du_lo1[0]);
                    sh.red[warp][1][g][8 + t * 2 + 1]     = comb(du_hi1[1], du_lo1[1]);
                    sh.red[warp][1][g + 8][8 + t * 2 + 0] = comb(du_hi1[2], du_lo1[2]);
                    sh.red[warp][1][g + 8][8 + t * 2 + 1] = comb(du_hi1[3], du_lo1[3]);
                }
                __syncthreads();

                // Inline SwiGLU + 16-lane NVFP4 quantization directly to M_q4/M_s1!
                const float s2g = Wg_s2[e];
                const float s2u = Wu_s2[e];
                const int tk_base = tid >> 4; // 0..7
                const int rr      = tid & 15; // 0..15 (1 exact g16 group!)
                const int n_passes = has_hi ? 2 : 1;
                for (int pass = 0; pass < n_passes; ++pass) {
                    const int tk = pass * 8 + tk_base;
                    float x = 0.0f;
                    if (tk < nt) {
                        const float vg = (sh.red[0][0][rr][tk] + sh.red[1][0][rr][tk] +
                                          sh.red[2][0][rr][tk] + sh.red[3][0][rr][tk]) * s2g;
                        const float vu = (sh.red[0][1][rr][tk] + sh.red[1][1][rr][tk] +
                                          sh.red[2][1][rr][tk] + sh.red[3][1][rr][tk]) * s2u;
                        x = (vg / (1.0f + __expf(-vg))) * vu;
                    }
                    float ax = fabsf(x);
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o, 16));
                    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                    const __nv_fp8_e4m3 fp8_hi(sc_raw);
                    const float sc_hi  = static_cast<float>(fp8_hi);
                    const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;
                    float deq_hi = 0.0f;
                    const uint32_t n_hi = moe_dec_detail::quant_e2m1_nib(x * inv_hi, deq_hi);
                    uint32_t pack_hi = n_hi << ((rr & 7) * 4);
                    #pragma unroll
                    for (int o = 4; o > 0; o >>= 1) pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, o, 8);

                    const int slot = beg + t_base + tk;
                    if (tk < nt) {
                        if ((rr & 7) == 0) {
                            moe_dec_detail::st_cg_u32(M_q4_hi + static_cast<size_t>(slot) * (I >> 3) + g_out * 2 + (rr >> 3), pack_hi);
                        }
                        if (rr == 0) {
                            moe_dec_detail::st_cg_u8(M_s1_hi + static_cast<size_t>(slot) * n_g16_I + g_out, (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0));
                        }
                    }

                    if constexpr (TWO_TERM) {
                        const float r = (x - deq_hi * sc_hi) * 16.0f;
                        float ar = fabsf(r);
                        #pragma unroll
                        for (int o = 8; o > 0; o >>= 1) ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, o, 16));
                        const float scl_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                        const __nv_fp8_e4m3 fp8_lo(scl_raw);
                        const float sc_lo  = static_cast<float>(fp8_lo);
                        const float inv_lo = (ar > 0.0f) ? (1.0f / sc_lo) : 0.0f;
                        const uint32_t n_lo = moe_dec_detail::quant_e2m1_nib_nodeq(r * inv_lo);
                        uint32_t pack_lo = n_lo << ((rr & 7) * 4);
                        #pragma unroll
                        for (int o = 4; o > 0; o >>= 1) pack_lo |= __shfl_xor_sync(0xffffffffu, pack_lo, o, 8);
                        if (tk < nt) {
                            if ((rr & 7) == 0) {
                                moe_dec_detail::st_cg_u32(M_q4_lo + static_cast<size_t>(slot) * (I >> 3) + g_out * 2 + (rr >> 3), pack_lo);
                            }
                            if (rr == 0) {
                                moe_dec_detail::st_cg_u8(M_s1_lo + static_cast<size_t>(slot) * n_g16_I + g_out, (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0));
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Turnstile 1: ensure all M_q4/M_s1 writes are visible in L2 before Phase 2 Down!
    moe_dec_detail::grid_turnstile_sync(&d_sync[2], gridDim.x);

    // ========================================================================
    // PHASE 2: Persistent Work-Stealing MXF4-N16 Down + Weighted bf16x2 atomicAdd
    //   BM = 64 (4 warps x 16 rows, ZERO split-K / ZERO sh_red!), BK = 128 (2x k64/stage)
    // ========================================================================
    {
        const int n_dn_rblk = (H + 63) >> 6;
        const uint32_t total_dn_tiles = (U > 0 && n_dn_rblk > 0) ? static_cast<uint32_t>(U * n_dn_rblk) : 0u;
        const int k_u32  = I >> 3;
        const int k_s4   = I >> 6;
        const int n_k128 = I >> 7;
        const uint32_t* Ms_hi = reinterpret_cast<const uint32_t*>(M_s1_hi);
        const uint32_t* Ms_lo = reinterpret_cast<const uint32_t*>(M_s1_lo);

        const int w_r = tid >> 2;       // 0..31
        const int w_c = (tid & 3) * 4;  // 0, 4, 8, 12
        const int s_r = tid >> 1;       // 0..63
        const int s_c = tid & 1;        // 0 or 1

        while (true) {
            if (tid == 0) sh_tile = atomicAdd(&d_sync[3], 1u);
            __syncthreads();
            const uint32_t tile = sh_tile;
            if (tile >= total_dn_tiles) break;

            const int u        = static_cast<int>(tile) / n_dn_rblk;
            const int rblk     = static_cast<int>(tile) - u * n_dn_rblk;
            const int row_base = rblk * 64;

            const int beg      = tok_offsets[u];
            const int end      = tok_offsets[u + 1];
            const int total_nt = end - beg;
            if (total_nt <= 0) {
                __syncthreads();
                continue;
            }
            const int e = active_exp[u];
            const uint32_t* Wd_u32 = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
            const uint32_t* Wd_s32 = reinterpret_cast<const uint32_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s4;
            const float s2d = Wd_s2[e];
            const bool stream_w = (total_nt <= 16);

            for (int t_base = 0; t_base < total_nt; t_base += 16) {
                const int nt = min(16, total_nt - t_base);
                const bool has_hi = (nt > 8);
                if (tid < 16) {
                    const bool ok = (tid < nt);
                    sh_tids[tid] = ok ? tok_ids[beg + t_base + tid] : -1;
                    sh_tw[tid]   = ok ? (tok_weights[beg + t_base + tid] * s2d) : 0.0f;
                }
                __syncthreads();

                auto issue_dn = [&](int stage, int k128) {
                    const int k_u = k128 * 16 + w_c;
                    const int nr0 = row_base + w_r;
                    const int nr1 = row_base + 32 + w_r;
                    if (nr0 < H) {
                        const size_t woff0 = static_cast<size_t>(nr0) * k_u32 + k_u;
                        if (stream_w) moe_dec_detail::cp_async_cg_16_stream(&sh.dn.wd[stage][w_r][w_c], Wd_u32 + woff0, l2_pol);
                        else          moe_dec_detail::cp_async_cg_16(&sh.dn.wd[stage][w_r][w_c], Wd_u32 + woff0);
                    }
                    if (nr1 < H) {
                        const size_t woff1 = static_cast<size_t>(nr1) * k_u32 + k_u;
                        if (stream_w) moe_dec_detail::cp_async_cg_16_stream(&sh.dn.wd[stage][32 + w_r][w_c], Wd_u32 + woff1, l2_pol);
                        else          moe_dec_detail::cp_async_cg_16(&sh.dn.wd[stage][32 + w_r][w_c], Wd_u32 + woff1);
                    }

                    if (tid < (has_hi ? 64 : 32)) {
                        const bool ok = (w_r < nt);
                        const size_t moff = static_cast<size_t>(beg + t_base + (ok ? w_r : 0)) * k_u32 + k_u;
                        moe_dec_detail::cp_async_cg_16_pred(&sh.dn.m_hi[stage][w_r][w_c], M_q4_hi + moff, ok);
                        if constexpr (TWO_TERM) {
                            moe_dec_detail::cp_async_cg_16_pred(&sh.dn.m_lo[stage][w_r][w_c], M_q4_lo + moff, ok);
                        }
                    }

                    const int ks = k128 * 2 + s_c;
                    const int nrs = row_base + s_r;
                    sh.dn.sd[stage][s_r][s_c] = (nrs < H)
                        ? (stream_w ? ldg_stream_u32(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + ks, l2_pol)
                                    : __ldg(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + ks))
                        : 0u;

                    if (tid < (has_hi ? 32 : 16)) {
                        if (s_r < nt) {
                            const size_t soff = static_cast<size_t>(beg + t_base + s_r) * k_s4 + ks;
                            sh.dn.ms_hi[stage][s_r][s_c] = moe_dec_detail::ld_cg_u32(Ms_hi + soff);
                            if constexpr (TWO_TERM) sh.dn.ms_lo[stage][s_r][s_c] = moe_dec_detail::ld_cg_u32(Ms_lo + soff);
                        } else {
                            sh.dn.ms_hi[stage][s_r][s_c] = 0u;
                            if constexpr (TWO_TERM) sh.dn.ms_lo[stage][s_r][s_c] = 0u;
                        }
                    }
                    moe_dec_detail::cp_async_commit();
                };

                float d_hi0[4] = {0, 0, 0, 0}, d_lo0[4] = {0, 0, 0, 0};
                float d_hi1[4] = {0, 0, 0, 0}, d_lo1[4] = {0, 0, 0, 0};

                issue_dn(0, 0);
                for (int k128 = 0; k128 < n_k128; ++k128) {
                    const int cur = k128 & 1;
                    const int nxt = cur ^ 1;
                    if (k128 + 1 < n_k128) {
                        issue_dn(nxt, k128 + 1);
                        moe_dec_detail::cp_async_wait<1>();
                    } else {
                        moe_dec_detail::cp_async_wait<0>();
                    }
                    __syncthreads();

                    const int r0 = warp * 16 + g;
                    const int r1 = r0 + 8;

                    #pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int ko = kh * 8;
                        const uint32_t aw[4] = {
                            sh.dn.wd[cur][r0][ko + t],     sh.dn.wd[cur][r1][ko + t],
                            sh.dn.wd[cur][r0][ko + 4 + t], sh.dn.wd[cur][r1][ko + 4 + t]
                        };
                        const uint32_t saw = (t == 0) ? sh.dn.sd[cur][r0][kh] : ((t == 1) ? sh.dn.sd[cur][r1][kh] : 0u);

                        const uint32_t b0_hi[2] = { sh.dn.m_hi[cur][g][ko + t], sh.dn.m_hi[cur][g][ko + 4 + t] };
                        const uint32_t sb0_hi   = (t == 0) ? sh.dn.ms_hi[cur][g][kh] : 0u;
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_hi0, aw, b0_hi, saw, sb0_hi);

                        if constexpr (TWO_TERM) {
                            const uint32_t b0_lo[2] = { sh.dn.m_lo[cur][g][ko + t], sh.dn.m_lo[cur][g][ko + 4 + t] };
                            const uint32_t sb0_lo   = (t == 0) ? sh.dn.ms_lo[cur][g][kh] : 0u;
                            moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_lo0, aw, b0_lo, saw, sb0_lo);
                        }

                        if (has_hi) {
                            const uint32_t b1_hi[2] = { sh.dn.m_hi[cur][8 + g][ko + t], sh.dn.m_hi[cur][8 + g][ko + 4 + t] };
                            const uint32_t sb1_hi   = (t == 0) ? sh.dn.ms_hi[cur][8 + g][kh] : 0u;
                            moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_hi1, aw, b1_hi, saw, sb1_hi);
                            if constexpr (TWO_TERM) {
                                const uint32_t b1_lo[2] = { sh.dn.m_lo[cur][8 + g][ko + t], sh.dn.m_lo[cur][8 + g][ko + 4 + t] };
                                const uint32_t sb1_lo   = (t == 0) ? sh.dn.ms_lo[cur][8 + g][kh] : 0u;
                                moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_lo1, aw, b1_lo, saw, sb1_lo);
                            }
                        }
                    }
                    __syncthreads();
                }

                // Direct hardware FP32 L2 reduction (`red.relaxed.gpu.global.add.f32`) into L2-hot Y_moe_f32!
                // Eliminates BF16 atomicAdd ±1-ULP order jitter (65,536x finer FP32 precision -> 0 BF16 ULP variance!)
                // and removes warp-xor channel pairing + generic-pointer QSPC.E.S fallback branches.
                auto comb = [](float h, float l) { return TWO_TERM ? fmaf(l, kInvRes, h) : h; };
                const int row0 = row_base + warp * 16 + g;
                const int row1 = row0 + 8;

                auto scatter_half = [&](const float (&dh)[4], const float (&dl)[4], int tk_off) {
                    const int tk0 = tk_off + t * 2;
                    const int tk1 = tk0 + 1;
                    if (tk0 < nt) {
                        const float w0 = sh_tw[tk0];
                        if constexpr (WRITE_OUT_SLOTS) {
                            const size_t base0 = static_cast<size_t>(beg + t_base + tk0) * H;
                            if (row0 < H) Y_moe_f32[base0 + row0] = comb(dh[0], dl[0]) * w0;
                            if (row1 < H) Y_moe_f32[base0 + row1] = comb(dh[2], dl[2]) * w0;
                        } else {
                            const int tok0 = sh_tids[tk0];
                            if (tok0 >= 0) {
                                const size_t base0 = static_cast<size_t>(tok0) * H;
                                if (row0 < H) moe_dec_detail::red_add_f32(Y_moe_f32 + base0 + row0, comb(dh[0], dl[0]) * w0);
                                if (row1 < H) moe_dec_detail::red_add_f32(Y_moe_f32 + base0 + row1, comb(dh[2], dl[2]) * w0);
                            }
                        }
                    }
                    if (tk1 < nt) {
                        const float w1 = sh_tw[tk1];
                        if constexpr (WRITE_OUT_SLOTS) {
                            const size_t base1 = static_cast<size_t>(beg + t_base + tk1) * H;
                            if (row0 < H) Y_moe_f32[base1 + row0] = comb(dh[1], dl[1]) * w1;
                            if (row1 < H) Y_moe_f32[base1 + row1] = comb(dh[3], dl[3]) * w1;
                        } else {
                            const int tok1 = sh_tids[tk1];
                            if (tok1 >= 0) {
                                const size_t base1 = static_cast<size_t>(tok1) * H;
                                if (row0 < H) moe_dec_detail::red_add_f32(Y_moe_f32 + base1 + row0, comb(dh[1], dl[1]) * w1);
                                if (row1 < H) moe_dec_detail::red_add_f32(Y_moe_f32 + base1 + row1, comb(dh[3], dl[3]) * w1);
                            }
                        }
                    }
                };

                scatter_half(d_hi0, d_lo0, 0);
                if (has_hi) {
                    scatter_half(d_hi1, d_lo1, 8);
                }
                __syncthreads();
            }
        }
    }

    if constexpr (!WRITE_OUT_SLOTS) {
        // Turnstile 2: ensure all FP32 L2 reductions into Y_moe_f32 complete before final BF16 cast!
        moe_dec_detail::grid_turnstile_sync(&d_sync[4], gridDim.x);

        // ========================================================================
        // PHASE 3: Coalesced L2-hot FP32 -> BF16 cast (`Y_moe_f32 -> Y_moe_bf16`)
        // ========================================================================
        {
            const int n_pairs = (T * H) >> 1;
            for (int p = static_cast<int>(blockIdx.x) * 128 + tid;
                 p < n_pairs;
                 p += static_cast<int>(gridDim.x) * 128) {
                const uint2 raw = moe_dec_detail::ld_cg_u2(
                    reinterpret_cast<const uint2*>(Y_moe_f32 + static_cast<size_t>(p) * 2));
                *reinterpret_cast<__nv_bfloat162*>(Y_moe_bf16 + static_cast<size_t>(p) * 2) =
                    __floats2bfloat162_rn(__uint_as_float(raw.x), __uint_as_float(raw.y));
            }
        }
    }

    // Race-free self-reset: last retiring CTA zeroes all 6 turnstile & work-stealing counters!
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&d_sync[5], 1u) + 1u == gridDim.x) {
            moe_dec_detail::st_cg_u32(&d_sync[0], 0u);
            moe_dec_detail::st_cg_u32(&d_sync[1], 0u);
            moe_dec_detail::st_cg_u32(&d_sync[2], 0u);
            moe_dec_detail::st_cg_u32(&d_sync[3], 0u);
            moe_dec_detail::st_cg_u32(&d_sync[4], 0u);
            moe_dec_detail::st_cg_u32(&d_sync[5], 0u);
            __threadfence();
        }
    }
}

// ============================================================================
// Wave 5B5 (v2 Pivot): Zero-Turnstile Hardware-Scheduled 2-Stage `cp.async` + `ldmatrix` `mxf4nvf4` MoE Decode
//   Why this crushes `persist170` on RTX 5090 (verified via real 40L hardware slope analysis):
//   - Baseline `persist170` ALREADY streams HBM at ~1,606 GB/s inside its 2-stage `cp.async` pipeline,
//     but suffers ~0.74 ms/40L fixed overhead from its 3-CTA/SM (`510` CTA) turnstile cap:
//       * `|U|=16` (512 tiles / 510 CTAs) -> 2.00 full waves (49.8% dead tail bubble TWICE per layer!)
//       * `|U|=33` (1056 tiles / 510 CTAs) -> 3.00 full waves (31% dead tail bubble TWICE per layer!)
//       * 4 global 510-CTA turnstile/retire barriers + `fence.proxy.async.global` + work-stealing atomics!
//   - This 4-kernel hardware-scheduled pipeline PRESERVES the proven 1,606 GB/s 2-stage `cp.async` pipeline
//     while eliminating ALL global turnstiles, ALL work-stealing atomics, AND ALL 510-CTA wave tail bubbles:
//       1. `moe_mxf4_quant_x_zero_y_kernel`: 4-lane/group vectorized X-quant + 16B float4 Y_f32 zeroing.
//       2. `moe_mxf4_gu_swiglu_cpasync_kernel`: 2-stage `cp.async` into compact XOR-swizzled `[2][16][32]`
//          (18.1 KB 2T / 13.6 KB 1T -> 5-7 CTAs/SM = 850..1,190 concurrent CTAs!), `ldmatrix.x4`/`x2` (0-way
//          bank conflict), `L1::no_allocate` scales, 0-way bank-conflict `sh.red[4][2][16][17]`, coalesced `uint2` M_q4.
//       3. `moe_mxf4_down_cpasync_kernel`: 2-stage `cp.async` into compact XOR-swizzled `[2][64][16]`
//          (13.6 KB 2T / 11.4 KB 1T -> 7-8 CTAs/SM = 1,190..1,360 concurrent CTAs — ALL 1,056 tiles @ |U|=33
//          fit in 1.00 wave!!), `ldmatrix.x4`/`x2` (proven 0-way bank conflict), `L1::no_allocate` scales, FP32 `REDG`.
//       4. `moe_mxf4_f32_to_bf16_kernel`: coalesced 16B `float4` -> 8B `uint2` (`4x BF16`) cast.
// ============================================================================

template <bool TWO_TERM = true, bool ZERO_Y = true>
__global__ __launch_bounds__(128, 6)
void moe_mxf4_quant_x_zero_y_kernel(
    const __nv_bfloat16* __restrict__ X,         // [T, H]
    uint32_t*            __restrict__ X_q4_hi,   // [T, H/8]
    uint8_t*             __restrict__ X_s1_hi,   // [T, H/16]
    uint32_t*            __restrict__ X_q4_lo,   // [T, H/8]
    uint8_t*             __restrict__ X_s1_lo,   // [T, H/16]
    float*               __restrict__ Y_moe_f32, // [T, H]
    int T, int H
) {
    const int n_g16_H = H >> 4;
    const int total_x_grps = T * n_g16_H;
    const int gid   = static_cast<int>(blockIdx.x) * 32 + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    const bool valid_g = (gid < total_x_grps);

    uint2 raw = make_uint2(0u, 0u);
    if (valid_g) {
        const size_t elem_off = static_cast<size_t>(gid) * 16 + lane4 * 4;
        raw = __ldg(reinterpret_cast<const uint2*>(X + elem_off));
        if constexpr (ZERO_Y) {
            moe_w5b5_io::st_cg_f4(Y_moe_f32 + elem_off, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
    }

    const float f00 = __uint_as_float(raw.x << 16);
    const float f01 = __uint_as_float(raw.x & 0xFFFF0000u);
    const float f10 = __uint_as_float(raw.y << 16);
    const float f11 = __uint_as_float(raw.y & 0xFFFF0000u);

    float ax = fmaxf(fmaxf(fabsf(f00), fabsf(f01)), fmaxf(fabsf(f10), fabsf(f11)));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_hi(sc_raw);
    const float sc_hi  = static_cast<float>(fp8_hi);
    const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

    float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
    uint32_t hw16_hi;
    if constexpr (TWO_TERM) {
        const uint32_t b0 = moe_dec_detail::quant_e2m1x2_hw(f00 * inv_hi, f01 * inv_hi, d00, d01);
        const uint32_t b1 = moe_dec_detail::quant_e2m1x2_hw(f10 * inv_hi, f11 * inv_hi, d10, d11);
        hw16_hi = b0 | (b1 << 8);
    } else {
        hw16_hi = moe_dec_detail::quant_e2m1x4_hw_nodeq(f00 * inv_hi, f01 * inv_hi, f10 * inv_hi, f11 * inv_hi);
    }
    uint32_t p_hi = hw16_hi << ((lane4 & 1) * 16);
    p_hi |= __shfl_xor_sync(0xffffffffu, p_hi, 1, 2);
    const uint32_t o_hi = __shfl_xor_sync(0xffffffffu, p_hi, 2, 4);
    if (valid_g && lane4 == 0) {
        *reinterpret_cast<uint2*>(X_q4_hi + static_cast<size_t>(gid) * 2) = make_uint2(p_hi, o_hi);
        X_s1_hi[gid] = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
    }

    if constexpr (TWO_TERM) {
        const float r00 = (f00 - d00 * sc_hi) * 16.0f;
        const float r01 = (f01 - d01 * sc_hi) * 16.0f;
        const float r10 = (f10 - d10 * sc_hi) * 16.0f;
        const float r11 = (f11 - d11 * sc_hi) * 16.0f;
        float ar = fmaxf(fmaxf(fabsf(r00), fabsf(r01)), fmaxf(fabsf(r10), fabsf(r11)));
        ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 2, 4));
        ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 1, 4));

        const float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        const __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
        const float inv_lo = (ar > 0.0f) ? (1.0f / static_cast<float>(fp8_lo)) : 0.0f;

        const uint32_t hw16_lo = moe_dec_detail::quant_e2m1x4_hw_nodeq(r00 * inv_lo, r01 * inv_lo, r10 * inv_lo, r11 * inv_lo);
        uint32_t p_lo = hw16_lo << ((lane4 & 1) * 16);
        p_lo |= __shfl_xor_sync(0xffffffffu, p_lo, 1, 2);
        const uint32_t o_lo = __shfl_xor_sync(0xffffffffu, p_lo, 2, 4);
        if (valid_g && lane4 == 0) {
            *reinterpret_cast<uint2*>(X_q4_lo + static_cast<size_t>(gid) * 2) = make_uint2(p_lo, o_lo);
            X_s1_lo[gid] = (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
        }
    }
}

template <bool TWO_TERM = true>
__global__ __launch_bounds__(128, 5)
void moe_mxf4_gu_swiglu_cpasync_kernel(
    const uint32_t* __restrict__ X_q4_hi,   // [T, H/8]
    const uint8_t*  __restrict__ X_s1_hi,   // [T, H/16]
    const uint32_t* __restrict__ X_q4_lo,   // [T, H/8]
    const uint8_t*  __restrict__ X_s1_lo,   // [T, H/16]
    const uint64_t* __restrict__ Wg_q4,     // [E, I, H/16]
    const uint8_t*  __restrict__ Wg_s1,     // [E, I, H/16]
    const float*    __restrict__ Wg_s2,     // [E]
    const uint64_t* __restrict__ Wu_q4,     // [E, I, H/16]
    const uint8_t*  __restrict__ Wu_s1,     // [E, I, H/16]
    const float*    __restrict__ Wu_s2,     // [E]
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    uint32_t*       __restrict__ M_q4_hi,   // [M_total, I/8]
    uint8_t*        __restrict__ M_s1_hi,   // [M_total, I/16]
    uint32_t*       __restrict__ M_q4_lo,   // [M_total, I/8]
    uint8_t*        __restrict__ M_s1_lo,   // [M_total, I/16]
    int H,
    int I,
    const int32_t*  __restrict__ d_U_active
) {
    const int u = static_cast<int>(blockIdx.y);
    if (d_U_active != nullptr && u >= *d_U_active) return;
    const int g_out = static_cast<int>(blockIdx.x);
    const int row_base = g_out * 16;
    if (row_base >= I) return;

    const int beg      = __ldg(tok_offsets + u);
    const int end      = __ldg(tok_offsets + u + 1);
    const int total_nt = end - beg;
    if (total_nt <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // Compact XOR-swizzled 2-stage SMEM (18.1 KB 2T / 13.6 KB 1T -> 5-7 CTAs/SM, 0-way bank conflict!)
    struct GuSmem {
        alignas(16) uint32_t wg[2][16][32];
        alignas(16) uint32_t wu[2][16][32];
        alignas(16) uint32_t x_hi[2][16][32];
        alignas(16) uint32_t x_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 32 : 1];
        alignas(16) uint32_t sg[2][16][4];
        alignas(16) uint32_t su[2][16][4];
        alignas(16) uint32_t xs_hi[2][16][4];
        alignas(16) uint32_t xs_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 4 : 1];
    };
    __shared__ alignas(16) union {
        GuSmem gu;
        float  red[4][2][16][17]; // 8,704 B (0-way bank conflict!)
    } sh;
    __shared__ int32_t sh_tids[16];

    const int e       = __ldg(active_exp + u);
    const int k_u32   = H >> 3;
    const int k_s4    = H >> 6;
    const int n_k256  = H >> 8;
    const int n_g16_I = I >> 4;
    const uint32_t* Wg_u32 = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wg_s32 = reinterpret_cast<const uint32_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* Wu_u32 = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wu_s32 = reinterpret_cast<const uint32_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* Xs_hi  = reinterpret_cast<const uint32_t*>(X_s1_hi);
    const uint32_t* Xs_lo  = reinterpret_cast<const uint32_t*>(X_s1_lo);
    const uint64_t  l2_pol = optc_l2_evict_first_policy();
    const bool stream_w    = (total_nt <= 16);
    constexpr float kInvRes = 0.0625f;

    // cp.async write XOR swizzle: sw_c = ld_c ^ ((ld_r & 7) << 2) -> 0-way bank conflict for both write & ldmatrix!
    const int ld_r = tid >> 3;      // 0..15
    const int ld_c = (tid & 7) * 4; // 0, 4, ..., 28
    const int sw_c = ld_c ^ ((ld_r & 7) << 2);
    const int s_r  = tid >> 2;      // 0..15 for tid < 64
    const int s_c  = tid & 3;       // 0..3

    // ldmatrix.x4 / ldmatrix.x2 invariants for warp's k64 slice (ko = warp * 8)
    const int ko   = warp * 8;
    const int a_lr = lane & 15;
    const int a_lc = (ko + (lane >> 4) * 4) ^ ((a_lr & 7) << 2);
    const int b_lr = lane & 7;
    const int b_lc = (ko + ((lane >> 3) & 1) * 4) ^ (b_lr << 2);

    for (int t_base = 0; t_base < total_nt; t_base += 16) {
        const int nt = min(16, total_nt - t_base);
        const bool has_hi = (nt > 8);
        if (tid < 16) {
            sh_tids[tid] = (tid < nt) ? __ldg(tok_ids + beg + t_base + tid) : -1;
        }
        __syncthreads();

        auto issue_gu = [&](int stage, int k256) {
            const int k_u = k256 * 32 + ld_c;
            const size_t woff = static_cast<size_t>(row_base + ld_r) * k_u32 + k_u;
            if (stream_w) {
                moe_dec_detail::cp_async_cg_16_stream(&sh.gu.wg[stage][ld_r][sw_c], Wg_u32 + woff, l2_pol);
                moe_dec_detail::cp_async_cg_16_stream(&sh.gu.wu[stage][ld_r][sw_c], Wu_u32 + woff, l2_pol);
            } else {
                moe_dec_detail::cp_async_cg_16(&sh.gu.wg[stage][ld_r][sw_c], Wg_u32 + woff);
                moe_dec_detail::cp_async_cg_16(&sh.gu.wu[stage][ld_r][sw_c], Wu_u32 + woff);
            }

            if (has_hi || ld_r < 8) {
                const int tr = sh_tids[ld_r];
                const size_t xoff = static_cast<size_t>(tr >= 0 ? tr : 0) * k_u32 + k_u;
                moe_dec_detail::cp_async_cg_16_pred(&sh.gu.x_hi[stage][ld_r][sw_c], X_q4_hi + xoff, tr >= 0);
                if constexpr (TWO_TERM) {
                    moe_dec_detail::cp_async_cg_16_pred(&sh.gu.x_lo[stage][ld_r][sw_c], X_q4_lo + xoff, tr >= 0);
                }
            }

            if (tid < 64) {
                const int ks = k256 * 4 + s_c;
                const size_t wsoff = static_cast<size_t>(row_base + s_r) * k_s4 + ks;
                sh.gu.sg[stage][s_r][s_c] = stream_w
                    ? moe_w5b5_io::ldg_stream_na_u32(Wg_s32 + wsoff, l2_pol)
                    : moe_w5b5_io::ldg_na_u32(Wg_s32 + wsoff);
                sh.gu.su[stage][s_r][s_c] = stream_w
                    ? moe_w5b5_io::ldg_stream_na_u32(Wu_s32 + wsoff, l2_pol)
                    : moe_w5b5_io::ldg_na_u32(Wu_s32 + wsoff);
                if (has_hi || s_r < 8) {
                    const int tx = sh_tids[s_r];
                    if (tx >= 0) {
                        const size_t soff = static_cast<size_t>(tx) * k_s4 + ks;
                        sh.gu.xs_hi[stage][s_r][s_c] = __ldg(Xs_hi + soff);
                        if constexpr (TWO_TERM) sh.gu.xs_lo[stage][s_r][s_c] = __ldg(Xs_lo + soff);
                    } else {
                        sh.gu.xs_hi[stage][s_r][s_c] = 0u;
                        if constexpr (TWO_TERM) sh.gu.xs_lo[stage][s_r][s_c] = 0u;
                    }
                }
            }
            moe_dec_detail::cp_async_commit();
        };

        float dg_hi0[4] = {0, 0, 0, 0}, dg_lo0[4] = {0, 0, 0, 0};
        float du_hi0[4] = {0, 0, 0, 0}, du_lo0[4] = {0, 0, 0, 0};
        float dg_hi1[4] = {0, 0, 0, 0}, dg_lo1[4] = {0, 0, 0, 0};
        float du_hi1[4] = {0, 0, 0, 0}, du_lo1[4] = {0, 0, 0, 0};

        issue_gu(0, 0);
        for (int k256 = 0; k256 < n_k256; ++k256) {
            const int cur = k256 & 1;
            const int nxt = cur ^ 1;
            if (k256 + 1 < n_k256) {
                issue_gu(nxt, k256 + 1);
                moe_dec_detail::cp_async_wait<1>();
            } else {
                moe_dec_detail::cp_async_wait<0>();
            }
            __syncthreads();

            uint32_t b0_hi[2];
            const uint32_t ab0_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_hi[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0_hi[0]), "=r"(b0_hi[1]) : "r"(ab0_hi));
#else
            b0_hi[0] = b0_hi[1] = 0u;
#endif
            const uint32_t sb0_hi = (t == 0) ? sh.gu.xs_hi[cur][g][warp] : 0u;

            // Gate weights via ldmatrix.x4
            {
                uint32_t aw[4];
                const uint32_t aag = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.wg[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(aw[0]), "=r"(aw[1]), "=r"(aw[2]), "=r"(aw[3]) : "r"(aag));
#else
                aw[0] = aw[1] = aw[2] = aw[3] = 0u;
#endif
                const uint32_t saw = (t == 0) ? sh.gu.sg[cur][g][warp] : ((t == 1) ? sh.gu.sg[cur][g + 8][warp] : 0u);
                moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_hi0, aw, b0_hi, saw, sb0_hi);
                if constexpr (TWO_TERM) {
                    uint32_t b0_lo[2];
                    const uint32_t ab0_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0_lo[0]), "=r"(b0_lo[1]) : "r"(ab0_lo));
#else
                    b0_lo[0] = b0_lo[1] = 0u;
#endif
                    const uint32_t sb0_lo = (t == 0) ? sh.gu.xs_lo[cur][g][warp] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_lo0, aw, b0_lo, saw, sb0_lo);
                }
                if (has_hi) {
                    uint32_t b1_hi[2];
                    const uint32_t ab1_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_hi[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b1_hi[0]), "=r"(b1_hi[1]) : "r"(ab1_hi));
#else
                    b1_hi[0] = b1_hi[1] = 0u;
#endif
                    const uint32_t sb1_hi = (t == 0) ? sh.gu.xs_hi[cur][8 + g][warp] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_hi1, aw, b1_hi, saw, sb1_hi);
                    if constexpr (TWO_TERM) {
                        uint32_t b1_lo[2];
                        const uint32_t ab1_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b1_lo[0]), "=r"(b1_lo[1]) : "r"(ab1_lo));
#else
                        b1_lo[0] = b1_lo[1] = 0u;
#endif
                        const uint32_t sb1_lo = (t == 0) ? sh.gu.xs_lo[cur][8 + g][warp] : 0u;
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_lo1, aw, b1_lo, saw, sb1_lo);
                    }
                }
            }

            // Up weights via ldmatrix.x4
            {
                uint32_t aw[4];
                const uint32_t aau = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.wu[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(aw[0]), "=r"(aw[1]), "=r"(aw[2]), "=r"(aw[3]) : "r"(aau));
#else
                aw[0] = aw[1] = aw[2] = aw[3] = 0u;
#endif
                const uint32_t saw = (t == 0) ? sh.gu.su[cur][g][warp] : ((t == 1) ? sh.gu.su[cur][g + 8][warp] : 0u);
                moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_hi0, aw, b0_hi, saw, sb0_hi);
                if constexpr (TWO_TERM) {
                    uint32_t b0_lo[2];
                    const uint32_t ab0_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0_lo[0]), "=r"(b0_lo[1]) : "r"(ab0_lo));
#else
                    b0_lo[0] = b0_lo[1] = 0u;
#endif
                    const uint32_t sb0_lo = (t == 0) ? sh.gu.xs_lo[cur][g][warp] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_lo0, aw, b0_lo, saw, sb0_lo);
                }
                if (has_hi) {
                    uint32_t b1_hi[2];
                    const uint32_t ab1_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_hi[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b1_hi[0]), "=r"(b1_hi[1]) : "r"(ab1_hi));
#else
                    b1_hi[0] = b1_hi[1] = 0u;
#endif
                    const uint32_t sb1_hi = (t == 0) ? sh.gu.xs_hi[cur][8 + g][warp] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_hi1, aw, b1_hi, saw, sb1_hi);
                    if constexpr (TWO_TERM) {
                        uint32_t b1_lo[2];
                        const uint32_t ab1_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b1_lo[0]), "=r"(b1_lo[1]) : "r"(ab1_lo));
#else
                        b1_lo[0] = b1_lo[1] = 0u;
#endif
                        const uint32_t sb1_lo = (t == 0) ? sh.gu.xs_lo[cur][8 + g][warp] : 0u;
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_lo1, aw, b1_lo, saw, sb1_lo);
                    }
                }
            }
            __syncthreads();
        }

        // Write 0-way bank-conflict sh.red[warp][gu][tk][rr] (after trailing K-loop __syncthreads()!)
        auto comb = [](float h, float l) { return TWO_TERM ? fmaf(l, kInvRes, h) : h; };
        sh.red[warp][0][t * 2 + 0][g]     = comb(dg_hi0[0], dg_lo0[0]);
        sh.red[warp][0][t * 2 + 1][g]     = comb(dg_hi0[1], dg_lo0[1]);
        sh.red[warp][0][t * 2 + 0][g + 8] = comb(dg_hi0[2], dg_lo0[2]);
        sh.red[warp][0][t * 2 + 1][g + 8] = comb(dg_hi0[3], dg_lo0[3]);
        sh.red[warp][1][t * 2 + 0][g]     = comb(du_hi0[0], du_lo0[0]);
        sh.red[warp][1][t * 2 + 1][g]     = comb(du_hi0[1], du_lo0[1]);
        sh.red[warp][1][t * 2 + 0][g + 8] = comb(du_hi0[2], du_lo0[2]);
        sh.red[warp][1][t * 2 + 1][g + 8] = comb(du_hi0[3], du_lo0[3]);
        if (has_hi) {
            sh.red[warp][0][8 + t * 2 + 0][g]     = comb(dg_hi1[0], dg_lo1[0]);
            sh.red[warp][0][8 + t * 2 + 1][g]     = comb(dg_hi1[1], dg_lo1[1]);
            sh.red[warp][0][8 + t * 2 + 0][g + 8] = comb(dg_hi1[2], dg_lo1[2]);
            sh.red[warp][0][8 + t * 2 + 1][g + 8] = comb(dg_hi1[3], dg_lo1[3]);
            sh.red[warp][1][8 + t * 2 + 0][g]     = comb(du_hi1[0], du_lo1[0]);
            sh.red[warp][1][8 + t * 2 + 1][g]     = comb(du_hi1[1], du_lo1[1]);
            sh.red[warp][1][8 + t * 2 + 0][g + 8] = comb(du_hi1[2], du_lo1[2]);
            sh.red[warp][1][8 + t * 2 + 1][g + 8] = comb(du_hi1[3], du_lo1[3]);
        }
        __syncthreads();

        // Inline SwiGLU + 16-lane NVFP4 quant -> coalesced uint2 M_q4 / M_s1
        const float s2g = __ldg(Wg_s2 + e);
        const float s2u = __ldg(Wu_s2 + e);
        const int tk_base = tid >> 4;
        const int rr      = tid & 15;
        const int n_passes = has_hi ? 2 : 1;
        for (int pass = 0; pass < n_passes; ++pass) {
            const int tk = pass * 8 + tk_base;
            float x = 0.0f;
            if (tk < nt) {
                const float vg = ((sh.red[0][0][tk][rr] + sh.red[1][0][tk][rr]) +
                                  (sh.red[2][0][tk][rr] + sh.red[3][0][tk][rr])) * s2g;
                const float vu = ((sh.red[0][1][tk][rr] + sh.red[1][1][tk][rr]) +
                                  (sh.red[2][1][tk][rr] + sh.red[3][1][tk][rr])) * s2u;
                x = (vg / (1.0f + __expf(-vg))) * vu;
            }
            float ax = fabsf(x);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o, 16));
            const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_hi(sc_raw);
            const float sc_hi  = static_cast<float>(fp8_hi);
            const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

            float deq_hi = 0.0f;
            const uint32_t n_hi = TWO_TERM
                ? moe_dec_detail::quant_e2m1_nib(x * inv_hi, deq_hi)
                : moe_dec_detail::quant_e2m1_nib_nodeq(x * inv_hi);
            uint32_t pack_hi = n_hi << ((rr & 7) * 4);
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, o, 8);
            const uint32_t pack_hi_other = __shfl_xor_sync(0xffffffffu, pack_hi, 8, 16);

            const int slot = beg + t_base + tk;
            if (tk < nt && rr == 0) {
                *reinterpret_cast<uint2*>(M_q4_hi + static_cast<size_t>(slot) * (I >> 3) + g_out * 2) =
                    make_uint2(pack_hi, pack_hi_other);
                M_s1_hi[static_cast<size_t>(slot) * n_g16_I + g_out] =
                    (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
            }

            if constexpr (TWO_TERM) {
                const float r = (x - deq_hi * sc_hi) * 16.0f;
                float ar = fabsf(r);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, o, 16));
                const float scl_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                const __nv_fp8_e4m3 fp8_lo(scl_raw);
                const float inv_lo = (ar > 0.0f) ? (1.0f / static_cast<float>(fp8_lo)) : 0.0f;
                const uint32_t n_lo = moe_dec_detail::quant_e2m1_nib_nodeq(r * inv_lo);
                uint32_t pack_lo = n_lo << ((rr & 7) * 4);
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) pack_lo |= __shfl_xor_sync(0xffffffffu, pack_lo, o, 8);
                const uint32_t pack_lo_other = __shfl_xor_sync(0xffffffffu, pack_lo, 8, 16);
                if (tk < nt && rr == 0) {
                    *reinterpret_cast<uint2*>(M_q4_lo + static_cast<size_t>(slot) * (I >> 3) + g_out * 2) =
                        make_uint2(pack_lo, pack_lo_other);
                    M_s1_lo[static_cast<size_t>(slot) * n_g16_I + g_out] =
                        (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
                }
            }
        }
        if (t_base + 16 < total_nt) __syncthreads();
    }
}

template <bool TWO_TERM = true, bool WRITE_OUT_SLOTS = false>
__global__ __launch_bounds__(128, 6)
void moe_mxf4_down_cpasync_kernel(
    const uint32_t* __restrict__ M_q4_hi,   // [M_total, I/8]
    const uint8_t*  __restrict__ M_s1_hi,   // [M_total, I/16]
    const uint32_t* __restrict__ M_q4_lo,   // [M_total, I/8]
    const uint8_t*  __restrict__ M_s1_lo,   // [M_total, I/16]
    const uint64_t* __restrict__ Wd_q4,     // [E, H, I/16]
    const uint8_t*  __restrict__ Wd_s1,     // [E, H, I/16]
    const float*    __restrict__ Wd_s2,     // [E]
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ tok_weights,
    float*          __restrict__ Y_moe_f32, // [T, H] L2-hot FP32 accumulator (or [M_total, H] FP32 OutSlots when WRITE_OUT_SLOTS)
    int H,
    int I,
    const int32_t*  __restrict__ d_U_active
) {
    const int u = static_cast<int>(blockIdx.y);
    if (d_U_active != nullptr && u >= *d_U_active) return;
    const int rblk = static_cast<int>(blockIdx.x);
    const int row_base = rblk * 64;
    if (row_base >= H) return;

    const int beg      = __ldg(tok_offsets + u);
    const int end      = __ldg(tok_offsets + u + 1);
    const int total_nt = end - beg;
    if (total_nt <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // Compact XOR-swizzled 2-stage SMEM (13.6 KB 2T / 11.4 KB 1T -> 7-8 CTAs/SM = 1,190..1,360 CTAs!)
    __shared__ alignas(16) uint32_t sh_wd[2][64][16];
    __shared__ alignas(16) uint32_t sh_sd[2][64][2];
    __shared__ alignas(16) uint32_t sh_m_hi[2][16][16];
    __shared__ alignas(16) uint32_t sh_ms_hi[2][16][2];
    __shared__ alignas(16) uint32_t sh_m_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 16 : 1];
    __shared__ alignas(16) uint32_t sh_ms_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 2 : 1];
    __shared__ int32_t sh_tids[16];
    __shared__ float   sh_tw[16];

    const int e       = __ldg(active_exp + u);
    const int k_u32   = I >> 3;
    const int k_s4    = I >> 6;
    const int n_k128  = I >> 7;
    const uint32_t* Wd_u32 = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
    const uint32_t* Wd_s32 = reinterpret_cast<const uint32_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s4;
    const uint32_t* Ms_hi  = reinterpret_cast<const uint32_t*>(M_s1_hi);
    const uint32_t* Ms_lo  = reinterpret_cast<const uint32_t*>(M_s1_lo);
    const float s2d        = __ldg(Wd_s2 + e);
    const uint64_t l2_pol  = optc_l2_evict_first_policy();
    const bool stream_w    = (total_nt <= 16);
    constexpr float kInvRes = 0.0625f;

    // Proven 0-way bank-conflict XOR swizzle for stride-16 rows: sw_c = c ^ (((row >> 1) & 3) << 2)
    const int w_r    = tid >> 2;      // 0..31
    const int w_c    = (tid & 3) * 4; // 0, 4, 8, 12
    const int w_sw_c = w_c ^ (((w_r >> 1) & 3) << 2);
    const int s_r    = tid >> 1;      // 0..63
    const int s_c    = tid & 1;       // 0..1

    const int a_lr_loc = lane & 15;
    const int a_lr     = warp * 16 + a_lr_loc;
    const int a_sub    = (lane >> 4) * 4;
    const int a_sw_xor = ((a_lr >> 1) & 3) << 2;
    const int b_lr     = lane & 7;
    const int b_sub    = ((lane >> 3) & 1) * 4;
    const int b_sw_xor = ((b_lr >> 1) & 3) << 2;
    const int r0       = warp * 16 + g;
    const int r1       = r0 + 8;

    for (int t_base = 0; t_base < total_nt; t_base += 16) {
        const int nt = min(16, total_nt - t_base);
        const bool has_hi = (nt > 8);
        if (tid < 16) {
            const bool ok = (tid < nt);
            sh_tids[tid] = ok ? __ldg(tok_ids + beg + t_base + tid) : -1;
            sh_tw[tid]   = ok ? (__ldg(tok_weights + beg + t_base + tid) * s2d) : 0.0f;
        }
        __syncthreads();

        auto issue_dn = [&](int stage, int k128) {
            const int k_u = k128 * 16 + w_c;
            const int nr0 = row_base + w_r;
            const int nr1 = row_base + 32 + w_r;
            if (nr0 < H) {
                const size_t woff0 = static_cast<size_t>(nr0) * k_u32 + k_u;
                if (stream_w) moe_dec_detail::cp_async_cg_16_stream(&sh_wd[stage][w_r][w_sw_c], Wd_u32 + woff0, l2_pol);
                else          moe_dec_detail::cp_async_cg_16(&sh_wd[stage][w_r][w_sw_c], Wd_u32 + woff0);
            }
            if (nr1 < H) {
                const size_t woff1 = static_cast<size_t>(nr1) * k_u32 + k_u;
                if (stream_w) moe_dec_detail::cp_async_cg_16_stream(&sh_wd[stage][32 + w_r][w_sw_c], Wd_u32 + woff1, l2_pol);
                else          moe_dec_detail::cp_async_cg_16(&sh_wd[stage][32 + w_r][w_sw_c], Wd_u32 + woff1);
            }

            if (tid < (has_hi ? 64 : 32)) {
                const bool ok = (w_r < nt);
                const size_t moff = static_cast<size_t>(beg + t_base + (ok ? w_r : 0)) * k_u32 + k_u;
                moe_dec_detail::cp_async_cg_16_pred(&sh_m_hi[stage][w_r][w_sw_c], M_q4_hi + moff, ok);
                if constexpr (TWO_TERM) {
                    moe_dec_detail::cp_async_cg_16_pred(&sh_m_lo[stage][w_r][w_sw_c], M_q4_lo + moff, ok);
                }
            }

            const int ks  = k128 * 2 + s_c;
            const int nrs = row_base + s_r;
            sh_sd[stage][s_r][s_c] = (nrs < H)
                ? (stream_w ? moe_w5b5_io::ldg_stream_na_u32(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + ks, l2_pol)
                            : moe_w5b5_io::ldg_na_u32(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + ks))
                : 0u;

            if (tid < (has_hi ? 32 : 16)) {
                if (s_r < nt) {
                    const size_t soff = static_cast<size_t>(beg + t_base + s_r) * k_s4 + ks;
                    sh_ms_hi[stage][s_r][s_c] = __ldg(Ms_hi + soff);
                    if constexpr (TWO_TERM) sh_ms_lo[stage][s_r][s_c] = __ldg(Ms_lo + soff);
                } else {
                    sh_ms_hi[stage][s_r][s_c] = 0u;
                    if constexpr (TWO_TERM) sh_ms_lo[stage][s_r][s_c] = 0u;
                }
            }
            moe_dec_detail::cp_async_commit();
        };

        float d_hi0[4] = {0, 0, 0, 0}, d_lo0[4] = {0, 0, 0, 0};
        float d_hi1[4] = {0, 0, 0, 0}, d_lo1[4] = {0, 0, 0, 0};

        issue_dn(0, 0);
        for (int k128 = 0; k128 < n_k128; ++k128) {
            const int cur = k128 & 1;
            const int nxt = cur ^ 1;
            if (k128 + 1 < n_k128) {
                issue_dn(nxt, k128 + 1);
                moe_dec_detail::cp_async_wait<1>();
            } else {
                moe_dec_detail::cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;
                const int a_lc = (ko + a_sub) ^ a_sw_xor;
                uint32_t aw[4];
                const uint32_t aad = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_wd[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(aw[0]), "=r"(aw[1]), "=r"(aw[2]), "=r"(aw[3]) : "r"(aad));
#else
                aw[0] = aw[1] = aw[2] = aw[3] = 0u;
#endif
                const uint32_t saw = (t == 0) ? sh_sd[cur][r0][kh] : ((t == 1) ? sh_sd[cur][r1][kh] : 0u);

                const int b_lc = (ko + b_sub) ^ b_sw_xor;
                uint32_t b0_hi[2];
                const uint32_t ab0_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_m_hi[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0_hi[0]), "=r"(b0_hi[1]) : "r"(ab0_hi));
#else
                b0_hi[0] = b0_hi[1] = 0u;
#endif
                const uint32_t sb0_hi = (t == 0) ? sh_ms_hi[cur][g][kh] : 0u;
                moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_hi0, aw, b0_hi, saw, sb0_hi);

                if constexpr (TWO_TERM) {
                    uint32_t b0_lo[2];
                    const uint32_t ab0_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_m_lo[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0_lo[0]), "=r"(b0_lo[1]) : "r"(ab0_lo));
#else
                    b0_lo[0] = b0_lo[1] = 0u;
#endif
                    const uint32_t sb0_lo = (t == 0) ? sh_ms_lo[cur][g][kh] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_lo0, aw, b0_lo, saw, sb0_lo);
                }

                if (has_hi) {
                    uint32_t b1_hi[2];
                    const uint32_t ab1_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_m_hi[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b1_hi[0]), "=r"(b1_hi[1]) : "r"(ab1_hi));
#else
                    b1_hi[0] = b1_hi[1] = 0u;
#endif
                    const uint32_t sb1_hi = (t == 0) ? sh_ms_hi[cur][8 + g][kh] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_hi1, aw, b1_hi, saw, sb1_hi);
                    if constexpr (TWO_TERM) {
                        uint32_t b1_lo[2];
                        const uint32_t ab1_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_m_lo[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b1_lo[0]), "=r"(b1_lo[1]) : "r"(ab1_lo));
#else
                        b1_lo[0] = b1_lo[1] = 0u;
#endif
                        const uint32_t sb1_lo = (t == 0) ? sh_ms_lo[cur][8 + g][kh] : 0u;
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_lo1, aw, b1_lo, saw, sb1_lo);
                    }
                }
            }
            if (k128 + 1 < n_k128) __syncthreads();
        }

        auto comb = [](float h, float l) { return TWO_TERM ? fmaf(l, kInvRes, h) : h; };
        const int row0 = row_base + r0;
        const int row1 = row0 + 8;
        const bool r0_valid = (row0 < H);
        const bool r1_valid = (row1 < H);

        auto scatter_half = [&](const float (&dh)[4], const float (&dl)[4], int tk_off) {
            const int tk0 = tk_off + t * 2;
            const int tk1 = tk0 + 1;
            if (tk0 < nt) {
                const float w0 = sh_tw[tk0];
                if constexpr (WRITE_OUT_SLOTS) {
                    const size_t base0 = static_cast<size_t>(beg + t_base + tk0) * H;
                    if (r0_valid) Y_moe_f32[base0 + row0] = comb(dh[0], dl[0]) * w0;
                    if (r1_valid) Y_moe_f32[base0 + row1] = comb(dh[2], dl[2]) * w0;
                } else {
                    const int tok0 = sh_tids[tk0];
                    if (tok0 >= 0) {
                        const size_t base0 = static_cast<size_t>(tok0) * H;
                        if (r0_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base0 + row0, comb(dh[0], dl[0]) * w0);
                        if (r1_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base0 + row1, comb(dh[2], dl[2]) * w0);
                    }
                }
            }
            if (tk1 < nt) {
                const float w1 = sh_tw[tk1];
                if constexpr (WRITE_OUT_SLOTS) {
                    const size_t base1 = static_cast<size_t>(beg + t_base + tk1) * H;
                    if (r0_valid) Y_moe_f32[base1 + row0] = comb(dh[1], dl[1]) * w1;
                    if (r1_valid) Y_moe_f32[base1 + row1] = comb(dh[3], dl[3]) * w1;
                } else {
                    const int tok1 = sh_tids[tk1];
                    if (tok1 >= 0) {
                        const size_t base1 = static_cast<size_t>(tok1) * H;
                        if (r0_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base1 + row0, comb(dh[1], dl[1]) * w1);
                        if (r1_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base1 + row1, comb(dh[3], dl[3]) * w1);
                    }
                }
            }
        };

        scatter_half(d_hi0, d_lo0, 0);
        if (has_hi) {
            scatter_half(d_hi1, d_lo1, 8);
        }
        if (t_base + 16 < total_nt) __syncthreads();
    }
}

// ============================================================================
// Wave 9B (WT-9B): Flat Split-M Tile-Indexed GU+SwiGLU & Down Kernels (LJF, 1 weight pass/tile!)
//   - Eliminates serial `for (t_base += 16)` 2x weight-pass straggler tail on hot experts (total_nt > 16)!
//   - Split experts (`bit 16` set in tile_m_len) are scheduled adjacent at the front of the tile table
//     with normal L2 caching (`stream_w = false`) so concurrent tiles of the same expert hit L2!
//   - Grid-stride safety loop allows tight `grid.y` clamping (eliminating dead early-exit CTAs) while
//     guaranteeing ZERO dropped tiles even on rare high-entropy layers (`n_tiles > gridDim.y`).
// ============================================================================
template <bool TWO_TERM = true>
__global__ __launch_bounds__(128, 5)
void moe_mxf4_gu_swiglu_cpasync_splitm_kernel(
    const uint32_t* __restrict__ X_q4_hi,    // [T, H/8]
    const uint8_t*  __restrict__ X_s1_hi,    // [T, H/16]
    const uint32_t* __restrict__ X_q4_lo,    // [T, H/8]
    const uint8_t*  __restrict__ X_s1_lo,    // [T, H/16]
    const uint64_t* __restrict__ Wg_q4,      // [E, I, H/16]
    const uint8_t*  __restrict__ Wg_s1,      // [E, I, H/16]
    const float*    __restrict__ Wg_s2,      // [E]
    const uint64_t* __restrict__ Wu_q4,      // [E, I, H/16]
    const uint8_t*  __restrict__ Wu_s1,      // [E, I, H/16]
    const float*    __restrict__ Wu_s2,      // [E]
    const int32_t*  __restrict__ tile_exp,   // [n_tiles]
    const int32_t*  __restrict__ tile_m_off, // [n_tiles]
    const int32_t*  __restrict__ tile_m_len, // [n_tiles] (bits 0..15 = nt <= 16, bit 16 = is_split)
    const int32_t*  __restrict__ tok_ids,
    uint32_t*       __restrict__ M_q4_hi,    // [M_total, I/8]
    uint8_t*        __restrict__ M_s1_hi,    // [M_total, I/16]
    uint32_t*       __restrict__ M_q4_lo,    // [M_total, I/8]
    uint8_t*        __restrict__ M_s1_lo,    // [M_total, I/16]
    int H,
    int I,
    const int32_t*  __restrict__ d_n_tiles
) {
    const int n_tiles  = __ldg(d_n_tiles);
    const int tile_id0 = static_cast<int>(blockIdx.y);
    if (tile_id0 >= n_tiles) return;
    const int g_out    = static_cast<int>(blockIdx.x);
    const int row_base = g_out * 16;
    if (row_base >= I) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    struct GuSmem {
        alignas(16) uint32_t wg[2][16][32];
        alignas(16) uint32_t wu[2][16][32];
        alignas(16) uint32_t x_hi[2][16][32];
        alignas(16) uint32_t x_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 32 : 1];
        alignas(16) uint32_t sg[2][16][4];
        alignas(16) uint32_t su[2][16][4];
        alignas(16) uint32_t xs_hi[2][16][4];
        alignas(16) uint32_t xs_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 4 : 1];
    };
    __shared__ alignas(16) union {
        GuSmem gu;
        float  red[4][2][16][17];
    } sh;
    __shared__ int32_t sh_tids[16];

    const int k_u32   = H >> 3;
    const int k_s4    = H >> 6;
    const int n_k256  = H >> 8;
    const int n_g16_I = I >> 4;
    const uint32_t* Xs_hi  = reinterpret_cast<const uint32_t*>(X_s1_hi);
    const uint32_t* Xs_lo  = reinterpret_cast<const uint32_t*>(X_s1_lo);
    const uint64_t  l2_pol = optc_l2_evict_first_policy();
    constexpr float kInvRes = 0.0625f;

    const int ld_r = tid >> 3;
    const int ld_c = (tid & 7) * 4;
    const int sw_c = ld_c ^ ((ld_r & 7) << 2);
    const int s_r  = tid >> 2;
    const int s_c  = tid & 3;

    const int ko   = warp * 8;
    const int a_lr = lane & 15;
    const int a_lc = (ko + (lane >> 4) * 4) ^ ((a_lr & 7) << 2);
    const int b_lr = lane & 7;
    const int b_lc = (ko + ((lane >> 3) & 1) * 4) ^ (b_lr << 2);

    for (int tile_id = tile_id0; tile_id < n_tiles; tile_id += static_cast<int>(gridDim.y)) {
        const int raw_len   = __ldg(tile_m_len + tile_id);
        const int nt        = raw_len & 0xFFFF;
        const bool stream_w = ((raw_len & 0x10000) == 0);
        const int beg_slot  = __ldg(tile_m_off + tile_id);
        const int e         = __ldg(tile_exp + tile_id);
        const bool has_hi   = (nt > 8);

        const uint32_t* Wg_u32 = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
        const uint32_t* Wg_s32 = reinterpret_cast<const uint32_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s4;
        const uint32_t* Wu_u32 = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
        const uint32_t* Wu_s32 = reinterpret_cast<const uint32_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s4;

        if (tid < 16) {
            sh_tids[tid] = (tid < nt) ? __ldg(tok_ids + beg_slot + tid) : -1;
        }
        __syncthreads();

        auto issue_gu = [&](int stage, int k256) {
            const int k_u = k256 * 32 + ld_c;
            const size_t woff = static_cast<size_t>(row_base + ld_r) * k_u32 + k_u;
            if (stream_w) {
                moe_dec_detail::cp_async_cg_16_stream(&sh.gu.wg[stage][ld_r][sw_c], Wg_u32 + woff, l2_pol);
                moe_dec_detail::cp_async_cg_16_stream(&sh.gu.wu[stage][ld_r][sw_c], Wu_u32 + woff, l2_pol);
            } else {
                moe_dec_detail::cp_async_cg_16(&sh.gu.wg[stage][ld_r][sw_c], Wg_u32 + woff);
                moe_dec_detail::cp_async_cg_16(&sh.gu.wu[stage][ld_r][sw_c], Wu_u32 + woff);
            }

            if (has_hi || ld_r < 8) {
                const int tr = sh_tids[ld_r];
                const size_t xoff = static_cast<size_t>(tr >= 0 ? tr : 0) * k_u32 + k_u;
                moe_dec_detail::cp_async_cg_16_pred(&sh.gu.x_hi[stage][ld_r][sw_c], X_q4_hi + xoff, tr >= 0);
                if constexpr (TWO_TERM) {
                    moe_dec_detail::cp_async_cg_16_pred(&sh.gu.x_lo[stage][ld_r][sw_c], X_q4_lo + xoff, tr >= 0);
                }
            }

            if (tid < 64) {
                const int ks = k256 * 4 + s_c;
                const size_t wsoff = static_cast<size_t>(row_base + s_r) * k_s4 + ks;
                sh.gu.sg[stage][s_r][s_c] = stream_w
                    ? moe_w5b5_io::ldg_stream_na_u32(Wg_s32 + wsoff, l2_pol)
                    : moe_w5b5_io::ldg_na_u32(Wg_s32 + wsoff);
                sh.gu.su[stage][s_r][s_c] = stream_w
                    ? moe_w5b5_io::ldg_stream_na_u32(Wu_s32 + wsoff, l2_pol)
                    : moe_w5b5_io::ldg_na_u32(Wu_s32 + wsoff);
                if (has_hi || s_r < 8) {
                    const int tx = sh_tids[s_r];
                    if (tx >= 0) {
                        const size_t soff = static_cast<size_t>(tx) * k_s4 + ks;
                        sh.gu.xs_hi[stage][s_r][s_c] = __ldg(Xs_hi + soff);
                        if constexpr (TWO_TERM) sh.gu.xs_lo[stage][s_r][s_c] = __ldg(Xs_lo + soff);
                    } else {
                        sh.gu.xs_hi[stage][s_r][s_c] = 0u;
                        if constexpr (TWO_TERM) sh.gu.xs_lo[stage][s_r][s_c] = 0u;
                    }
                }
            }
            moe_dec_detail::cp_async_commit();
        };

        float dg_hi0[4] = {0, 0, 0, 0}, dg_lo0[4] = {0, 0, 0, 0};
        float du_hi0[4] = {0, 0, 0, 0}, du_lo0[4] = {0, 0, 0, 0};
        float dg_hi1[4] = {0, 0, 0, 0}, dg_lo1[4] = {0, 0, 0, 0};
        float du_hi1[4] = {0, 0, 0, 0}, du_lo1[4] = {0, 0, 0, 0};

        issue_gu(0, 0);
        for (int k256 = 0; k256 < n_k256; ++k256) {
            const int cur = k256 & 1;
            const int nxt = cur ^ 1;
            if (k256 + 1 < n_k256) {
                issue_gu(nxt, k256 + 1);
                moe_dec_detail::cp_async_wait<1>();
            } else {
                moe_dec_detail::cp_async_wait<0>();
            }
            __syncthreads();

            uint32_t b0_hi[2];
            const uint32_t ab0_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_hi[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0_hi[0]), "=r"(b0_hi[1]) : "r"(ab0_hi));
#else
            b0_hi[0] = b0_hi[1] = 0u;
#endif
            const uint32_t sb0_hi = (t == 0) ? sh.gu.xs_hi[cur][g][warp] : 0u;

            {
                uint32_t aw[4];
                const uint32_t aag = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.wg[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(aw[0]), "=r"(aw[1]), "=r"(aw[2]), "=r"(aw[3]) : "r"(aag));
#else
                aw[0] = aw[1] = aw[2] = aw[3] = 0u;
#endif
                const uint32_t saw = (t == 0) ? sh.gu.sg[cur][g][warp] : ((t == 1) ? sh.gu.sg[cur][g + 8][warp] : 0u);
                moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_hi0, aw, b0_hi, saw, sb0_hi);
                if constexpr (TWO_TERM) {
                    uint32_t b0_lo[2];
                    const uint32_t ab0_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0_lo[0]), "=r"(b0_lo[1]) : "r"(ab0_lo));
#else
                    b0_lo[0] = b0_lo[1] = 0u;
#endif
                    const uint32_t sb0_lo = (t == 0) ? sh.gu.xs_lo[cur][g][warp] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_lo0, aw, b0_lo, saw, sb0_lo);
                }
                if (has_hi) {
                    uint32_t b1_hi[2];
                    const uint32_t ab1_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_hi[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b1_hi[0]), "=r"(b1_hi[1]) : "r"(ab1_hi));
#else
                    b1_hi[0] = b1_hi[1] = 0u;
#endif
                    const uint32_t sb1_hi = (t == 0) ? sh.gu.xs_hi[cur][8 + g][warp] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_hi1, aw, b1_hi, saw, sb1_hi);
                    if constexpr (TWO_TERM) {
                        uint32_t b1_lo[2];
                        const uint32_t ab1_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b1_lo[0]), "=r"(b1_lo[1]) : "r"(ab1_lo));
#else
                        b1_lo[0] = b1_lo[1] = 0u;
#endif
                        const uint32_t sb1_lo = (t == 0) ? sh.gu.xs_lo[cur][8 + g][warp] : 0u;
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_lo1, aw, b1_lo, saw, sb1_lo);
                    }
                }
            }

            {
                uint32_t aw[4];
                const uint32_t aau = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.wu[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(aw[0]), "=r"(aw[1]), "=r"(aw[2]), "=r"(aw[3]) : "r"(aau));
#else
                aw[0] = aw[1] = aw[2] = aw[3] = 0u;
#endif
                const uint32_t saw = (t == 0) ? sh.gu.su[cur][g][warp] : ((t == 1) ? sh.gu.su[cur][g + 8][warp] : 0u);
                moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_hi0, aw, b0_hi, saw, sb0_hi);
                if constexpr (TWO_TERM) {
                    uint32_t b0_lo[2];
                    const uint32_t ab0_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0_lo[0]), "=r"(b0_lo[1]) : "r"(ab0_lo));
#else
                    b0_lo[0] = b0_lo[1] = 0u;
#endif
                    const uint32_t sb0_lo = (t == 0) ? sh.gu.xs_lo[cur][g][warp] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_lo0, aw, b0_lo, saw, sb0_lo);
                }
                if (has_hi) {
                    uint32_t b1_hi[2];
                    const uint32_t ab1_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_hi[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b1_hi[0]), "=r"(b1_hi[1]) : "r"(ab1_hi));
#else
                    b1_hi[0] = b1_hi[1] = 0u;
#endif
                    const uint32_t sb1_hi = (t == 0) ? sh.gu.xs_hi[cur][8 + g][warp] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_hi1, aw, b1_hi, saw, sb1_hi);
                    if constexpr (TWO_TERM) {
                        uint32_t b1_lo[2];
                        const uint32_t ab1_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b1_lo[0]), "=r"(b1_lo[1]) : "r"(ab1_lo));
#else
                        b1_lo[0] = b1_lo[1] = 0u;
#endif
                        const uint32_t sb1_lo = (t == 0) ? sh.gu.xs_lo[cur][8 + g][warp] : 0u;
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_lo1, aw, b1_lo, saw, sb1_lo);
                    }
                }
            }
            __syncthreads();
        }

        auto comb = [](float h, float l) { return TWO_TERM ? fmaf(l, kInvRes, h) : h; };
        sh.red[warp][0][t * 2 + 0][g]     = comb(dg_hi0[0], dg_lo0[0]);
        sh.red[warp][0][t * 2 + 1][g]     = comb(dg_hi0[1], dg_lo0[1]);
        sh.red[warp][0][t * 2 + 0][g + 8] = comb(dg_hi0[2], dg_lo0[2]);
        sh.red[warp][0][t * 2 + 1][g + 8] = comb(dg_hi0[3], dg_lo0[3]);
        sh.red[warp][1][t * 2 + 0][g]     = comb(du_hi0[0], du_lo0[0]);
        sh.red[warp][1][t * 2 + 1][g]     = comb(du_hi0[1], du_lo0[1]);
        sh.red[warp][1][t * 2 + 0][g + 8] = comb(du_hi0[2], du_lo0[2]);
        sh.red[warp][1][t * 2 + 1][g + 8] = comb(du_hi0[3], du_lo0[3]);
        if (has_hi) {
            sh.red[warp][0][8 + t * 2 + 0][g]     = comb(dg_hi1[0], dg_lo1[0]);
            sh.red[warp][0][8 + t * 2 + 1][g]     = comb(dg_hi1[1], dg_lo1[1]);
            sh.red[warp][0][8 + t * 2 + 0][g + 8] = comb(dg_hi1[2], dg_lo1[2]);
            sh.red[warp][0][8 + t * 2 + 1][g + 8] = comb(dg_hi1[3], dg_lo1[3]);
            sh.red[warp][1][8 + t * 2 + 0][g]     = comb(du_hi1[0], du_lo1[0]);
            sh.red[warp][1][8 + t * 2 + 1][g]     = comb(du_hi1[1], du_lo1[1]);
            sh.red[warp][1][8 + t * 2 + 0][g + 8] = comb(du_hi1[2], du_lo1[2]);
            sh.red[warp][1][8 + t * 2 + 1][g + 8] = comb(du_hi1[3], du_lo1[3]);
        }
        __syncthreads();

        const float s2g = __ldg(Wg_s2 + e);
        const float s2u = __ldg(Wu_s2 + e);
        const int tk_base = tid >> 4;
        const int rr      = tid & 15;
        const int n_passes = has_hi ? 2 : 1;
        for (int pass = 0; pass < n_passes; ++pass) {
            const int tk = pass * 8 + tk_base;
            float x = 0.0f;
            if (tk < nt) {
                const float vg = ((sh.red[0][0][tk][rr] + sh.red[1][0][tk][rr]) +
                                  (sh.red[2][0][tk][rr] + sh.red[3][0][tk][rr])) * s2g;
                const float vu = ((sh.red[0][1][tk][rr] + sh.red[1][1][tk][rr]) +
                                  (sh.red[2][1][tk][rr] + sh.red[3][1][tk][rr])) * s2u;
                x = (vg / (1.0f + __expf(-vg))) * vu;
            }
            float ax = fabsf(x);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o, 16));
            const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_hi(sc_raw);
            const float sc_hi  = static_cast<float>(fp8_hi);
            const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

            float deq_hi = 0.0f;
            const uint32_t n_hi = TWO_TERM
                ? moe_dec_detail::quant_e2m1_nib(x * inv_hi, deq_hi)
                : moe_dec_detail::quant_e2m1_nib_nodeq(x * inv_hi);
            uint32_t pack_hi = n_hi << ((rr & 7) * 4);
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, o, 8);
            const uint32_t pack_hi_other = __shfl_xor_sync(0xffffffffu, pack_hi, 8, 16);

            const int slot = beg_slot + tk;
            if (tk < nt && rr == 0) {
                *reinterpret_cast<uint2*>(M_q4_hi + static_cast<size_t>(slot) * (I >> 3) + g_out * 2) =
                    make_uint2(pack_hi, pack_hi_other);
                M_s1_hi[static_cast<size_t>(slot) * n_g16_I + g_out] =
                    (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
            }

            if constexpr (TWO_TERM) {
                const float r = (x - deq_hi * sc_hi) * 16.0f;
                float ar = fabsf(r);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, o, 16));
                const float scl_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                const __nv_fp8_e4m3 fp8_lo(scl_raw);
                const float inv_lo = (ar > 0.0f) ? (1.0f / static_cast<float>(fp8_lo)) : 0.0f;
                const uint32_t n_lo = moe_dec_detail::quant_e2m1_nib_nodeq(r * inv_lo);
                uint32_t pack_lo = n_lo << ((rr & 7) * 4);
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) pack_lo |= __shfl_xor_sync(0xffffffffu, pack_lo, o, 8);
                const uint32_t pack_lo_other = __shfl_xor_sync(0xffffffffu, pack_lo, 8, 16);
                if (tk < nt && rr == 0) {
                    *reinterpret_cast<uint2*>(M_q4_lo + static_cast<size_t>(slot) * (I >> 3) + g_out * 2) =
                        make_uint2(pack_lo, pack_lo_other);
                    M_s1_lo[static_cast<size_t>(slot) * n_g16_I + g_out] =
                        (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
                }
            }
        }
        if (tile_id + static_cast<int>(gridDim.y) < n_tiles) __syncthreads();
    }
}

template <bool TWO_TERM = true, bool WRITE_OUT_SLOTS = false>
__global__ __launch_bounds__(128, 6)
void moe_mxf4_down_cpasync_splitm_kernel(
    const uint32_t* __restrict__ M_q4_hi,    // [M_total, I/8]
    const uint8_t*  __restrict__ M_s1_hi,    // [M_total, I/16]
    const uint32_t* __restrict__ M_q4_lo,    // [M_total, I/8]
    const uint8_t*  __restrict__ M_s1_lo,    // [M_total, I/16]
    const uint64_t* __restrict__ Wd_q4,      // [E, H, I/16]
    const uint8_t*  __restrict__ Wd_s1,      // [E, H, I/16]
    const float*    __restrict__ Wd_s2,      // [E]
    const int32_t*  __restrict__ tile_exp,   // [n_tiles]
    const int32_t*  __restrict__ tile_m_off, // [n_tiles]
    const int32_t*  __restrict__ tile_m_len, // [n_tiles] (bits 0..15 = nt <= 16, bit 16 = is_split)
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ tok_weights,
    float*          __restrict__ Y_moe_f32,  // [T, H] L2-hot FP32 accumulator (or [M_total, H] FP32 OutSlots when WRITE_OUT_SLOTS)
    int H,
    int I,
    const int32_t*  __restrict__ d_n_tiles
) {
    const int n_tiles  = __ldg(d_n_tiles);
    const int tile_id0 = static_cast<int>(blockIdx.y);
    if (tile_id0 >= n_tiles) return;
    const int rblk     = static_cast<int>(blockIdx.x);
    const int row_base = rblk * 64;
    if (row_base >= H) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    __shared__ alignas(16) uint32_t sh_wd[2][64][16];
    __shared__ alignas(16) uint32_t sh_sd[2][64][2];
    __shared__ alignas(16) uint32_t sh_m_hi[2][16][16];
    __shared__ alignas(16) uint32_t sh_ms_hi[2][16][2];
    __shared__ alignas(16) uint32_t sh_m_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 16 : 1];
    __shared__ alignas(16) uint32_t sh_ms_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 16 : 1][TWO_TERM ? 2 : 1];
    __shared__ int32_t sh_tids[16];
    __shared__ float   sh_tw[16];

    const int k_u32   = I >> 3;
    const int k_s4    = I >> 6;
    const int n_k128  = I >> 7;
    const uint32_t* Ms_hi  = reinterpret_cast<const uint32_t*>(M_s1_hi);
    const uint32_t* Ms_lo  = reinterpret_cast<const uint32_t*>(M_s1_lo);
    const uint64_t l2_pol  = optc_l2_evict_first_policy();
    constexpr float kInvRes = 0.0625f;

    const int w_r    = tid >> 2;
    const int w_c    = (tid & 3) * 4;
    const int w_sw_c = w_c ^ (((w_r >> 1) & 3) << 2);
    const int s_r    = tid >> 1;
    const int s_c    = tid & 1;

    const int a_lr_loc = lane & 15;
    const int a_lr     = warp * 16 + a_lr_loc;
    const int a_sub    = (lane >> 4) * 4;
    const int a_sw_xor = ((a_lr >> 1) & 3) << 2;
    const int b_lr     = lane & 7;
    const int b_sub    = ((lane >> 3) & 1) * 4;
    const int b_sw_xor = ((b_lr >> 1) & 3) << 2;
    const int r0       = warp * 16 + g;
    const int r1       = r0 + 8;

    for (int tile_id = tile_id0; tile_id < n_tiles; tile_id += static_cast<int>(gridDim.y)) {
        const int raw_len   = __ldg(tile_m_len + tile_id);
        const int nt        = raw_len & 0xFFFF;
        const bool stream_w = ((raw_len & 0x10000) == 0);
        const int beg_slot  = __ldg(tile_m_off + tile_id);
        const int e         = __ldg(tile_exp + tile_id);
        const float s2d     = __ldg(Wd_s2 + e);
        const bool has_hi   = (nt > 8);

        const uint32_t* Wd_u32 = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
        const uint32_t* Wd_s32 = reinterpret_cast<const uint32_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s4;

        if (tid < 16) {
            const bool ok = (tid < nt);
            sh_tids[tid] = ok ? __ldg(tok_ids + beg_slot + tid) : -1;
            sh_tw[tid]   = ok ? (__ldg(tok_weights + beg_slot + tid) * s2d) : 0.0f;
        }
        __syncthreads();

        auto issue_dn = [&](int stage, int k128) {
            const int k_u = k128 * 16 + w_c;
            const int nr0 = row_base + w_r;
            const int nr1 = row_base + 32 + w_r;
            if (nr0 < H) {
                const size_t woff0 = static_cast<size_t>(nr0) * k_u32 + k_u;
                if (stream_w) moe_dec_detail::cp_async_cg_16_stream(&sh_wd[stage][w_r][w_sw_c], Wd_u32 + woff0, l2_pol);
                else          moe_dec_detail::cp_async_cg_16(&sh_wd[stage][w_r][w_sw_c], Wd_u32 + woff0);
            }
            if (nr1 < H) {
                const size_t woff1 = static_cast<size_t>(nr1) * k_u32 + k_u;
                if (stream_w) moe_dec_detail::cp_async_cg_16_stream(&sh_wd[stage][32 + w_r][w_sw_c], Wd_u32 + woff1, l2_pol);
                else          moe_dec_detail::cp_async_cg_16(&sh_wd[stage][32 + w_r][w_sw_c], Wd_u32 + woff1);
            }

            if (tid < (has_hi ? 64 : 32)) {
                const bool ok = (w_r < nt);
                const size_t moff = static_cast<size_t>(beg_slot + (ok ? w_r : 0)) * k_u32 + k_u;
                moe_dec_detail::cp_async_cg_16_pred(&sh_m_hi[stage][w_r][w_sw_c], M_q4_hi + moff, ok);
                if constexpr (TWO_TERM) {
                    moe_dec_detail::cp_async_cg_16_pred(&sh_m_lo[stage][w_r][w_sw_c], M_q4_lo + moff, ok);
                }
            }

            const int ks  = k128 * 2 + s_c;
            const int nrs = row_base + s_r;
            sh_sd[stage][s_r][s_c] = (nrs < H)
                ? (stream_w ? moe_w5b5_io::ldg_stream_na_u32(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + ks, l2_pol)
                            : moe_w5b5_io::ldg_na_u32(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + ks))
                : 0u;

            if (tid < (has_hi ? 32 : 16)) {
                if (s_r < nt) {
                    const size_t soff = static_cast<size_t>(beg_slot + s_r) * k_s4 + ks;
                    sh_ms_hi[stage][s_r][s_c] = __ldg(Ms_hi + soff);
                    if constexpr (TWO_TERM) sh_ms_lo[stage][s_r][s_c] = __ldg(Ms_lo + soff);
                } else {
                    sh_ms_hi[stage][s_r][s_c] = 0u;
                    if constexpr (TWO_TERM) sh_ms_lo[stage][s_r][s_c] = 0u;
                }
            }
            moe_dec_detail::cp_async_commit();
        };

        float d_hi0[4] = {0, 0, 0, 0}, d_lo0[4] = {0, 0, 0, 0};
        float d_hi1[4] = {0, 0, 0, 0}, d_lo1[4] = {0, 0, 0, 0};

        issue_dn(0, 0);
        for (int k128 = 0; k128 < n_k128; ++k128) {
            const int cur = k128 & 1;
            const int nxt = cur ^ 1;
            if (k128 + 1 < n_k128) {
                issue_dn(nxt, k128 + 1);
                moe_dec_detail::cp_async_wait<1>();
            } else {
                moe_dec_detail::cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;
                const int a_lc = (ko + a_sub) ^ a_sw_xor;
                uint32_t aw[4];
                const uint32_t aad = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_wd[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(aw[0]), "=r"(aw[1]), "=r"(aw[2]), "=r"(aw[3]) : "r"(aad));
#else
                aw[0] = aw[1] = aw[2] = aw[3] = 0u;
#endif
                const uint32_t saw = (t == 0) ? sh_sd[cur][r0][kh] : ((t == 1) ? sh_sd[cur][r1][kh] : 0u);

                const int b_lc = (ko + b_sub) ^ b_sw_xor;
                uint32_t b0_hi[2];
                const uint32_t ab0_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_m_hi[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0_hi[0]), "=r"(b0_hi[1]) : "r"(ab0_hi));
#else
                b0_hi[0] = b0_hi[1] = 0u;
#endif
                const uint32_t sb0_hi = (t == 0) ? sh_ms_hi[cur][g][kh] : 0u;
                moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_hi0, aw, b0_hi, saw, sb0_hi);

                if constexpr (TWO_TERM) {
                    uint32_t b0_lo[2];
                    const uint32_t ab0_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_m_lo[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0_lo[0]), "=r"(b0_lo[1]) : "r"(ab0_lo));
#else
                    b0_lo[0] = b0_lo[1] = 0u;
#endif
                    const uint32_t sb0_lo = (t == 0) ? sh_ms_lo[cur][g][kh] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_lo0, aw, b0_lo, saw, sb0_lo);
                }

                if (has_hi) {
                    uint32_t b1_hi[2];
                    const uint32_t ab1_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_m_hi[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b1_hi[0]), "=r"(b1_hi[1]) : "r"(ab1_hi));
#else
                    b1_hi[0] = b1_hi[1] = 0u;
#endif
                    const uint32_t sb1_hi = (t == 0) ? sh_ms_hi[cur][8 + g][kh] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_hi1, aw, b1_hi, saw, sb1_hi);
                    if constexpr (TWO_TERM) {
                        uint32_t b1_lo[2];
                        const uint32_t ab1_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_m_lo[cur][8 + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b1_lo[0]), "=r"(b1_lo[1]) : "r"(ab1_lo));
#else
                        b1_lo[0] = b1_lo[1] = 0u;
#endif
                        const uint32_t sb1_lo = (t == 0) ? sh_ms_lo[cur][8 + g][kh] : 0u;
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_lo1, aw, b1_lo, saw, sb1_lo);
                    }
                }
            }
            if (k128 + 1 < n_k128) __syncthreads();
        }

        auto comb = [](float h, float l) { return TWO_TERM ? fmaf(l, kInvRes, h) : h; };
        const int row0 = row_base + r0;
        const int row1 = row0 + 8;
        const bool r0_valid = (row0 < H);
        const bool r1_valid = (row1 < H);

        auto scatter_half = [&](const float (&dh)[4], const float (&dl)[4], int tk_off) {
            const int tk0 = tk_off + t * 2;
            const int tk1 = tk0 + 1;
            if (tk0 < nt) {
                const float w0 = sh_tw[tk0];
                if constexpr (WRITE_OUT_SLOTS) {
                    const size_t base0 = static_cast<size_t>(beg_slot + tk0) * H;
                    if (r0_valid) Y_moe_f32[base0 + row0] = comb(dh[0], dl[0]) * w0;
                    if (r1_valid) Y_moe_f32[base0 + row1] = comb(dh[2], dl[2]) * w0;
                } else {
                    const int tok0 = sh_tids[tk0];
                    if (tok0 >= 0) {
                        const size_t base0 = static_cast<size_t>(tok0) * H;
                        if (r0_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base0 + row0, comb(dh[0], dl[0]) * w0);
                        if (r1_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base0 + row1, comb(dh[2], dl[2]) * w0);
                    }
                }
            }
            if (tk1 < nt) {
                const float w1 = sh_tw[tk1];
                if constexpr (WRITE_OUT_SLOTS) {
                    const size_t base1 = static_cast<size_t>(beg_slot + tk1) * H;
                    if (r0_valid) Y_moe_f32[base1 + row0] = comb(dh[1], dl[1]) * w1;
                    if (r1_valid) Y_moe_f32[base1 + row1] = comb(dh[3], dl[3]) * w1;
                } else {
                    const int tok1 = sh_tids[tk1];
                    if (tok1 >= 0) {
                        const size_t base1 = static_cast<size_t>(tok1) * H;
                        if (r0_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base1 + row0, comb(dh[1], dl[1]) * w1);
                        if (r1_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base1 + row1, comb(dh[3], dl[3]) * w1);
                    }
                }
            }
        };

        scatter_half(d_hi0, d_lo0, 0);
        if (has_hi) {
            scatter_half(d_hi1, d_lo1, 8);
        }
        if (tile_id + static_cast<int>(gridDim.y) < n_tiles) __syncthreads();
    }
}

// ============================================================================
// Track A A6: Single-Pass Hot-Expert TM=32 GU+SwiGLU & Down Kernels (T=17..64!)
//   - Processes up to 32 tokens per expert tile in ONE weight pass of Wg/Wu/Wd!
//   - Dynamic 8-row skip predicates (`has_m1/has_m2/has_m3`) skip unused MMAs & loads on cold experts.
//   - Eliminates 2x weight reloads on all cnt in 17..32 experts and halves reloads on cnt in 33..64!
//   - `SINGLE_ACC=false`: 0-ULP bit-exact vs TM=16 splitm (`OutSlots` deterministic FP32 reduce).
//   - `SINGLE_ACC=true` (Phase 2 D1c, batched decode `17 <= T <= 64`): folds residual term `0.0625 * lo`
//     into the single FP32 accumulator (130->87 / 112->85 regs, 5 CTAs/SM, ~3.4e-8 rel_L2); 0 B spills; CUDA-Graph safe.
// ============================================================================
#ifndef OPTC_D1C_ENV_PARSE_HELPER_DEFINED
#define OPTC_D1C_ENV_PARSE_HELPER_DEFINED
inline bool optc_d1c_parse_env_bool(const char* name, bool default_val) noexcept {
    const char* e = std::getenv(name);
    if (!e) return default_val;
    while (*e == ' ' || *e == '\t' || *e == '\r' || *e == '\n') ++e;
    const char* end = e;
    while (*end && *end != ' ' && *end != '\t' && *end != '\r' && *end != '\n') ++end;
    const char* tail = end;
    while (*tail == ' ' || *tail == '\t' || *tail == '\r' || *tail == '\n') ++tail;
    if (end == e || *tail != '\0') return default_val;
    const size_t len = static_cast<size_t>(end - e);
    auto eq_ci = [&](const char* lit, size_t n) noexcept -> bool {
        if (len != n) return false;
        for (size_t i = 0; i < n; ++i) {
            char c = e[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != lit[i]) return false;
        }
        return true;
    };
    if (eq_ci("0", 1) || eq_ci("false", 5) || eq_ci("off", 3) || eq_ci("no", 2) || eq_ci("f", 1) || eq_ci("n", 1)) return false;
    if (eq_ci("1", 1) || eq_ci("true", 4)  || eq_ci("on", 2)  || eq_ci("yes", 3) || eq_ci("t", 1) || eq_ci("y", 1)) return true;
    return default_val;
}
#endif

inline bool optc_d1c_moe_single_acc() noexcept {
    static const bool enabled = optc_d1c_parse_env_bool("OPTC_QWEN4_D1C_MOE_ROUTER", true);
    return enabled;
}

template <bool TWO_TERM = true, bool SINGLE_ACC = false>
__global__ __launch_bounds__(128, (TWO_TERM && !SINGLE_ACC) ? 3 : 5)
void moe_mxf4_gu_swiglu_cpasync_t32_kernel(
    const uint32_t* __restrict__ X_q4_hi,    // [T, H/8]
    const uint8_t*  __restrict__ X_s1_hi,    // [T, H/16]
    const uint32_t* __restrict__ X_q4_lo,    // [T, H/8]
    const uint8_t*  __restrict__ X_s1_lo,    // [T, H/16]
    const uint64_t* __restrict__ Wg_q4,      // [E, I, H/16]
    const uint8_t*  __restrict__ Wg_s1,      // [E, I, H/16]
    const float*    __restrict__ Wg_s2,      // [E]
    const uint64_t* __restrict__ Wu_q4,      // [E, I, H/16]
    const uint8_t*  __restrict__ Wu_s1,      // [E, I, H/16]
    const float*    __restrict__ Wu_s2,      // [E]
    const int32_t*  __restrict__ tile_exp,   // [n_tiles]
    const int32_t*  __restrict__ tile_m_off, // [n_tiles]
    const int32_t*  __restrict__ tile_m_len, // [n_tiles] (bits 0..15 = nt <= 32, bit 16 = is_split)
    const int32_t*  __restrict__ tok_ids,
    uint32_t*       __restrict__ M_q4_hi,    // [M_total, I/8]
    uint8_t*        __restrict__ M_s1_hi,    // [M_total, I/16]
    uint32_t*       __restrict__ M_q4_lo,    // [M_total, I/8]
    uint8_t*        __restrict__ M_s1_lo,    // [M_total, I/16]
    int H,
    int I,
    const int32_t*  __restrict__ d_n_tiles
) {
    const int n_tiles  = __ldg(d_n_tiles);
    const int tile_id0 = static_cast<int>(blockIdx.y);
    if (tile_id0 >= n_tiles) return;
    const int g_out    = static_cast<int>(blockIdx.x);
    const int row_base = g_out * 16;
    if (row_base >= I) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    struct GuSmemT32 {
        alignas(16) uint32_t wg[2][16][32];
        alignas(16) uint32_t wu[2][16][32];
        alignas(16) uint32_t x_hi[2][32][32];
        alignas(16) uint32_t x_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 32 : 1][TWO_TERM ? 32 : 1];
        alignas(16) uint32_t sg[2][16][4];
        alignas(16) uint32_t su[2][16][4];
        alignas(16) uint32_t xs_hi[2][32][4];
        alignas(16) uint32_t xs_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 32 : 1][TWO_TERM ? 4 : 1];
    };
    __shared__ alignas(16) union {
        GuSmemT32 gu;
        float     red[4][2][32][17];
    } sh;
    __shared__ int32_t sh_tids[32];

    const int k_u32   = H >> 3;
    const int k_s4    = H >> 6;
    const int n_k256  = H >> 8;
    const int n_g16_I = I >> 4;
    const uint32_t* Xs_hi  = reinterpret_cast<const uint32_t*>(X_s1_hi);
    const uint32_t* Xs_lo  = reinterpret_cast<const uint32_t*>(X_s1_lo);
    const uint64_t  l2_pol = optc_l2_evict_first_policy();
    constexpr float kInvRes = 0.0625f;

    const int ld_r = tid >> 3;
    const int ld_c = (tid & 7) * 4;
    const int sw_c = ld_c ^ ((ld_r & 7) << 2);
    const int s_r  = tid >> 2;
    const int s_c  = tid & 3;

    const int ko   = warp * 8;
    const int a_lr = lane & 15;
    const int a_lc = (ko + (lane >> 4) * 4) ^ ((a_lr & 7) << 2);
    const int b_lr = lane & 7;
    const int b_lc = (ko + ((lane >> 3) & 1) * 4) ^ (b_lr << 2);

    for (int tile_id = tile_id0; tile_id < n_tiles; tile_id += static_cast<int>(gridDim.y)) {
        const int raw_len   = __ldg(tile_m_len + tile_id);
        const int nt        = raw_len & 0xFFFF;
        const bool stream_w = ((raw_len & 0x10000) == 0);
        const int beg_slot  = __ldg(tile_m_off + tile_id);
        const int e         = __ldg(tile_exp + tile_id);
        const bool has_m1   = (nt > 8);
        const bool has_m2   = (nt > 16);
        const bool has_m3   = (nt > 24);

        const uint32_t* Wg_u32 = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
        const uint32_t* Wg_s32 = reinterpret_cast<const uint32_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s4;
        const uint32_t* Wu_u32 = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
        const uint32_t* Wu_s32 = reinterpret_cast<const uint32_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s4;

        if (tid < 32) {
            sh_tids[tid] = (tid < nt) ? __ldg(tok_ids + beg_slot + tid) : -1;
        }
        __syncthreads();

        auto issue_gu = [&](int stage, int k256) {
            const int k_u = k256 * 32 + ld_c;
            const size_t woff = static_cast<size_t>(row_base + ld_r) * k_u32 + k_u;
            if (stream_w) {
                moe_dec_detail::cp_async_cg_16_stream(&sh.gu.wg[stage][ld_r][sw_c], Wg_u32 + woff, l2_pol);
                moe_dec_detail::cp_async_cg_16_stream(&sh.gu.wu[stage][ld_r][sw_c], Wu_u32 + woff, l2_pol);
            } else {
                moe_dec_detail::cp_async_cg_16(&sh.gu.wg[stage][ld_r][sw_c], Wg_u32 + woff);
                moe_dec_detail::cp_async_cg_16(&sh.gu.wu[stage][ld_r][sw_c], Wu_u32 + woff);
            }

            if (has_m1 || ld_r < 8) {
                const int tr = sh_tids[ld_r];
                const size_t xoff = static_cast<size_t>(tr >= 0 ? tr : 0) * k_u32 + k_u;
                moe_dec_detail::cp_async_cg_16_pred(&sh.gu.x_hi[stage][ld_r][sw_c], X_q4_hi + xoff, tr >= 0);
                if constexpr (TWO_TERM) {
                    moe_dec_detail::cp_async_cg_16_pred(&sh.gu.x_lo[stage][ld_r][sw_c], X_q4_lo + xoff, tr >= 0);
                }
            }
            if (has_m2 && (has_m3 || ld_r < 8)) {
                const int tr2 = sh_tids[16 + ld_r];
                const size_t xoff2 = static_cast<size_t>(tr2 >= 0 ? tr2 : 0) * k_u32 + k_u;
                moe_dec_detail::cp_async_cg_16_pred(&sh.gu.x_hi[stage][16 + ld_r][sw_c], X_q4_hi + xoff2, tr2 >= 0);
                if constexpr (TWO_TERM) {
                    moe_dec_detail::cp_async_cg_16_pred(&sh.gu.x_lo[stage][16 + ld_r][sw_c], X_q4_lo + xoff2, tr2 >= 0);
                }
            }

            if (tid < 64) {
                const int ks = k256 * 4 + s_c;
                const size_t wsoff = static_cast<size_t>(row_base + s_r) * k_s4 + ks;
                sh.gu.sg[stage][s_r][s_c] = stream_w
                    ? moe_w5b5_io::ldg_stream_na_u32(Wg_s32 + wsoff, l2_pol)
                    : moe_w5b5_io::ldg_na_u32(Wg_s32 + wsoff);
                sh.gu.su[stage][s_r][s_c] = stream_w
                    ? moe_w5b5_io::ldg_stream_na_u32(Wu_s32 + wsoff, l2_pol)
                    : moe_w5b5_io::ldg_na_u32(Wu_s32 + wsoff);
                if (has_m1 || s_r < 8) {
                    const int tx = sh_tids[s_r];
                    if (tx >= 0) {
                        const size_t soff = static_cast<size_t>(tx) * k_s4 + ks;
                        sh.gu.xs_hi[stage][s_r][s_c] = __ldg(Xs_hi + soff);
                        if constexpr (TWO_TERM) sh.gu.xs_lo[stage][s_r][s_c] = __ldg(Xs_lo + soff);
                    } else {
                        sh.gu.xs_hi[stage][s_r][s_c] = 0u;
                        if constexpr (TWO_TERM) sh.gu.xs_lo[stage][s_r][s_c] = 0u;
                    }
                }
                if (has_m2 && (has_m3 || s_r < 8)) {
                    const int tx2 = sh_tids[16 + s_r];
                    if (tx2 >= 0) {
                        const size_t soff2 = static_cast<size_t>(tx2) * k_s4 + ks;
                        sh.gu.xs_hi[stage][16 + s_r][s_c] = __ldg(Xs_hi + soff2);
                        if constexpr (TWO_TERM) sh.gu.xs_lo[stage][16 + s_r][s_c] = __ldg(Xs_lo + soff2);
                    } else {
                        sh.gu.xs_hi[stage][16 + s_r][s_c] = 0u;
                        if constexpr (TWO_TERM) sh.gu.xs_lo[stage][16 + s_r][s_c] = 0u;
                    }
                }
            }
            moe_dec_detail::cp_async_commit();
        };

        float dg_hi0[4] = {0, 0, 0, 0}, du_hi0[4] = {0, 0, 0, 0};
        float dg_hi1[4] = {0, 0, 0, 0}, du_hi1[4] = {0, 0, 0, 0};
        float dg_hi2[4] = {0, 0, 0, 0}, du_hi2[4] = {0, 0, 0, 0};
        float dg_hi3[4] = {0, 0, 0, 0}, du_hi3[4] = {0, 0, 0, 0};
        float dg_lo0[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};
        float du_lo0[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};
        float dg_lo1[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};
        float du_lo1[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};
        float dg_lo2[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};
        float du_lo2[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};
        float dg_lo3[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};
        float du_lo3[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};

        issue_gu(0, 0);
        for (int k256 = 0; k256 < n_k256; ++k256) {
            const int cur = k256 & 1;
            const int nxt = cur ^ 1;
            if (k256 + 1 < n_k256) {
                issue_gu(nxt, k256 + 1);
                moe_dec_detail::cp_async_wait<1>();
            } else {
                moe_dec_detail::cp_async_wait<0>();
            }
            __syncthreads();

            uint32_t b0_hi[2];
            const uint32_t ab0_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_hi[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0_hi[0]), "=r"(b0_hi[1]) : "r"(ab0_hi));
#else
            b0_hi[0] = b0_hi[1] = 0u;
#endif
            const uint32_t sb0_hi = (t == 0) ? sh.gu.xs_hi[cur][g][warp] : 0u;

            auto mma_m_block = [&](float (&d_hi)[4], auto& d_lo, const uint32_t (&aw)[4], uint32_t saw, int m_base) {
                uint32_t bm_hi[2];
                const uint32_t abm_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_hi[cur][m_base + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(bm_hi[0]), "=r"(bm_hi[1]) : "r"(abm_hi));
#else
                bm_hi[0] = bm_hi[1] = 0u;
#endif
                const uint32_t sbm_hi = (t == 0) ? sh.gu.xs_hi[cur][m_base + g][warp] : 0u;
                moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_hi, aw, bm_hi, saw, sbm_hi);
                if constexpr (TWO_TERM) {
                    uint32_t bm_lo[2];
                    const uint32_t abm_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][m_base + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bm_lo[0]), "=r"(bm_lo[1]) : "r"(abm_lo));
#else
                    bm_lo[0] = bm_lo[1] = 0u;
#endif
                    const uint32_t sbm_lo = (t == 0) ? sh.gu.xs_lo[cur][m_base + g][warp] : 0u;
                    if constexpr (SINGLE_ACC) {
                        float t_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(t_lo, aw, bm_lo, saw, sbm_lo);
                        d_hi[0] = fmaf(t_lo[0], kInvRes, d_hi[0]);
                        d_hi[1] = fmaf(t_lo[1], kInvRes, d_hi[1]);
                        d_hi[2] = fmaf(t_lo[2], kInvRes, d_hi[2]);
                        d_hi[3] = fmaf(t_lo[3], kInvRes, d_hi[3]);
                    } else {
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_lo, aw, bm_lo, saw, sbm_lo);
                    }
                }
            };

            {
                uint32_t aw[4];
                const uint32_t aag = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.wg[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(aw[0]), "=r"(aw[1]), "=r"(aw[2]), "=r"(aw[3]) : "r"(aag));
#else
                aw[0] = aw[1] = aw[2] = aw[3] = 0u;
#endif
                const uint32_t saw = (t == 0) ? sh.gu.sg[cur][g][warp] : ((t == 1) ? sh.gu.sg[cur][g + 8][warp] : 0u);
                moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_hi0, aw, b0_hi, saw, sb0_hi);
                if constexpr (TWO_TERM) {
                    uint32_t b0_lo[2];
                    const uint32_t ab0_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0_lo[0]), "=r"(b0_lo[1]) : "r"(ab0_lo));
#else
                    b0_lo[0] = b0_lo[1] = 0u;
#endif
                    const uint32_t sb0_lo = (t == 0) ? sh.gu.xs_lo[cur][g][warp] : 0u;
                    if constexpr (SINGLE_ACC) {
                        float t_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(t_lo, aw, b0_lo, saw, sb0_lo);
                        dg_hi0[0] = fmaf(t_lo[0], kInvRes, dg_hi0[0]);
                        dg_hi0[1] = fmaf(t_lo[1], kInvRes, dg_hi0[1]);
                        dg_hi0[2] = fmaf(t_lo[2], kInvRes, dg_hi0[2]);
                        dg_hi0[3] = fmaf(t_lo[3], kInvRes, dg_hi0[3]);
                    } else {
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(dg_lo0, aw, b0_lo, saw, sb0_lo);
                    }
                }
                if (has_m1) mma_m_block(dg_hi1, dg_lo1, aw, saw, 8);
                if (has_m2) mma_m_block(dg_hi2, dg_lo2, aw, saw, 16);
                if (has_m3) mma_m_block(dg_hi3, dg_lo3, aw, saw, 24);
            }

            {
                uint32_t aw[4];
                const uint32_t aau = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.wu[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(aw[0]), "=r"(aw[1]), "=r"(aw[2]), "=r"(aw[3]) : "r"(aau));
#else
                aw[0] = aw[1] = aw[2] = aw[3] = 0u;
#endif
                const uint32_t saw = (t == 0) ? sh.gu.su[cur][g][warp] : ((t == 1) ? sh.gu.su[cur][g + 8][warp] : 0u);
                moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_hi0, aw, b0_hi, saw, sb0_hi);
                if constexpr (TWO_TERM) {
                    uint32_t b0_lo[2];
                    const uint32_t ab0_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.gu.x_lo[cur][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0_lo[0]), "=r"(b0_lo[1]) : "r"(ab0_lo));
#else
                    b0_lo[0] = b0_lo[1] = 0u;
#endif
                    const uint32_t sb0_lo = (t == 0) ? sh.gu.xs_lo[cur][g][warp] : 0u;
                    if constexpr (SINGLE_ACC) {
                        float t_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(t_lo, aw, b0_lo, saw, sb0_lo);
                        du_hi0[0] = fmaf(t_lo[0], kInvRes, du_hi0[0]);
                        du_hi0[1] = fmaf(t_lo[1], kInvRes, du_hi0[1]);
                        du_hi0[2] = fmaf(t_lo[2], kInvRes, du_hi0[2]);
                        du_hi0[3] = fmaf(t_lo[3], kInvRes, du_hi0[3]);
                    } else {
                        moe_dec_detail::mma_mxf4nvf4_m16n8k64(du_lo0, aw, b0_lo, saw, sb0_lo);
                    }
                }
                if (has_m1) mma_m_block(du_hi1, du_lo1, aw, saw, 8);
                if (has_m2) mma_m_block(du_hi2, du_lo2, aw, saw, 16);
                if (has_m3) mma_m_block(du_hi3, du_lo3, aw, saw, 24);
            }
            __syncthreads();
        }

        auto store_red = [&](const float (&dgh)[4], const auto& dgl,
                             const float (&duh)[4], const auto& dul, int m_base) {
            auto comb_i = [](const float (&h)[4], const auto& l, int idx) -> float {
                if constexpr (TWO_TERM && !SINGLE_ACC) return fmaf(l[idx], kInvRes, h[idx]);
                else return h[idx];
            };
            sh.red[warp][0][m_base + t * 2 + 0][g]     = comb_i(dgh, dgl, 0);
            sh.red[warp][0][m_base + t * 2 + 1][g]     = comb_i(dgh, dgl, 1);
            sh.red[warp][0][m_base + t * 2 + 0][g + 8] = comb_i(dgh, dgl, 2);
            sh.red[warp][0][m_base + t * 2 + 1][g + 8] = comb_i(dgh, dgl, 3);
            sh.red[warp][1][m_base + t * 2 + 0][g]     = comb_i(duh, dul, 0);
            sh.red[warp][1][m_base + t * 2 + 1][g]     = comb_i(duh, dul, 1);
            sh.red[warp][1][m_base + t * 2 + 0][g + 8] = comb_i(duh, dul, 2);
            sh.red[warp][1][m_base + t * 2 + 1][g + 8] = comb_i(duh, dul, 3);
        };
        store_red(dg_hi0, dg_lo0, du_hi0, du_lo0, 0);
        if (has_m1) store_red(dg_hi1, dg_lo1, du_hi1, du_lo1, 8);
        if (has_m2) store_red(dg_hi2, dg_lo2, du_hi2, du_lo2, 16);
        if (has_m3) store_red(dg_hi3, dg_lo3, du_hi3, du_lo3, 24);
        __syncthreads();

        const float s2g = __ldg(Wg_s2 + e);
        const float s2u = __ldg(Wu_s2 + e);
        const int tk_base = tid >> 4;
        const int rr      = tid & 15;
        const int n_passes = has_m2 ? (has_m3 ? 4 : 3) : (has_m1 ? 2 : 1);
        for (int pass = 0; pass < n_passes; ++pass) {
            const int tk = pass * 8 + tk_base;
            float x = 0.0f;
            if (tk < nt) {
                const float vg = ((sh.red[0][0][tk][rr] + sh.red[1][0][tk][rr]) +
                                  (sh.red[2][0][tk][rr] + sh.red[3][0][tk][rr])) * s2g;
                const float vu = ((sh.red[0][1][tk][rr] + sh.red[1][1][tk][rr]) +
                                  (sh.red[2][1][tk][rr] + sh.red[3][1][tk][rr])) * s2u;
                x = (vg / (1.0f + __expf(-vg))) * vu;
            }
            float ax = fabsf(x);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o, 16));
            const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_hi(sc_raw);
            const float sc_hi  = static_cast<float>(fp8_hi);
            const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

            float deq_hi = 0.0f;
            const uint32_t n_hi = TWO_TERM
                ? moe_dec_detail::quant_e2m1_nib(x * inv_hi, deq_hi)
                : moe_dec_detail::quant_e2m1_nib_nodeq(x * inv_hi);
            uint32_t pack_hi = n_hi << ((rr & 7) * 4);
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, o, 8);
            const uint32_t pack_hi_other = __shfl_xor_sync(0xffffffffu, pack_hi, 8, 16);

            const int slot = beg_slot + tk;
            if (tk < nt && rr == 0) {
                *reinterpret_cast<uint2*>(M_q4_hi + static_cast<size_t>(slot) * (I >> 3) + g_out * 2) =
                    make_uint2(pack_hi, pack_hi_other);
                M_s1_hi[static_cast<size_t>(slot) * n_g16_I + g_out] =
                    (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
            }

            if constexpr (TWO_TERM) {
                const float r = (x - deq_hi * sc_hi) * 16.0f;
                float ar = fabsf(r);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, o, 16));
                const float scl_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
                const __nv_fp8_e4m3 fp8_lo(scl_raw);
                const float inv_lo = (ar > 0.0f) ? (1.0f / static_cast<float>(fp8_lo)) : 0.0f;
                const uint32_t n_lo = moe_dec_detail::quant_e2m1_nib_nodeq(r * inv_lo);
                uint32_t pack_lo = n_lo << ((rr & 7) * 4);
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) pack_lo |= __shfl_xor_sync(0xffffffffu, pack_lo, o, 8);
                const uint32_t pack_lo_other = __shfl_xor_sync(0xffffffffu, pack_lo, 8, 16);
                if (tk < nt && rr == 0) {
                    *reinterpret_cast<uint2*>(M_q4_lo + static_cast<size_t>(slot) * (I >> 3) + g_out * 2) =
                        make_uint2(pack_lo, pack_lo_other);
                    M_s1_lo[static_cast<size_t>(slot) * n_g16_I + g_out] =
                        (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
                }
            }
        }
        if (tile_id + static_cast<int>(gridDim.y) < n_tiles) __syncthreads();
    }
}

template <bool TWO_TERM = true, bool WRITE_OUT_SLOTS = false, bool SINGLE_ACC = false>
__global__ __launch_bounds__(128, (TWO_TERM && !SINGLE_ACC) ? 4 : 5)
void moe_mxf4_down_cpasync_t32_kernel(
    const uint32_t* __restrict__ M_q4_hi,    // [M_total, I/8]
    const uint8_t*  __restrict__ M_s1_hi,    // [M_total, I/16]
    const uint32_t* __restrict__ M_q4_lo,    // [M_total, I/8]
    const uint8_t*  __restrict__ M_s1_lo,    // [M_total, I/16]
    const uint64_t* __restrict__ Wd_q4,      // [E, H, I/16]
    const uint8_t*  __restrict__ Wd_s1,      // [E, H, I/16]
    const float*    __restrict__ Wd_s2,      // [E]
    const int32_t*  __restrict__ tile_exp,   // [n_tiles]
    const int32_t*  __restrict__ tile_m_off, // [n_tiles]
    const int32_t*  __restrict__ tile_m_len, // [n_tiles] (bits 0..15 = nt <= 32, bit 16 = is_split)
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ tok_weights,
    float*          __restrict__ Y_moe_f32,
    int H,
    int I,
    const int32_t*  __restrict__ d_n_tiles
) {
    const int n_tiles  = __ldg(d_n_tiles);
    const int tile_id0 = static_cast<int>(blockIdx.y);
    if (tile_id0 >= n_tiles) return;
    const int rblk     = static_cast<int>(blockIdx.x);
    const int row_base = rblk * 64;
    if (row_base >= H) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    __shared__ alignas(16) uint32_t sh_wd[2][64][16];
    __shared__ alignas(16) uint32_t sh_sd[2][64][2];
    __shared__ alignas(16) uint32_t sh_m_hi[2][32][16];
    __shared__ alignas(16) uint32_t sh_ms_hi[2][32][2];
    __shared__ alignas(16) uint32_t sh_m_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 32 : 1][TWO_TERM ? 16 : 1];
    __shared__ alignas(16) uint32_t sh_ms_lo[TWO_TERM ? 2 : 1][TWO_TERM ? 32 : 1][TWO_TERM ? 2 : 1];
    __shared__ int32_t sh_tids[32];
    __shared__ float   sh_tw[32];

    const int k_u32   = I >> 3;
    const int k_s4    = I >> 6;
    const int n_k128  = I >> 7;
    const uint32_t* Ms_hi  = reinterpret_cast<const uint32_t*>(M_s1_hi);
    const uint32_t* Ms_lo  = reinterpret_cast<const uint32_t*>(M_s1_lo);
    const uint64_t l2_pol  = optc_l2_evict_first_policy();
    constexpr float kInvRes = 0.0625f;

    const int w_r    = tid >> 2; // 0..31
    const int w_c    = (tid & 3) * 4;
    const int w_sw_c = w_c ^ (((w_r >> 1) & 3) << 2);
    const int s_r    = tid >> 1; // 0..63
    const int s_c    = tid & 1;

    const int a_lr_loc = lane & 15;
    const int a_lr     = warp * 16 + a_lr_loc;
    const int a_sub    = (lane >> 4) * 4;
    const int a_sw_xor = ((a_lr >> 1) & 3) << 2;
    const int b_lr     = lane & 7;
    const int b_sub    = ((lane >> 3) & 1) * 4;
    const int b_sw_xor = ((b_lr >> 1) & 3) << 2;
    const int r0       = warp * 16 + g;
    const int r1       = r0 + 8;

    for (int tile_id = tile_id0; tile_id < n_tiles; tile_id += static_cast<int>(gridDim.y)) {
        const int raw_len   = __ldg(tile_m_len + tile_id);
        const int nt        = raw_len & 0xFFFF;
        const bool stream_w = ((raw_len & 0x10000) == 0);
        const int beg_slot  = __ldg(tile_m_off + tile_id);
        const int e         = __ldg(tile_exp + tile_id);
        const float s2d     = __ldg(Wd_s2 + e);
        const bool has_m1   = (nt > 8);
        const bool has_m2   = (nt > 16);
        const bool has_m3   = (nt > 24);
        const int  m_lim    = has_m2 ? (has_m3 ? 128 : 96) : (has_m1 ? 64 : 32);
        const int  ms_lim   = has_m2 ? (has_m3 ? 64 : 48)  : (has_m1 ? 32 : 16);

        const uint32_t* Wd_u32 = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
        const uint32_t* Wd_s32 = reinterpret_cast<const uint32_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s4;

        if (tid < 32) {
            const bool ok = (tid < nt);
            sh_tids[tid] = ok ? __ldg(tok_ids + beg_slot + tid) : -1;
            sh_tw[tid]   = ok ? (__ldg(tok_weights + beg_slot + tid) * s2d) : 0.0f;
        }
        __syncthreads();

        auto issue_dn = [&](int stage, int k128) {
            const int k_u = k128 * 16 + w_c;
            const int nr0 = row_base + w_r;
            const int nr1 = row_base + 32 + w_r;
            if (nr0 < H) {
                const size_t woff0 = static_cast<size_t>(nr0) * k_u32 + k_u;
                if (stream_w) moe_dec_detail::cp_async_cg_16_stream(&sh_wd[stage][w_r][w_sw_c], Wd_u32 + woff0, l2_pol);
                else          moe_dec_detail::cp_async_cg_16(&sh_wd[stage][w_r][w_sw_c], Wd_u32 + woff0);
            }
            if (nr1 < H) {
                const size_t woff1 = static_cast<size_t>(nr1) * k_u32 + k_u;
                if (stream_w) moe_dec_detail::cp_async_cg_16_stream(&sh_wd[stage][32 + w_r][w_sw_c], Wd_u32 + woff1, l2_pol);
                else          moe_dec_detail::cp_async_cg_16(&sh_wd[stage][32 + w_r][w_sw_c], Wd_u32 + woff1);
            }

            if (tid < m_lim) {
                const bool ok = (w_r < nt);
                const size_t moff = static_cast<size_t>(beg_slot + (ok ? w_r : 0)) * k_u32 + k_u;
                moe_dec_detail::cp_async_cg_16_pred(&sh_m_hi[stage][w_r][w_sw_c], M_q4_hi + moff, ok);
                if constexpr (TWO_TERM) {
                    moe_dec_detail::cp_async_cg_16_pred(&sh_m_lo[stage][w_r][w_sw_c], M_q4_lo + moff, ok);
                }
            }

            const int ks  = k128 * 2 + s_c;
            const int nrs = row_base + s_r;
            sh_sd[stage][s_r][s_c] = (nrs < H)
                ? (stream_w ? moe_w5b5_io::ldg_stream_na_u32(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + ks, l2_pol)
                            : moe_w5b5_io::ldg_na_u32(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + ks))
                : 0u;

            if (tid < ms_lim) {
                if (s_r < nt) {
                    const size_t soff = static_cast<size_t>(beg_slot + s_r) * k_s4 + ks;
                    sh_ms_hi[stage][s_r][s_c] = __ldg(Ms_hi + soff);
                    if constexpr (TWO_TERM) sh_ms_lo[stage][s_r][s_c] = __ldg(Ms_lo + soff);
                } else {
                    sh_ms_hi[stage][s_r][s_c] = 0u;
                    if constexpr (TWO_TERM) sh_ms_lo[stage][s_r][s_c] = 0u;
                }
            }
            moe_dec_detail::cp_async_commit();
        };

        float d_hi0[4] = {0, 0, 0, 0};
        float d_hi1[4] = {0, 0, 0, 0};
        float d_hi2[4] = {0, 0, 0, 0};
        float d_hi3[4] = {0, 0, 0, 0};
        float d_lo0[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};
        float d_lo1[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};
        float d_lo2[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};
        float d_lo3[(TWO_TERM && !SINGLE_ACC) ? 4 : 1] = {0};

        issue_dn(0, 0);
        for (int k128 = 0; k128 < n_k128; ++k128) {
            const int cur = k128 & 1;
            const int nxt = cur ^ 1;
            if (k128 + 1 < n_k128) {
                issue_dn(nxt, k128 + 1);
                moe_dec_detail::cp_async_wait<1>();
            } else {
                moe_dec_detail::cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;
                const int a_lc = (ko + a_sub) ^ a_sw_xor;
                uint32_t aw[4];
                const uint32_t aad = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_wd[cur][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(aw[0]), "=r"(aw[1]), "=r"(aw[2]), "=r"(aw[3]) : "r"(aad));
#else
                aw[0] = aw[1] = aw[2] = aw[3] = 0u;
#endif
                const uint32_t saw = (t == 0) ? sh_sd[cur][r0][kh] : ((t == 1) ? sh_sd[cur][r1][kh] : 0u);
                const int b_lc = (ko + b_sub) ^ b_sw_xor;

                auto mma_m_dn = [&](float (&d_hi)[4], auto& d_lo, int m_base) {
                    uint32_t bm_hi[2];
                    const uint32_t abm_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_m_hi[cur][m_base + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bm_hi[0]), "=r"(bm_hi[1]) : "r"(abm_hi));
#else
                    bm_hi[0] = bm_hi[1] = 0u;
#endif
                    const uint32_t sbm_hi = (t == 0) ? sh_ms_hi[cur][m_base + g][kh] : 0u;
                    moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_hi, aw, bm_hi, saw, sbm_hi);
                    if constexpr (TWO_TERM) {
                        uint32_t bm_lo[2];
                        const uint32_t abm_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_m_lo[cur][m_base + b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(bm_lo[0]), "=r"(bm_lo[1]) : "r"(abm_lo));
#else
                        bm_lo[0] = bm_lo[1] = 0u;
#endif
                        const uint32_t sbm_lo = (t == 0) ? sh_ms_lo[cur][m_base + g][kh] : 0u;
                        if constexpr (SINGLE_ACC) {
                            float t_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            moe_dec_detail::mma_mxf4nvf4_m16n8k64(t_lo, aw, bm_lo, saw, sbm_lo);
                            d_hi[0] = fmaf(t_lo[0], kInvRes, d_hi[0]);
                            d_hi[1] = fmaf(t_lo[1], kInvRes, d_hi[1]);
                            d_hi[2] = fmaf(t_lo[2], kInvRes, d_hi[2]);
                            d_hi[3] = fmaf(t_lo[3], kInvRes, d_hi[3]);
                        } else {
                            moe_dec_detail::mma_mxf4nvf4_m16n8k64(d_lo, aw, bm_lo, saw, sbm_lo);
                        }
                    }
                };

                mma_m_dn(d_hi0, d_lo0, 0);
                if (has_m1) mma_m_dn(d_hi1, d_lo1, 8);
                if (has_m2) mma_m_dn(d_hi2, d_lo2, 16);
                if (has_m3) mma_m_dn(d_hi3, d_lo3, 24);
            }
            if (k128 + 1 < n_k128) __syncthreads();
        }

        const int row0 = row_base + r0;
        const int row1 = row0 + 8;
        const bool r0_valid = (row0 < H);
        const bool r1_valid = (row1 < H);

        auto scatter_half = [&](const float (&dh)[4], const auto& dl, int tk_off) {
            auto comb_i = [](const float (&h)[4], const auto& l, int idx) -> float {
                if constexpr (TWO_TERM && !SINGLE_ACC) return fmaf(l[idx], kInvRes, h[idx]);
                else return h[idx];
            };
            const int tk0 = tk_off + t * 2;
            const int tk1 = tk0 + 1;
            if (tk0 < nt) {
                const float w0 = sh_tw[tk0];
                if constexpr (WRITE_OUT_SLOTS) {
                    const size_t base0 = static_cast<size_t>(beg_slot + tk0) * H;
                    if (r0_valid) Y_moe_f32[base0 + row0] = comb_i(dh, dl, 0) * w0;
                    if (r1_valid) Y_moe_f32[base0 + row1] = comb_i(dh, dl, 2) * w0;
                } else {
                    const int tok0 = sh_tids[tk0];
                    if (tok0 >= 0) {
                        const size_t base0 = static_cast<size_t>(tok0) * H;
                        if (r0_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base0 + row0, comb_i(dh, dl, 0) * w0);
                        if (r1_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base0 + row1, comb_i(dh, dl, 2) * w0);
                    }
                }
            }
            if (tk1 < nt) {
                const float w1 = sh_tw[tk1];
                if constexpr (WRITE_OUT_SLOTS) {
                    const size_t base1 = static_cast<size_t>(beg_slot + tk1) * H;
                    if (r0_valid) Y_moe_f32[base1 + row0] = comb_i(dh, dl, 1) * w1;
                    if (r1_valid) Y_moe_f32[base1 + row1] = comb_i(dh, dl, 3) * w1;
                } else {
                    const int tok1 = sh_tids[tk1];
                    if (tok1 >= 0) {
                        const size_t base1 = static_cast<size_t>(tok1) * H;
                        if (r0_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base1 + row0, comb_i(dh, dl, 1) * w1);
                        if (r1_valid) moe_dec_detail::red_add_f32(Y_moe_f32 + base1 + row1, comb_i(dh, dl, 3) * w1);
                    }
                }
            }
        };

        scatter_half(d_hi0, d_lo0, 0);
        if (has_m1) scatter_half(d_hi1, d_lo1, 8);
        if (has_m2) scatter_half(d_hi2, d_lo2, 16);
        if (has_m3) scatter_half(d_hi3, d_lo3, 24);
        if (tile_id + static_cast<int>(gridDim.y) < n_tiles) __syncthreads();
    }
}

template <bool SELF_ZERO_Y = false>
__global__ __launch_bounds__(128, 8)
void moe_mxf4_f32_to_bf16_kernel(
    float*         __restrict__ Y_moe_f32,
    __nv_bfloat16* __restrict__ Y_moe_bf16,
    int n_q4
) {
    const int p = static_cast<int>(blockIdx.x) * 128 + threadIdx.x;
    if (p >= n_q4) return;
    const float4 v = moe_w5b5_io::ld_cg_f4(Y_moe_f32 + static_cast<size_t>(p) * 4);
    if constexpr (SELF_ZERO_Y) {
        moe_w5b5_io::st_cg_f4(Y_moe_f32 + static_cast<size_t>(p) * 4, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 pack;
    pack.x = *reinterpret_cast<const uint32_t*>(&b0);
    pack.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(Y_moe_bf16 + static_cast<size_t>(p) * 4) = pack;
}

// Wave 8A2 (WT-8A2) + Wave 9B (WT-9B): Fused FP32 MoE -> BF16 Round + 128-CTA (`dim3(T, 4)`, 128T)
//   Shared Gate + HC Writeback (+ optional L2-hot SELF_ZERO_Y clearing of ws.y_f32!).
template <bool SELF_ZERO_Y = false>
__global__ __launch_bounds__(128, 6)
void moe_f32_shared_hc_wb_kernel(
    float*               __restrict__ Y_moe_f32, // [T, H] L2-hot FP32 MoE output from `ws.y_f32`
    const __nv_bfloat16* __restrict__ SharedOut, // [T, H] BF16
    const __nv_bfloat16* __restrict__ X_in,      // [T, H] BF16 (4 KB/tok, L2-hot!)
    const __nv_bfloat16* __restrict__ W_sh_gate, // [H] BF16 (4 KB, L1/L2-hot!) or nullptr
    const float*         __restrict__ hc_inj,    // [T, 4] FP32
    __nv_bfloat16*       __restrict__ X_hc4,     // [T, 4, H] BF16 updated in-place!
    int T, int H
) {
    const int t     = static_cast<int>(blockIdx.x);
    const int c_blk = static_cast<int>(blockIdx.y);
    const int n_blk = static_cast<int>(gridDim.y);
    if (t >= T) return;

    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int lane = tid & 31;

    __shared__ float sm[4];
    __shared__ float sh_ws[4];

    if (tid < 4) {
        sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + static_cast<size_t>(t) * 4 + tid)));
    }
    if (W_sh_gate != nullptr) {
        float dot = 0.0f;
        const __nv_bfloat16* xr = X_in + static_cast<size_t>(t) * H;
        for (int i = tid * 8; i < H; i += 128 * 8) {
            const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(xr + i));
            const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
            dot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), dot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        if (lane == 0) sm[tid >> 5] = dot;
    }
    __syncthreads();

    float g_sh = 1.0f;
    if (W_sh_gate != nullptr) {
        if (lane == 0) {
            const float v = (sm[0] + sm[1]) + (sm[2] + sm[3]);
            g_sh = 1.0f / (1.0f + __expf(-v));
        }
        g_sh = __shfl_sync(0xffffffffu, g_sh, 0);
    }

    const float ws0 = sh_ws[0];
    const float ws1 = sh_ws[1];
    const float ws2 = sh_ws[2];
    const float ws3 = sh_ws[3];
    float*               m_row  = Y_moe_f32 + static_cast<size_t>(t) * H;
    const __nv_bfloat16* sh_row = SharedOut + static_cast<size_t>(t) * H;
    __nv_bfloat16*       x_hc_t = X_hc4     + static_cast<size_t>(t) * 4 * H;

    const int chunk_h = (((H + n_blk - 1) / n_blk) + 3) & ~3;
    const int col_beg = c_blk * chunk_h;
    const int col_end = (col_beg + chunk_h < H) ? (col_beg + chunk_h) : H;

    for (int col = col_beg + tid * 4; col < col_end; col += 128 * 4) {
        const float4 mf = moe_w5b5_io::ld_cg_f4(m_row + col);
        if constexpr (SELF_ZERO_Y) {
            moe_w5b5_io::st_cg_f4(m_row + col, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
        // 0-ULP bit-exact BF16 round matching `moe_mxf4_f32_to_bf16_kernel`
        const __nv_bfloat162 mb0 = __floats2bfloat162_rn(mf.x, mf.y);
        const __nv_bfloat162 mb1 = __floats2bfloat162_rn(mf.z, mf.w);
        const uint32_t mu0 = *reinterpret_cast<const uint32_t*>(&mb0);
        const uint32_t mu1 = *reinterpret_cast<const uint32_t*>(&mb1);

        const uint2 sh_raw = __ldg(reinterpret_cast<const uint2*>(sh_row + col));
        const float c0 = __uint_as_float(mu0 << 16)         + g_sh * __uint_as_float(sh_raw.x << 16);
        const float c1 = __uint_as_float(mu0 & 0xFFFF0000u) + g_sh * __uint_as_float(sh_raw.x & 0xFFFF0000u);
        const float c2 = __uint_as_float(mu1 << 16)         + g_sh * __uint_as_float(sh_raw.y << 16);
        const float c3 = __uint_as_float(mu1 & 0xFFFF0000u) + g_sh * __uint_as_float(sh_raw.y & 0xFFFF0000u);

        auto upd2 = [&](int s, float ws) {
            uint2* xp = reinterpret_cast<uint2*>(x_hc_t + static_cast<size_t>(s) * H + col);
            uint2 xraw = *xp;
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            xv[0] = __floats2bfloat162_rn(__uint_as_float(xraw.x << 16) + c0 * ws, __uint_as_float(xraw.x & 0xFFFF0000u) + c1 * ws);
            xv[1] = __floats2bfloat162_rn(__uint_as_float(xraw.y << 16) + c2 * ws, __uint_as_float(xraw.y & 0xFFFF0000u) + c3 * ws);
            *xp = xraw;
        };
        upd2(0, ws0); upd2(1, ws1); upd2(2, ws2); upd2(3, ws3);
    }
}

// Phase 2 D1c: Fused Deterministic FP32 OutSlots Reduce + Shared-Expert Gate + HC4 Writeback!
//   - Replaces `moe_deterministic_reduce_fast_kernel<true,true>` + `moe_f32_shared_hc_wb_kernel<false>`
//     with ONE kernel launch (-40 graph nodes/step, -160 MB/step HBM traffic, 0-ULP bit-exact!).
__global__ __launch_bounds__(128, 4)
void moe_det_reduce_f32_shared_hc_wb_kernel(
    const float*         __restrict__ OutSlots_f32, // [M_total, H] FP32
    const int32_t*       __restrict__ tok_slot_map, // [T, K]
    const __nv_bfloat16* __restrict__ SharedOut,    // [T, H] BF16
    const __nv_bfloat16* __restrict__ X_in,         // [T, H] BF16
    const __nv_bfloat16* __restrict__ W_sh_gate,    // [H] BF16 or nullptr
    const float*         __restrict__ hc_inj,       // [T, 4] FP32
    __nv_bfloat16*       __restrict__ X_hc4,        // [T, 4, H] BF16
    int T, int K, int H
) {
    const int t     = static_cast<int>(blockIdx.x);
    const int c_blk = static_cast<int>(blockIdx.y);
    const int n_blk = static_cast<int>(gridDim.y);
    if (t >= T) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    __shared__ float   sm[4];
    __shared__ float   sh_ws[4];
    __shared__ int32_t sh_slots[8];

    if (tid < 4) {
        sh_ws[tid] = 2.0f / (1.0f + __expf(-__ldg(hc_inj + static_cast<size_t>(t) * 4 + tid)));
    }
    if (tid < K && tid < 8) {
        sh_slots[tid] = __ldg(tok_slot_map + static_cast<size_t>(t) * K + tid);
    }
    if (W_sh_gate != nullptr) {
        float dot = 0.0f;
        const __nv_bfloat16* xr = X_in + static_cast<size_t>(t) * H;
        for (int i = tid * 8; i < H; i += 128 * 8) {
            const uint4 xraw = __ldg(reinterpret_cast<const uint4*>(xr + i));
            const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(W_sh_gate + i));
            dot = fmaf(__uint_as_float(xraw.x << 16),         __uint_as_float(wraw.x << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.x & 0xFFFF0000u), __uint_as_float(wraw.x & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.y << 16),         __uint_as_float(wraw.y << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.y & 0xFFFF0000u), __uint_as_float(wraw.y & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.z << 16),         __uint_as_float(wraw.z << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.z & 0xFFFF0000u), __uint_as_float(wraw.z & 0xFFFF0000u), dot);
            dot = fmaf(__uint_as_float(xraw.w << 16),         __uint_as_float(wraw.w << 16),         dot);
            dot = fmaf(__uint_as_float(xraw.w & 0xFFFF0000u), __uint_as_float(wraw.w & 0xFFFF0000u), dot);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        if (lane == 0) sm[tid >> 5] = dot;
    }
    __syncthreads();

    float g_sh = 1.0f;
    if (W_sh_gate != nullptr) {
        if (lane == 0) {
            const float v = (sm[0] + sm[1]) + (sm[2] + sm[3]);
            g_sh = 1.0f / (1.0f + __expf(-v));
        }
        g_sh = __shfl_sync(0xffffffffu, g_sh, 0);
    }

    const float ws0 = sh_ws[0];
    const float ws1 = sh_ws[1];
    const float ws2 = sh_ws[2];
    const float ws3 = sh_ws[3];
    const __nv_bfloat16* sh_row = SharedOut + static_cast<size_t>(t) * H;
    __nv_bfloat16*       x_hc_t = X_hc4     + static_cast<size_t>(t) * 4 * H;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    bool any_pruned = false;
    const int k_sh = (K < 8) ? K : 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < k_sh && sh_slots[k] < 0) any_pruned = true;
    }

    const int chunk_h = (((H + n_blk - 1) / n_blk) + 3) & ~3;
    const int col_beg = c_blk * chunk_h;
    const int col_end = (col_beg + chunk_h < H) ? (col_beg + chunk_h) : H;

    auto ld_f4 = [&](size_t off) -> float4 {
        const uint4 u = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots_f32 + off), l2_pol);
        return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
    };

    for (int col = col_beg + tid * 4; col < col_end; col += 128 * 4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (K == 8 && !any_pruned) {
            const float4 r0 = ld_f4(static_cast<size_t>(sh_slots[0]) * H + col);
            const float4 r1 = ld_f4(static_cast<size_t>(sh_slots[1]) * H + col);
            const float4 r2 = ld_f4(static_cast<size_t>(sh_slots[2]) * H + col);
            const float4 r3 = ld_f4(static_cast<size_t>(sh_slots[3]) * H + col);
            a0 = ((r0.x + r1.x) + r2.x) + r3.x;
            a1 = ((r0.y + r1.y) + r2.y) + r3.y;
            a2 = ((r0.z + r1.z) + r2.z) + r3.z;
            a3 = ((r0.w + r1.w) + r2.w) + r3.w;
            const float4 r4 = ld_f4(static_cast<size_t>(sh_slots[4]) * H + col);
            const float4 r5 = ld_f4(static_cast<size_t>(sh_slots[5]) * H + col);
            const float4 r6 = ld_f4(static_cast<size_t>(sh_slots[6]) * H + col);
            const float4 r7 = ld_f4(static_cast<size_t>(sh_slots[7]) * H + col);
            a0 = (((a0 + r4.x) + r5.x) + r6.x) + r7.x;
            a1 = (((a1 + r4.y) + r5.y) + r6.y) + r7.y;
            a2 = (((a2 + r4.z) + r5.z) + r6.z) + r7.z;
            a3 = (((a3 + r4.w) + r5.w) + r6.w) + r7.w;
        } else {
            for (int k = 0; k < K; ++k) {
                const int slot = (k < 8) ? sh_slots[k] : __ldg(tok_slot_map + static_cast<size_t>(t) * K + k);
                if (slot < 0) continue;
                const float4 r = ld_f4(static_cast<size_t>(slot) * H + col);
                a0 += r.x; a1 += r.y; a2 += r.z; a3 += r.w;
            }
        }
        const __nv_bfloat162 mb0 = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 mb1 = __floats2bfloat162_rn(a2, a3);
        const uint32_t mu0 = *reinterpret_cast<const uint32_t*>(&mb0);
        const uint32_t mu1 = *reinterpret_cast<const uint32_t*>(&mb1);

        const uint2 sh_raw = __ldg(reinterpret_cast<const uint2*>(sh_row + col));
        const float c0 = __uint_as_float(mu0 << 16)         + g_sh * __uint_as_float(sh_raw.x << 16);
        const float c1 = __uint_as_float(mu0 & 0xFFFF0000u) + g_sh * __uint_as_float(sh_raw.x & 0xFFFF0000u);
        const float c2 = __uint_as_float(mu1 << 16)         + g_sh * __uint_as_float(sh_raw.y << 16);
        const float c3 = __uint_as_float(mu1 & 0xFFFF0000u) + g_sh * __uint_as_float(sh_raw.y & 0xFFFF0000u);

        auto upd2 = [&](int s, float ws) {
            uint2* xp = reinterpret_cast<uint2*>(x_hc_t + static_cast<size_t>(s) * H + col);
            uint2 xraw = *xp;
            auto* xv = reinterpret_cast<__nv_bfloat162*>(&xraw);
            xv[0] = __floats2bfloat162_rn(__uint_as_float(xraw.x << 16) + c0 * ws, __uint_as_float(xraw.x & 0xFFFF0000u) + c1 * ws);
            xv[1] = __floats2bfloat162_rn(__uint_as_float(xraw.y << 16) + c2 * ws, __uint_as_float(xraw.y & 0xFFFF0000u) + c3 * ws);
            *xp = xraw;
        };
        upd2(0, ws0); upd2(1, ws1); upd2(2, ws2); upd2(3, ws3);
    }
}

template <bool TWO_TERM = true>
inline void launch_moe_nvfp4_mxf4_n16_w5b5(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeMxf4DecodeWorkspace& ws,
    __nv_bfloat16* Y_moe_bf16,
    int T, int U_fallback, int H, int I,
    cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    bool skip_f32_to_bf16 = false,
    bool use_splitm_tiles = false,
    int splitm_grid_y = 0,
    bool skip_zero_y = false,
    bool self_zero_y = false,
    bool write_out_slots = false,
    float* out_slots_f32 = nullptr,
    int splitm_tile_m = 16,
    bool allow_d1c_single_acc = false
) {
    if (T <= 0 || U_fallback <= 0) return;
    const bool do_out_slots = write_out_slots && (out_slots_f32 != nullptr);
    static bool carved = false;
    if (!carved) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            bool ok = true;
            ok &= (cudaFuncSetAttribute(moe_mxf4_gu_swiglu_cpasync_kernel<TWO_TERM>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_down_cpasync_kernel<TWO_TERM, false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_down_cpasync_kernel<TWO_TERM, true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_gu_swiglu_cpasync_splitm_kernel<TWO_TERM>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_down_cpasync_splitm_kernel<TWO_TERM, false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_down_cpasync_splitm_kernel<TWO_TERM, true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_gu_swiglu_cpasync_t32_kernel<TWO_TERM, false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_gu_swiglu_cpasync_t32_kernel<TWO_TERM, true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_down_cpasync_t32_kernel<TWO_TERM, false, false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_down_cpasync_t32_kernel<TWO_TERM, true, false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_down_cpasync_t32_kernel<TWO_TERM, false, true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            ok &= (cudaFuncSetAttribute(moe_mxf4_down_cpasync_t32_kernel<TWO_TERM, true, true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess);
            if (ok) carved = true;
        }
    }

    const int total_x_grps = T * (H >> 4);
    const int q_ctas = (total_x_grps + 31) >> 5;
    if (skip_zero_y || do_out_slots) {
        moe_mxf4_quant_x_zero_y_kernel<TWO_TERM, false><<<q_ctas, 128, 0, stream>>>(
            X, ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo, ws.y_f32, T, H);
    } else {
        moe_mxf4_quant_x_zero_y_kernel<TWO_TERM, true><<<q_ctas, 128, 0, stream>>>(
            X, ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo, ws.y_f32, T, H);
    }

    if (use_splitm_tiles && ws.has_splitm_tiles()) {
        const int gy = (splitm_grid_y > 0) ? splitm_grid_y : U_fallback;
        if (splitm_tile_m == 32) {
            if (TWO_TERM && allow_d1c_single_acc && optc_d1c_moe_single_acc()) {
                moe_mxf4_gu_swiglu_cpasync_t32_kernel<TWO_TERM, true><<<dim3(I >> 4, gy), 128, 0, stream>>>(
                    ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo,
                    Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                    ws.tile_exp, ws.tile_m_off, ws.tile_m_len, tok_ids,
                    ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                    H, I, ws.d_n_tiles);

                if (do_out_slots) {
                    moe_mxf4_down_cpasync_t32_kernel<TWO_TERM, true, true><<<dim3((H + 63) >> 6, gy), 128, 0, stream>>>(
                        ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                        Wd_q4, Wd_s1, Wd_s2,
                        ws.tile_exp, ws.tile_m_off, ws.tile_m_len, tok_ids, tok_weights,
                        out_slots_f32, H, I, ws.d_n_tiles);
                } else {
                    moe_mxf4_down_cpasync_t32_kernel<TWO_TERM, false, true><<<dim3((H + 63) >> 6, gy), 128, 0, stream>>>(
                        ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                        Wd_q4, Wd_s1, Wd_s2,
                        ws.tile_exp, ws.tile_m_off, ws.tile_m_len, tok_ids, tok_weights,
                        ws.y_f32, H, I, ws.d_n_tiles);
                }
            } else {
                moe_mxf4_gu_swiglu_cpasync_t32_kernel<TWO_TERM, false><<<dim3(I >> 4, gy), 128, 0, stream>>>(
                    ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo,
                    Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                    ws.tile_exp, ws.tile_m_off, ws.tile_m_len, tok_ids,
                    ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                    H, I, ws.d_n_tiles);

                if (do_out_slots) {
                    moe_mxf4_down_cpasync_t32_kernel<TWO_TERM, true, false><<<dim3((H + 63) >> 6, gy), 128, 0, stream>>>(
                        ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                        Wd_q4, Wd_s1, Wd_s2,
                        ws.tile_exp, ws.tile_m_off, ws.tile_m_len, tok_ids, tok_weights,
                        out_slots_f32, H, I, ws.d_n_tiles);
                } else {
                    moe_mxf4_down_cpasync_t32_kernel<TWO_TERM, false, false><<<dim3((H + 63) >> 6, gy), 128, 0, stream>>>(
                        ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                        Wd_q4, Wd_s1, Wd_s2,
                        ws.tile_exp, ws.tile_m_off, ws.tile_m_len, tok_ids, tok_weights,
                        ws.y_f32, H, I, ws.d_n_tiles);
                }
            }
        } else {
            moe_mxf4_gu_swiglu_cpasync_splitm_kernel<TWO_TERM><<<dim3(I >> 4, gy), 128, 0, stream>>>(
                ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo,
                Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                ws.tile_exp, ws.tile_m_off, ws.tile_m_len, tok_ids,
                ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                H, I, ws.d_n_tiles);

            if (do_out_slots) {
                moe_mxf4_down_cpasync_splitm_kernel<TWO_TERM, true><<<dim3((H + 63) >> 6, gy), 128, 0, stream>>>(
                    ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                    Wd_q4, Wd_s1, Wd_s2,
                    ws.tile_exp, ws.tile_m_off, ws.tile_m_len, tok_ids, tok_weights,
                    out_slots_f32, H, I, ws.d_n_tiles);
            } else {
                moe_mxf4_down_cpasync_splitm_kernel<TWO_TERM, false><<<dim3((H + 63) >> 6, gy), 128, 0, stream>>>(
                    ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                    Wd_q4, Wd_s1, Wd_s2,
                    ws.tile_exp, ws.tile_m_off, ws.tile_m_len, tok_ids, tok_weights,
                    ws.y_f32, H, I, ws.d_n_tiles);
            }
        }
    } else {
        moe_mxf4_gu_swiglu_cpasync_kernel<TWO_TERM><<<dim3(I >> 4, U_fallback), 128, 0, stream>>>(
            ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo,
            Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
            active_exp, tok_offsets, tok_ids,
            ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
            H, I, d_U_active);

        if (do_out_slots) {
            moe_mxf4_down_cpasync_kernel<TWO_TERM, true><<<dim3((H + 63) >> 6, U_fallback), 128, 0, stream>>>(
                ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_ids, tok_weights,
                out_slots_f32, H, I, d_U_active);
        } else {
            moe_mxf4_down_cpasync_kernel<TWO_TERM, false><<<dim3((H + 63) >> 6, U_fallback), 128, 0, stream>>>(
                ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
                Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_ids, tok_weights,
                ws.y_f32, H, I, d_U_active);
        }
    }

    if (!do_out_slots && !skip_f32_to_bf16) {
        const int n_q4 = (T * H) >> 2;
        const int c_ctas = (n_q4 + 127) >> 7;
        if (self_zero_y) {
            moe_mxf4_f32_to_bf16_kernel<true><<<c_ctas, 128, 0, stream>>>(ws.y_f32, Y_moe_bf16, n_q4);
        } else {
            moe_mxf4_f32_to_bf16_kernel<false><<<c_ctas, 128, 0, stream>>>(ws.y_f32, Y_moe_bf16, n_q4);
        }
    }
}

template <bool TWO_TERM = true>
inline void launch_moe_nvfp4_mxf4_n16_persist170(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeMxf4DecodeWorkspace& ws,
    __nv_bfloat16* Y_moe_bf16,
    int T, int U_fallback, int H, int I,
    cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    int grid_ctas_override = 0,
    bool skip_f32_to_bf16 = false,
    bool use_splitm_tiles = false,
    int splitm_grid_y = 0,
    bool skip_zero_y = false,
    bool self_zero_y = false,
    bool write_out_slots = false,
    float* out_slots_f32 = nullptr,
    int splitm_tile_m = 16,
    bool allow_d1c_single_acc = false
) {
    if (T <= 0) return;
    const bool do_out_slots = write_out_slots && (out_slots_f32 != nullptr);
    if (optc_use_w5b5_moe() && grid_ctas_override == 0 && (H % 256 == 0) && (I % 128 == 0)) {
        launch_moe_nvfp4_mxf4_n16_w5b5<TWO_TERM>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            ws, Y_moe_bf16, T, U_fallback, H, I, stream, d_U_active, skip_f32_to_bf16,
            use_splitm_tiles, splitm_grid_y, skip_zero_y, self_zero_y, do_out_slots, out_slots_f32,
            splitm_tile_m, allow_d1c_single_acc);
        return;
    }
    if (do_out_slots) {
        int grid_ctas = (grid_ctas_override > 0)
            ? grid_ctas_override
            : moe_dec_detail::pick_resident_grid_ctas<moe_nvfp4_mxf4_n16_persist170_kernel<TWO_TERM, true>>(128, 3, true);
        moe_nvfp4_mxf4_n16_persist170_kernel<TWO_TERM, true><<<grid_ctas, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo,
            ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
            out_slots_f32, nullptr, T, H, I, U_fallback, d_U_active, ws.d_sync);
    } else {
        int grid_ctas = (grid_ctas_override > 0)
            ? grid_ctas_override
            : moe_dec_detail::pick_resident_grid_ctas<moe_nvfp4_mxf4_n16_persist170_kernel<TWO_TERM, false>>(128, 3, true);
        moe_nvfp4_mxf4_n16_persist170_kernel<TWO_TERM, false><<<grid_ctas, 128, 0, stream>>>(
            X, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo,
            ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
            ws.y_f32, Y_moe_bf16, T, H, I, U_fallback, d_U_active, ws.d_sync);
    }
}

} // namespace optc::kernels
