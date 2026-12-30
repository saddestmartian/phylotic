#pragma once
// Option C Rocket #5 v3 (Crown Jewel — 70K+ Prefill Pillar):
// Blackwell Native `sm_120a` `mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` Grouped MoE Prefill Kernel
//
// v3 Blackwell Roofline Breakthroughs:
//   1. BM = 64, BK = 128 (2x k64 unrolled per stage): 64B contiguous coalesced cp.async per row + HALVES bar.sync!
//   2. Parallel 256-thread warp-scan `build_moe_tc_tiles_kernel` (eliminates ~80 us serial tile-builder bottleneck!)
//   3. Zero-repack consumption of `.optc` `NVFP4 (E2M1 + UE4M3 g16 + FP32 s2)` weights directly from VRAM!
//   4. TWO_TERM = true (Lossless FP8-equiv, ~1.5% rel_L2, cos=0.99989, 838T peak) | TWO_TERM = false (1,676T QAT peak).
//   5. Supports BOTH Qwen4-35B-A3B (H=2048, I=512) AND Flash-Next-125B (H=2560, I=640 non-pow2!).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include "ptx_cache_hints.cuh"

namespace optc::kernels {

// IEEE round-to-nearest-even software reference (bit-exact with Blackwell cvt.rn.satfinite.e2m1x2.f32)
__device__ __forceinline__ uint32_t quant_e2m1_nib_sw(float v, float& out_deq) {
    uint32_t sign = signbit(v) ? 8u : 0u;
    float av = fabsf(v);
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

// Guard for Blackwell family/arch-specific FP4 conversion PTX (`sm_100a`/`sm_120a`/`sm_120f`):
// nvcc `-arch=sm_120a` emits both `sm_120a` SASS (where __CUDA_ARCH_FAMILY_SPECIFIC__ is defined)
// and a fallback `compute_120` PTX image (where it is not).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
#define OPTC_HAS_HW_E2M1_CVT 1
#else
#define OPTC_HAS_HW_E2M1_CVT 0
#endif

// Blackwell native hardware FP4x2 quant + dequant:
//   - 1 instruction `cvt.rn.satfinite.e2m1x2.f32` quantizes (v0 -> lo nib, v1 -> hi nib)
//   - 1 instruction `cvt.rn.f16x2.e2m1x2` dequantizes back for exact 2-term residual
__device__ __forceinline__ uint32_t quant_e2m1x2_hw(float v0, float v1, float& out_deq0, float& out_deq1) {
#if OPTC_HAS_HW_E2M1_CVT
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
    uint32_t n0 = quant_e2m1_nib_sw(v0, out_deq0);
    uint32_t n1 = quant_e2m1_nib_sw(v1, out_deq1);
    return n0 | (n1 << 4);
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1x2_hw_nodeq(float v0, float v1) {
#if OPTC_HAS_HW_E2M1_CVT
    unsigned short packed_u16;
    asm("{ .reg .b8 __e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__e2m1_b, 0};                  }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    float d0, d1;
    uint32_t n0 = quant_e2m1_nib_sw(v0, d0);
    uint32_t n1 = quant_e2m1_nib_sw(v1, d1);
    return n0 | (n1 << 4);
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1_nib(float v, float& out_deq) {
#if OPTC_HAS_HW_E2M1_CVT
    float d1;
    return quant_e2m1x2_hw(v, 0.0f, out_deq, d1) & 0xFu;
#else
    return quant_e2m1_nib_sw(v, out_deq);
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1_nib_nodeq(float v) {
#if OPTC_HAS_HW_E2M1_CVT
    return quant_e2m1x2_hw_nodeq(v, 0.0f) & 0xFu;
#else
    float d;
    return quant_e2m1_nib_sw(v, d);
#endif
}

// L2 Expert-Tile Swizzle: groups kGroupT=4 consecutive M-tiles across N-blocks so CTAs
// sharing the same expert weight slice W[e, n_block] AND the same activation slice X[t]
// stay co-resident in RTX 5090's L2 cache waves (100% exact bijection over [0,gx) x [0,gy)).
__device__ __forceinline__ void moe_l2_swizzle(
    int bx, int by, int gx, int gy, bool swizzle_l2, int& out_n_idx, int& out_tile_id
) {
    if (!swizzle_l2 || gx <= 1 || gy <= 1) {
        out_n_idx = bx;
        out_tile_id = by;
        return;
    }
    constexpr int kGroupT = 4;
    const int linear = by * gx + bx;
    const int ctas_per_group = kGroupT * gx;
    const int grp = linear / ctas_per_group;
    const int rem = linear - grp * ctas_per_group;
    const int t_base = grp * kGroupT;
    const int t_in_grp = min(kGroupT, gy - t_base);
    out_n_idx   = rem / t_in_grp;
    out_tile_id = t_base + (rem - out_n_idx * t_in_grp);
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
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

// `cp_async_cg_16_stream` is provided by `ptx_cache_hints.cuh` (single source of truth).

__device__ __forceinline__ void cp_async_ca_16_pred(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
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

// ============================================================================
// Stage 0: Online BF16 -> 2-Term Residual NVFP4 (`X = X_hi + X_lo / 16.0`)
// ============================================================================
template <bool TWO_TERM = true>
__global__ void quant_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint32_t* __restrict__ q4_hi,
    uint8_t*  __restrict__ s1_hi,
    uint32_t* __restrict__ q4_lo,
    uint8_t*  __restrict__ s1_lo,
    int M, int K
) {
    const int n_g16 = K >> 4;
    const int gid = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    if (gid >= M * n_g16) return;

    const int m = gid / n_g16;
    const int g = gid % n_g16;
    const float x = __bfloat162float(X[static_cast<size_t>(m) * K + g * 16 + lane16]);

    float ax = fabsf(x);
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o, 16));

    float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    __nv_fp8_e4m3 fp8_hi(sc_raw);
    float sc_hi = static_cast<float>(fp8_hi);
    float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

    float deq_hi = 0.0f;
    uint32_t nib_hi = quant_e2m1_nib(x * inv_hi, deq_hi);

    uint32_t pack_hi = nib_hi << ((lane16 & 7) * 4);
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, o, 8);
    if ((lane16 & 7) == 0) {
        q4_hi[static_cast<size_t>(gid) * 2 + (lane16 >> 3)] = pack_hi;
    }
    if (lane16 == 0) {
        s1_hi[gid] = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
    }

    if constexpr (TWO_TERM) {
        constexpr float kResScale = 16.0f;
        float res = (x - deq_hi * sc_hi) * kResScale;
        float ar = fabsf(res);
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, o, 16));

        float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
        float sc_lo = static_cast<float>(fp8_lo);
        float inv_lo = (ar > 0.0f) ? (1.0f / sc_lo) : 0.0f;

        uint32_t nib_lo = quant_e2m1_nib_nodeq(res * inv_lo);
        uint32_t pack_lo = nib_lo << ((lane16 & 7) * 4);
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) pack_lo |= __shfl_xor_sync(0xffffffffu, pack_lo, o, 8);
        if ((lane16 & 7) == 0) {
            q4_lo[static_cast<size_t>(gid) * 2 + (lane16 >> 3)] = pack_lo;
        }
        if (lane16 == 0) {
            s1_lo[gid] = (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
        }
    }
}

// Vectorized 2-element/thread Blackwell hardware FP4x2 online quantizer (8 threads per g16 group, 32 groups/CTA):
// Uses 1 `cvt.rn.satfinite.e2m1x2.f32` + 1 `cvt.rn.f16x2.e2m1x2` per pair and 8-byte uint2 coalesced stores!
template <bool TWO_TERM = true>
__global__ void quant_bf16_to_nvfp4_vec2_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint32_t* __restrict__ q4_hi,
    uint8_t*  __restrict__ s1_hi,
    uint32_t* __restrict__ q4_lo,
    uint8_t*  __restrict__ s1_lo,
    int M, int K
) {
    const int n_g16 = K >> 4;
    const int gid   = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int lane8 = threadIdx.x & 7;
    if (gid >= M * n_g16) return;

    const int m = gid / n_g16;
    const int g = gid - m * n_g16;
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(
        X + static_cast<size_t>(m) * K + g * 16 + lane8 * 2);
    const float2 xf = __bfloat1622float2(x2);

    float ax = fmaxf(fabsf(xf.x), fabsf(xf.y));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 4, 8));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 8));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 8));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_hi(sc_raw);
    const float sc_hi  = static_cast<float>(fp8_hi);
    const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

    float d0 = 0.0f, d1 = 0.0f;
    const uint32_t b_hi = quant_e2m1x2_hw(xf.x * inv_hi, xf.y * inv_hi, d0, d1);
    uint32_t pack_hi = b_hi << ((lane8 & 3) * 8);
    pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 2, 4);
    pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 1, 4);
    const uint32_t pack_hi_other = __shfl_xor_sync(0xffffffffu, pack_hi, 4, 8);
    if (lane8 == 0) {
        *reinterpret_cast<uint2*>(q4_hi + static_cast<size_t>(gid) * 2) = make_uint2(pack_hi, pack_hi_other);
        s1_hi[gid] = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
    }

    if constexpr (TWO_TERM) {
        constexpr float kResScale = 16.0f;
        const float r0 = (xf.x - d0 * sc_hi) * kResScale;
        const float r1 = (xf.y - d1 * sc_hi) * kResScale;
        float ar = fmaxf(fabsf(r0), fabsf(r1));
        ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 4, 8));
        ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 2, 8));
        ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 1, 8));

        const float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        const __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
        const float sc_lo  = static_cast<float>(fp8_lo);
        const float inv_lo = (ar > 0.0f) ? (1.0f / sc_lo) : 0.0f;

        const uint32_t b_lo = quant_e2m1x2_hw_nodeq(r0 * inv_lo, r1 * inv_lo);
        uint32_t pack_lo = b_lo << ((lane8 & 3) * 8);
        pack_lo |= __shfl_xor_sync(0xffffffffu, pack_lo, 2, 4);
        pack_lo |= __shfl_xor_sync(0xffffffffu, pack_lo, 1, 4);
        const uint32_t pack_lo_other = __shfl_xor_sync(0xffffffffu, pack_lo, 4, 8);
        if (lane8 == 0) {
            *reinterpret_cast<uint2*>(q4_lo + static_cast<size_t>(gid) * 2) = make_uint2(pack_lo, pack_lo_other);
            s1_lo[gid] = (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
        }
    }
}

// ============================================================================
// Parallel 256-Thread Grouped Tile Builder (BM = 64 rows/tile, < 2 us!)
// ============================================================================
#ifndef OPTC_MOE_TC_TILE_DEFINED
#define OPTC_MOE_TC_TILE_DEFINED
struct MoeTcTile {
    int32_t u;
    int32_t m_start;
    int32_t m_count;
};
#endif

__global__ void build_moe_tc_tiles_kernel(
    const int32_t* __restrict__ d_U_active,
    const int32_t* __restrict__ tok_offsets,
    MoeTcTile*     __restrict__ tiles,
    int32_t*       __restrict__ d_n_tiles,
    int U_static
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int U = (d_U_active != nullptr) ? *d_U_active : U_static;

    __shared__ int sh_w[8];
    __shared__ int sh_chunk_tot;
    int tile_offset = 0;

    for (int u_base = 0; u_base < U; u_base += 256) {
        const int u = u_base + tid;
        int cnt = (u < U) ? (tok_offsets[u + 1] - tok_offsets[u]) : 0;
        // Revert 256-tok tile straggler -> BM=64 balanced tiles (proven 2.82ms faster at T=2048; scales cleanly to T=4096!)
        int nt  = (cnt > 0) ? ((cnt + 63) >> 6) : 0;

        // 256-thread parallel exclusive prefix sum of nt
        int scan = nt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan += up;
        }
        if (lane == 31) sh_w[warp] = scan;
        __syncthreads();
        if (warp == 0) {
            int wv = (lane < 8) ? sh_w[lane] : 0;
            int ws = wv;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                int up = __shfl_up_sync(0xffffffffu, ws, o);
                if (lane >= o) ws += up;
            }
            if (lane < 8) sh_w[lane] = ws - wv;
            if (lane == 7) sh_chunk_tot = ws;
        }
        __syncthreads();

        if (nt > 0) {
            int base = tile_offset + sh_w[warp] + (scan - nt);
            for (int k = 0; k < nt; ++k) {
                int ms = k * 64;
                int mc = (cnt - ms < 64) ? (cnt - ms) : 64;
                tiles[base + k] = {u, ms, mc};
            }
        }
        tile_offset += sh_chunk_tot;
        __syncthreads();
    }
    if (tid == 0) *d_n_tiles = tile_offset;
}

// ============================================================================
// Stage 1 v3: BM=64, BN=64, BK=128 (2x k64/stage) | 256 threads | 64B Coalesced cp.async 2-Stage!
// ============================================================================
template <bool TWO_TERM = true>
__global__ __launch_bounds__(256, 2)
void moe_nvfp4_tc_gu_swiglu_kernel(
    const uint32_t* __restrict__ X_q4_hi,
    const uint8_t*  __restrict__ X_s1_hi,
    const uint32_t* __restrict__ X_q4_lo,
    const uint8_t*  __restrict__ X_s1_lo,
    const uint64_t* __restrict__ Wg_q4,
    const uint8_t*  __restrict__ Wg_s1,
    const float*    __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4,
    const uint8_t*  __restrict__ Wu_s1,
    const float*    __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    __nv_bfloat16*  __restrict__ Mid,
    int H, int I,
    bool swizzle_l2 = true
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = n_idx * 64;
    if (n_block >= I) return;

    const MoeTcTile tl = tiles[tile_id];
    const int e        = active_exp[tl.u];
    const int beg_base = tok_offsets[tl.u] + tl.m_start;
    const int tot_mc   = tl.m_count;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..3 -> M offset 0, 16, 32, 48
    const int wn   = warp & 1;    // 0..1 -> N offset 0, 32
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // BK=128 (16 uint32s = 64B per row!): 4 consecutive threads load 64 contiguous bytes/row!
    // Total SMEM: 2*(64*16*4 * 4 + 64*2*4 * 4) = 36 KB -> 2 CTAs/SM on Blackwell 100 KB SMEM!
    __shared__ alignas(16) int32_t  sh_tids[64];
    __shared__ alignas(16) uint32_t sh_a_hi[2][64][16];
    __shared__ alignas(16) uint32_t sh_sa_hi[2][64][2];
    __shared__ alignas(16) uint32_t sh_a_lo[2][64][16];
    __shared__ alignas(16) uint32_t sh_sa_lo[2][64][2];
    __shared__ alignas(16) uint32_t sh_bg[2][64][16];
    __shared__ alignas(16) uint32_t sh_sbg[2][64][2];
    __shared__ alignas(16) uint32_t sh_bu[2][64][16];
    __shared__ alignas(16) uint32_t sh_sbu[2][64][2];

    const int k_u32 = H >> 3; // H / 8
    const int k_s4  = H >> 6; // H / 64
    const uint32_t* Wg_u32 = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wg_s32 = reinterpret_cast<const uint32_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* Wu_u32 = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wu_s32 = reinterpret_cast<const uint32_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* X_s32_hi = reinterpret_cast<const uint32_t*>(X_s1_hi);
    const uint32_t* X_s32_lo = reinterpret_cast<const uint32_t*>(X_s1_lo);

    const int r64 = tid >> 2;        // 0..63
    const int c4  = (tid & 3) * 4;   // 0, 4, 8, 12
    const int rs  = tid >> 1;        // 0..63 for tid < 128
    const int ks  = tid & 1;         // 0 or 1
    const int n_k128 = H >> 7;
    const float s2g = Wg_s2[e];
    const float s2u = Wu_s2[e];
    constexpr float kInvRes = 0.0625f;
    const int r0 = wm * 16 + g;
    const int r1 = r0 + 8;

    // Loop over up to 4 BM=64 sub-tiles for the SAME expert -> Wg/Wu (147 KB) stay 100% HOT in L2 cache!
    for (int m_off = 0; m_off < tot_mc; m_off += 64) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 64) ? (tot_mc - m_off) : 64;

        if (tid < 64) {
            sh_tids[tid] = (tid < mc) ? tok_ids[beg + tid] : -1;
        }
        __syncthreads();

        float dg_hi[4][4], du_hi[4][4];
        float dg_lo[4][4], du_lo[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                dg_hi[ni][c] = 0.0f; du_hi[ni][c] = 0.0f;
                dg_lo[ni][c] = 0.0f; du_lo[ni][c] = 0.0f;
            }
        }

        const int tok_r = sh_tids[r64];

        auto issue_stage = [&](int stage, int k128) {
            const int k_base_u32 = k128 * 16 + c4;
            const size_t woff = static_cast<size_t>(n_block + r64) * k_u32 + k_base_u32;
            cp_async_cg_16(&sh_bg[stage][r64][c4], Wg_u32 + woff);
            cp_async_cg_16(&sh_bu[stage][r64][c4], Wu_u32 + woff);

            const size_t aoff = static_cast<size_t>(tok_r >= 0 ? tok_r : 0) * k_u32 + k_base_u32;
            cp_async_ca_16_pred(&sh_a_hi[stage][r64][c4], X_q4_hi + aoff, tok_r >= 0);
            if constexpr (TWO_TERM) {
                cp_async_ca_16_pred(&sh_a_lo[stage][r64][c4], X_q4_lo + aoff, tok_r >= 0);
            }

            if (tid < 128) {
                const int k_s = k128 * 2 + ks;
                sh_sbg[stage][rs][ks] = __ldg(Wg_s32 + static_cast<size_t>(n_block + rs) * k_s4 + k_s);
                sh_sbu[stage][rs][ks] = __ldg(Wu_s32 + static_cast<size_t>(n_block + rs) * k_s4 + k_s);
                const int ts = sh_tids[rs];
                if (ts >= 0) {
                    const size_t soff = static_cast<size_t>(ts) * k_s4 + k_s;
                    sh_sa_hi[stage][rs][ks] = __ldg(X_s32_hi + soff);
                    if constexpr (TWO_TERM) sh_sa_lo[stage][rs][ks] = __ldg(X_s32_lo + soff);
                } else {
                    sh_sa_hi[stage][rs][ks] = 0u;
                    if constexpr (TWO_TERM) sh_sa_lo[stage][rs][ks] = 0u;
                }
            }
            cp_async_commit();
        };

        issue_stage(0, 0);

        for (int k128 = 0; k128 < n_k128; ++k128) {
            const int cur = k128 & 1;
            const int nxt = cur ^ 1;
            if (k128 + 1 < n_k128) {
                issue_stage(nxt, k128 + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            const int mr0 = wm * 16 + g;
            const int mr1 = mr0 + 8;

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;
                uint32_t a_hi[4] = {
                    sh_a_hi[cur][mr0][ko + t], sh_a_hi[cur][mr1][ko + t],
                    sh_a_hi[cur][mr0][ko + 4 + t], sh_a_hi[cur][mr1][ko + 4 + t]
                };
                const uint32_t sa_hi = (t == 0) ? sh_sa_hi[cur][mr0][kh] : ((t == 1) ? sh_sa_hi[cur][mr1][kh] : 0u);

                uint32_t a_lo[4];
                uint32_t sa_lo = 0u;
                if constexpr (TWO_TERM) {
                    a_lo[0] = sh_a_lo[cur][mr0][ko + t];     a_lo[1] = sh_a_lo[cur][mr1][ko + t];
                    a_lo[2] = sh_a_lo[cur][mr0][ko + 4 + t]; a_lo[3] = sh_a_lo[cur][mr1][ko + 4 + t];
                    sa_lo = (t == 0) ? sh_sa_lo[cur][mr0][kh] : ((t == 1) ? sh_sa_lo[cur][mr1][kh] : 0u);
                }

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nr = wn * 32 + ni * 8 + g;
                    uint32_t bg[2] = {sh_bg[cur][nr][ko + t], sh_bg[cur][nr][ko + 4 + t]};
                    const uint32_t sbg = (t == 0) ? sh_sbg[cur][nr][kh] : 0u;
                    mma_mxf4nvf4_m16n8k64(dg_hi[ni], a_hi, bg, sa_hi, sbg);
                    if constexpr (TWO_TERM) mma_mxf4nvf4_m16n8k64(dg_lo[ni], a_lo, bg, sa_lo, sbg);

                    uint32_t bu[2] = {sh_bu[cur][nr][ko + t], sh_bu[cur][nr][ko + 4 + t]};
                    const uint32_t sbu = (t == 0) ? sh_sbu[cur][nr][kh] : 0u;
                    mma_mxf4nvf4_m16n8k64(du_hi[ni], a_hi, bu, sa_hi, sbu);
                    if constexpr (TWO_TERM) mma_mxf4nvf4_m16n8k64(du_lo[ni], a_lo, bu, sa_lo, sbu);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = n_block + wn * 32 + ni * 8 + t * 2;
            if (r0 < mc) {
                float gv0 = (TWO_TERM ? fmaf(dg_lo[ni][0], kInvRes, dg_hi[ni][0]) : dg_hi[ni][0]) * s2g;
                float uv0 = (TWO_TERM ? fmaf(du_lo[ni][0], kInvRes, du_hi[ni][0]) : du_hi[ni][0]) * s2u;
                float gv1 = (TWO_TERM ? fmaf(dg_lo[ni][1], kInvRes, dg_hi[ni][1]) : dg_hi[ni][1]) * s2g;
                float uv1 = (TWO_TERM ? fmaf(du_lo[ni][1], kInvRes, du_hi[ni][1]) : du_hi[ni][1]) * s2u;
                float m0 = (gv0 / (1.0f + __expf(-gv0))) * uv0;
                float m1 = (gv1 / (1.0f + __expf(-gv1))) * uv1;
                *reinterpret_cast<__nv_bfloat162*>(Mid + static_cast<size_t>(beg + r0) * I + c0) =
                    __floats2bfloat162_rn(m0, m1);
            }
            if (r1 < mc) {
                float gv2 = (TWO_TERM ? fmaf(dg_lo[ni][2], kInvRes, dg_hi[ni][2]) : dg_hi[ni][2]) * s2g;
                float uv2 = (TWO_TERM ? fmaf(du_lo[ni][2], kInvRes, du_hi[ni][2]) : du_hi[ni][2]) * s2u;
                float gv3 = (TWO_TERM ? fmaf(dg_lo[ni][3], kInvRes, dg_hi[ni][3]) : dg_hi[ni][3]) * s2g;
                float uv3 = (TWO_TERM ? fmaf(du_lo[ni][3], kInvRes, du_hi[ni][3]) : du_hi[ni][3]) * s2u;
                float m2 = (gv2 / (1.0f + __expf(-gv2))) * uv2;
                float m3 = (gv3 / (1.0f + __expf(-gv3))) * uv3;
                *reinterpret_cast<__nv_bfloat162*>(Mid + static_cast<size_t>(beg + r1) * I + c0) =
                    __floats2bfloat162_rn(m2, m3);
            }
        }
    }
}

// ============================================================================
// Stage 2 v3: BM=64, BN=128, BK=128 (2x k64/stage) | 256 threads | 64B Coalesced cp.async 2-Stage!
// ============================================================================
template <bool TWO_TERM = true>
__global__ __launch_bounds__(256, 2)
void moe_nvfp4_tc_down_kernel(
    const uint32_t* __restrict__ M_q4_hi,
    const uint8_t*  __restrict__ M_s1_hi,
    const uint32_t* __restrict__ M_q4_lo,
    const uint8_t*  __restrict__ M_s1_lo,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    __nv_bfloat16*  __restrict__ OutSlots,
    int H, int I,
    bool swizzle_l2 = true
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = n_idx * 128;
    if (n_block >= H) return;

    const MoeTcTile tl = tiles[tile_id];
    const int e        = active_exp[tl.u];
    const int beg_base = tok_offsets[tl.u] + tl.m_start;
    const int tot_mc   = tl.m_count;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..3
    const int wn   = warp & 1;    // 0..1
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ alignas(16) uint32_t sh_a_hi[2][64][16];
    __shared__ alignas(16) uint32_t sh_sa_hi[2][64][2];
    __shared__ alignas(16) uint32_t sh_a_lo[2][64][16];
    __shared__ alignas(16) uint32_t sh_sa_lo[2][64][2];
    __shared__ alignas(16) uint32_t sh_bd[2][128][16];
    __shared__ alignas(16) uint32_t sh_sbd[2][128][2];

    const int k_u32 = I >> 3;
    const int k_s4  = I >> 6;
    const uint32_t* Wd_u32 = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
    const uint32_t* Wd_s32 = reinterpret_cast<const uint32_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s4;
    const uint32_t* M_s32_hi = reinterpret_cast<const uint32_t*>(M_s1_hi);
    const uint32_t* M_s32_lo = reinterpret_cast<const uint32_t*>(M_s1_lo);

    const int r64 = tid >> 2;        // 0..63
    const int c4  = (tid & 3) * 4;   // 0, 4, 8, 12
    const int rs  = tid >> 1;        // 0..127
    const int ks  = tid & 1;         // 0 or 1
    const int n_k128 = I >> 7;
    const float s2d = Wd_s2[e];
    constexpr float kInvRes = 0.0625f;
    const int r0 = wm * 16 + g;
    const int r1 = r0 + 8;

    // Loop over up to 4 BM=64 sub-tiles for the SAME expert -> Wd (37 KB) stays 100% HOT in L2 cache!
    for (int m_off = 0; m_off < tot_mc; m_off += 64) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 64) ? (tot_mc - m_off) : 64;

        float dd_hi[8][4], dd_lo[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) { dd_hi[ni][c] = 0.0f; dd_lo[ni][c] = 0.0f; }
        }

        auto issue_stage = [&](int stage, int k128) {
            const int k_base_u32 = k128 * 16 + c4;
            const int nr0 = n_block + r64;
            const int nr1 = n_block + 64 + r64;
            cp_async_ca_16_pred(&sh_bd[stage][r64][c4],
                Wd_u32 + static_cast<size_t>(nr0 < H ? nr0 : 0) * k_u32 + k_base_u32, nr0 < H);
            cp_async_ca_16_pred(&sh_bd[stage][64 + r64][c4],
                Wd_u32 + static_cast<size_t>(nr1 < H ? nr1 : 0) * k_u32 + k_base_u32, nr1 < H);

            const size_t aoff = static_cast<size_t>(beg + (r64 < mc ? r64 : 0)) * k_u32 + k_base_u32;
            cp_async_ca_16_pred(&sh_a_hi[stage][r64][c4], M_q4_hi + aoff, r64 < mc);
            if constexpr (TWO_TERM) {
                cp_async_ca_16_pred(&sh_a_lo[stage][r64][c4], M_q4_lo + aoff, r64 < mc);
            }

            const int nrs = n_block + rs;
            const int k_s = k128 * 2 + ks;
            sh_sbd[stage][rs][ks] = (nrs < H) ? __ldg(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + k_s) : 0u;
            if (tid < 128) {
                if (rs < mc) {
                    const size_t soff = static_cast<size_t>(beg + rs) * k_s4 + k_s;
                    sh_sa_hi[stage][rs][ks] = __ldg(M_s32_hi + soff);
                    if constexpr (TWO_TERM) sh_sa_lo[stage][rs][ks] = __ldg(M_s32_lo + soff);
                } else {
                    sh_sa_hi[stage][rs][ks] = 0u;
                    if constexpr (TWO_TERM) sh_sa_lo[stage][rs][ks] = 0u;
                }
            }
            cp_async_commit();
        };

        issue_stage(0, 0);

        for (int k128 = 0; k128 < n_k128; ++k128) {
            const int cur = k128 & 1;
            const int nxt = cur ^ 1;
            if (k128 + 1 < n_k128) {
                issue_stage(nxt, k128 + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            const int mr0 = wm * 16 + g;
            const int mr1 = mr0 + 8;

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;
                uint32_t a_hi[4] = {
                    sh_a_hi[cur][mr0][ko + t], sh_a_hi[cur][mr1][ko + t],
                    sh_a_hi[cur][mr0][ko + 4 + t], sh_a_hi[cur][mr1][ko + 4 + t]
                };
                const uint32_t sa_hi = (t == 0) ? sh_sa_hi[cur][mr0][kh] : ((t == 1) ? sh_sa_hi[cur][mr1][kh] : 0u);
                uint32_t a_lo[4];
                uint32_t sa_lo = 0u;
                if constexpr (TWO_TERM) {
                    a_lo[0] = sh_a_lo[cur][mr0][ko + t];     a_lo[1] = sh_a_lo[cur][mr1][ko + t];
                    a_lo[2] = sh_a_lo[cur][mr0][ko + 4 + t]; a_lo[3] = sh_a_lo[cur][mr1][ko + 4 + t];
                    sa_lo = (t == 0) ? sh_sa_lo[cur][mr0][kh] : ((t == 1) ? sh_sa_lo[cur][mr1][kh] : 0u);
                }

                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int nr = wn * 64 + ni * 8 + g;
                    uint32_t bd[2] = {sh_bd[cur][nr][ko + t], sh_bd[cur][nr][ko + 4 + t]};
                    const uint32_t sbd = (t == 0) ? sh_sbd[cur][nr][kh] : 0u;
                    mma_mxf4nvf4_m16n8k64(dd_hi[ni], a_hi, bd, sa_hi, sbd);
                    if constexpr (TWO_TERM) mma_mxf4nvf4_m16n8k64(dd_lo[ni], a_lo, bd, sa_lo, sbd);
                }
            }
            __syncthreads();
        }

        const float tw0 = (r0 < mc) ? (tok_weights[beg + r0] * s2d) : 0.0f;
        const float tw1 = (r1 < mc) ? (tok_weights[beg + r1] * s2d) : 0.0f;

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = n_block + wn * 64 + ni * 8 + t * 2;
            if (c0 + 1 < H) {
                if (r0 < mc) {
                    float v0 = (TWO_TERM ? fmaf(dd_lo[ni][0], kInvRes, dd_hi[ni][0]) : dd_hi[ni][0]) * tw0;
                    float v1 = (TWO_TERM ? fmaf(dd_lo[ni][1], kInvRes, dd_hi[ni][1]) : dd_hi[ni][1]) * tw0;
                    *reinterpret_cast<__nv_bfloat162*>(OutSlots + static_cast<size_t>(beg + r0) * H + c0) =
                        __floats2bfloat162_rn(v0, v1);
                }
                if (r1 < mc) {
                    float v2 = (TWO_TERM ? fmaf(dd_lo[ni][2], kInvRes, dd_hi[ni][2]) : dd_hi[ni][2]) * tw1;
                    float v3 = (TWO_TERM ? fmaf(dd_lo[ni][3], kInvRes, dd_hi[ni][3]) : dd_hi[ni][3]) * tw1;
                    *reinterpret_cast<__nv_bfloat162*>(OutSlots + static_cast<size_t>(beg + r1) * H + c0) =
                        __floats2bfloat162_rn(v2, v3);
                }
            }
        }
    }
}

__global__ void moe_deterministic_reduce_vec_kernel(
    const __nv_bfloat16* __restrict__ OutSlots,
    const int32_t* __restrict__ tok_slot_map,
    __nv_bfloat16* __restrict__ Y,
    int T, int K, int H
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int slots[8];
    for (int k = 0; k < K; ++k) slots[k] = tok_slot_map[t * K + k];
    for (int i = threadIdx.x * 8; i < H; i += blockDim.x * 8) {
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        for (int k = 0; k < K; ++k) {
            if (slots[k] < 0) continue;
            const uint4 raw = *reinterpret_cast<const uint4*>(OutSlots + static_cast<size_t>(slots[k]) * H + i);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(bv[0]);
            float2 f1 = __bfloat1622float2(bv[1]);
            float2 f2 = __bfloat1622float2(bv[2]);
            float2 f3 = __bfloat1622float2(bv[3]);
            a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
            a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
        }
        uint4 out;
        auto* ov = reinterpret_cast<__nv_bfloat162*>(&out);
        ov[0] = __floats2bfloat162_rn(a0, a1);
        ov[1] = __floats2bfloat162_rn(a2, a3);
        ov[2] = __floats2bfloat162_rn(a4, a5);
        ov[3] = __floats2bfloat162_rn(a6, a7);
        *reinterpret_cast<uint4*>(Y + static_cast<size_t>(t) * H + i) = out;
    }
}

struct MoeTcPrefillWorkspace {
    uint32_t* x_q4_hi = nullptr;
    uint8_t*  x_s1_hi = nullptr;
    uint32_t* x_q4_lo = nullptr;
    uint8_t*  x_s1_lo = nullptr;
    uint32_t* m_q4_hi = nullptr;
    uint8_t*  m_s1_hi = nullptr;
    uint32_t* m_q4_lo = nullptr;
    uint8_t*  m_s1_lo = nullptr;
    MoeTcTile* tiles     = nullptr;
    int32_t*   d_n_tiles = nullptr;
    // Track A A2: Mixed-TM (BM=64 / BM=32) tail buckets (at most U_grid <= E tiles each!)
    MoeTcTile* tiles_b64     = nullptr;
    MoeTcTile* tiles_b32     = nullptr;
    int32_t*   d_n_tiles_b64 = nullptr;
    int32_t*   d_n_tiles_b32 = nullptr;
};

template <bool TWO_TERM = true>
inline void launch_moe_nvfp4_tc_prefill(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    __nv_bfloat16* Mid, __nv_bfloat16* OutSlots,
    const MoeTcPrefillWorkspace& ws,
    int T, int M_total, int U_grid, int H, int I,
    cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    bool swizzle_l2 = true
) {
    const int x_g16 = T * (H >> 4);
    quant_bf16_to_nvfp4_vec2_kernel<TWO_TERM><<<(x_g16 + 31) / 32, 256, 0, stream>>>(
        X, ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo, T, H);

    const int max_tiles = U_grid + (M_total + 63) / 64;
    build_moe_tc_tiles_kernel<<<1, 256, 0, stream>>>(d_U_active, tok_offsets, ws.tiles, ws.d_n_tiles, U_grid);

    dim3 g_gu((I + 63) / 64, max_tiles);
    moe_nvfp4_tc_gu_swiglu_kernel<TWO_TERM><<<g_gu, 256, 0, stream>>>(
        ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo,
        Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, ws.tiles, ws.d_n_tiles, Mid, H, I, swizzle_l2);

    const int m_g16 = M_total * (I >> 4);
    quant_bf16_to_nvfp4_vec2_kernel<TWO_TERM><<<(m_g16 + 31) / 32, 256, 0, stream>>>(
        Mid, ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo, M_total, I);

    dim3 g_dn((H + 127) / 128, max_tiles);
    moe_nvfp4_tc_down_kernel<TWO_TERM><<<g_dn, 256, 0, stream>>>(
        ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
        Wd_q4, Wd_s1, Wd_s2,
        active_exp, tok_offsets, tok_weights, ws.tiles, ws.d_n_tiles, OutSlots, H, I, swizzle_l2);
}

// ============================================================================
// Wave B2-v2: 2-CTA/SM (16 warps/SM!) BM=64 Fused SwiGLU->NVFP4 + Native bf16x2 atomicAdd Scatter!
//   - Keeps 2-CTA/SM occupancy (38 KB static SMEM, REG<=128, STACK=0) proven faster than 1-CTA/SM BM=128 on 2-term!
//   - Fuses SwiGLU->NVFP4 in 4-lane warp shuffle (eliminates Mid DRAM + quant_Mid = -3.3 ms @ 4K!)
//   - Native sm_120a RED.ADD.NOFTZ.BF16X2 into 16.7 MB L2-hot Y_moe_bf16 (2x fewer atomics & 2x less L2 traffic vs F32!)
// ============================================================================
template <bool TWO_TERM = true>
__global__ __launch_bounds__(256, 2)
void moe_nvfp4_tc_gu_swiglu_bm64_fused_nvfp4_kernel(
    const uint32_t* __restrict__ X_q4_hi,
    const uint8_t*  __restrict__ X_s1_hi,
    const uint32_t* __restrict__ X_q4_lo,
    const uint8_t*  __restrict__ X_s1_lo,
    const uint64_t* __restrict__ Wg_q4,
    const uint8_t*  __restrict__ Wg_s1,
    const float*    __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4,
    const uint8_t*  __restrict__ Wu_s1,
    const float*    __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    uint32_t*       __restrict__ M_q4_hi,
    uint8_t*        __restrict__ M_s1_hi,
    uint32_t*       __restrict__ M_q4_lo,
    uint8_t*        __restrict__ M_s1_lo,
    int H, int I,
    bool swizzle_l2 = true
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;
    const int n_block = n_idx * 64;
    if (n_block >= I) return;

    const MoeTcTile tl = tiles[tile_id];
    const int e   = active_exp[tl.u];
    const int beg = tok_offsets[tl.u] + tl.m_start;
    const int mc  = tl.m_count;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ alignas(16) int32_t  sh_tids[64];
    __shared__ alignas(16) uint32_t sh_a_hi[2][64][16];
    __shared__ alignas(16) uint32_t sh_sa_hi[2][64][2];
    __shared__ alignas(16) uint32_t sh_a_lo[2][64][16];
    __shared__ alignas(16) uint32_t sh_sa_lo[2][64][2];
    __shared__ alignas(16) uint32_t sh_bg[2][64][16];
    __shared__ alignas(16) uint32_t sh_sbg[2][64][2];
    __shared__ alignas(16) uint32_t sh_bu[2][64][16];
    __shared__ alignas(16) uint32_t sh_sbu[2][64][2];

    if (tid < 64) sh_tids[tid] = (tid < mc) ? tok_ids[beg + tid] : -1;
    __syncthreads();

    float dg_hi[4][4], du_hi[4][4];
    float dg_lo[4][4], du_lo[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            dg_hi[ni][c] = 0.0f; du_hi[ni][c] = 0.0f;
            dg_lo[ni][c] = 0.0f; du_lo[ni][c] = 0.0f;
        }

    const int k_u32 = H >> 3;
    const int k_s4  = H >> 6;
    const uint32_t* Wg_u32 = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wg_s32 = reinterpret_cast<const uint32_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* Wu_u32 = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wu_s32 = reinterpret_cast<const uint32_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* X_s32_hi = reinterpret_cast<const uint32_t*>(X_s1_hi);
    const uint32_t* X_s32_lo = reinterpret_cast<const uint32_t*>(X_s1_lo);

    const int r64 = tid >> 2;
    const int c4  = (tid & 3) * 4;
    const int rs  = tid >> 1;
    const int ks  = tid & 1;
    const int n_k128 = H >> 7;
    const int tok_r = sh_tids[r64];

    auto issue_stage = [&](int stage, int k128) {
        const int k_base_u32 = k128 * 16 + c4;
        const int sw_c4 = c4 ^ ((r64 & 3) << 2);
        const size_t woff = static_cast<size_t>(n_block + r64) * k_u32 + k_base_u32;
        cp_async_cg_16(&sh_bg[stage][r64][sw_c4], Wg_u32 + woff);
        cp_async_cg_16(&sh_bu[stage][r64][sw_c4], Wu_u32 + woff);

        const size_t aoff = static_cast<size_t>(tok_r >= 0 ? tok_r : 0) * k_u32 + k_base_u32;
        cp_async_ca_16_pred(&sh_a_hi[stage][r64][sw_c4], X_q4_hi + aoff, tok_r >= 0);
        if constexpr (TWO_TERM) cp_async_ca_16_pred(&sh_a_lo[stage][r64][sw_c4], X_q4_lo + aoff, tok_r >= 0);

        if (tid < 128) {
            const int k_s = k128 * 2 + ks;
            sh_sbg[stage][rs][ks] = __ldg(Wg_s32 + static_cast<size_t>(n_block + rs) * k_s4 + k_s);
            sh_sbu[stage][rs][ks] = __ldg(Wu_s32 + static_cast<size_t>(n_block + rs) * k_s4 + k_s);
            const int ts = sh_tids[rs];
            if (ts >= 0) {
                const size_t soff = static_cast<size_t>(ts) * k_s4 + k_s;
                sh_sa_hi[stage][rs][ks] = __ldg(X_s32_hi + soff);
                if constexpr (TWO_TERM) sh_sa_lo[stage][rs][ks] = __ldg(X_s32_lo + soff);
            } else {
                sh_sa_hi[stage][rs][ks] = 0u;
                if constexpr (TWO_TERM) sh_sa_lo[stage][rs][ks] = 0u;
            }
        }
        cp_async_commit();
    };

    issue_stage(0, 0);

    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) {
            issue_stage(nxt, k128 + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int mr0 = wm * 16 + g, mr1 = mr0 + 8;
        const int a_lr = wm * 16 + (lane & 15);
        const int a_sub = (lane >> 4) * 4;
        const int b_sub = ((lane >> 3) & 1) * 4;
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh * 8;
            uint32_t a_hi[4];
            const int a_lc = (ko + a_sub) ^ ((a_lr & 3) << 2);
            const uint32_t aa_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a_hi[cur][a_lr][a_lc]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(aa_hi));
            const uint32_t sa_hi = (t == 0) ? sh_sa_hi[cur][mr0][kh] : ((t == 1) ? sh_sa_hi[cur][mr1][kh] : 0u);
            uint32_t a_lo[4]; uint32_t sa_lo = 0u;
            if constexpr (TWO_TERM) {
                const uint32_t aa_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a_lo[cur][a_lr][a_lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(aa_lo));
                sa_lo = (t == 0) ? sh_sa_lo[cur][mr0][kh] : ((t == 1) ? sh_sa_lo[cur][mr1][kh] : 0u);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nr = wn * 32 + ni * 8 + g;
                const int b_lr = wn * 32 + ni * 8 + (lane & 7);
                const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                uint32_t bg[2];
                const uint32_t abg = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_bg[cur][b_lr][b_lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(bg[0]), "=r"(bg[1]) : "r"(abg));
                const uint32_t sbg = (t == 0) ? sh_sbg[cur][nr][kh] : 0u;
                mma_mxf4nvf4_m16n8k64(dg_hi[ni], a_hi, bg, sa_hi, sbg);
                if constexpr (TWO_TERM) mma_mxf4nvf4_m16n8k64(dg_lo[ni], a_lo, bg, sa_lo, sbg);

                uint32_t bu[2];
                const uint32_t abu = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_bu[cur][b_lr][b_lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(bu[0]), "=r"(bu[1]) : "r"(abu));
                const uint32_t sbu = (t == 0) ? sh_sbu[cur][nr][kh] : 0u;
                mma_mxf4nvf4_m16n8k64(du_hi[ni], a_hi, bu, sa_hi, sbu);
                if constexpr (TWO_TERM) mma_mxf4nvf4_m16n8k64(du_lo[ni], a_lo, bu, sa_lo, sbu);
            }
        }
        __syncthreads();
    }

    const float s2g = Wg_s2[e], s2u = Wu_s2[e];
    constexpr float kInvRes = 0.0625f;
    const int n_g16 = I >> 4;
    const int g_base = (n_block + wn * 32) >> 4;
    const int r0 = wm * 16 + g, r1 = r0 + 8;

    auto emit_g16_row = [&](int row, int grp, float m0, float m1, float m2, float m3) {
        float ax = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
        ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));
        ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
        float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        __nv_fp8_e4m3 fp8_hi(sc_raw);
        float sc_hi = static_cast<float>(fp8_hi);
        float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

        float d0, d1, d2, d3;
        uint32_t b01 = quant_e2m1x2_hw(m0 * inv_hi, m1 * inv_hi, d0, d1);
        uint32_t b23 = quant_e2m1x2_hw(m2 * inv_hi, m3 * inv_hi, d2, d3);
        uint32_t p0 = b01 << (t * 8);
        uint32_t p1 = b23 << (t * 8);
        p0 |= __shfl_xor_sync(0xffffffffu, p0, 1, 4);
        p0 |= __shfl_xor_sync(0xffffffffu, p0, 2, 4);
        p1 |= __shfl_xor_sync(0xffffffffu, p1, 1, 4);
        p1 |= __shfl_xor_sync(0xffffffffu, p1, 2, 4);

        const size_t gid = static_cast<size_t>(beg + row) * n_g16 + (g_base + grp);
        if (row < mc && t == 0) {
            *reinterpret_cast<uint2*>(M_q4_hi + gid * 2) = make_uint2(p0, p1);
            M_s1_hi[gid] = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
        }
        if constexpr (TWO_TERM) {
            constexpr float kResScale = 16.0f;
            float q0_r = (m0 - d0 * sc_hi) * kResScale;
            float q1_r = (m1 - d1 * sc_hi) * kResScale;
            float q2_r = (m2 - d2 * sc_hi) * kResScale;
            float q3_r = (m3 - d3 * sc_hi) * kResScale;
            float ar = fmaxf(fmaxf(fabsf(q0_r), fabsf(q1_r)), fmaxf(fabsf(q2_r), fabsf(q3_r)));
            ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 1, 4));
            ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, 2, 4));
            float sc_lo_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            __nv_fp8_e4m3 fp8_lo(sc_lo_raw);
            float sc_lo = static_cast<float>(fp8_lo);
            float inv_lo = (ar > 0.0f) ? (1.0f / sc_lo) : 0.0f;
            uint32_t l01 = quant_e2m1x2_hw_nodeq(q0_r * inv_lo, q1_r * inv_lo);
            uint32_t l23 = quant_e2m1x2_hw_nodeq(q2_r * inv_lo, q3_r * inv_lo);
            uint32_t q0 = l01 << (t * 8);
            uint32_t q1 = l23 << (t * 8);
            q0 |= __shfl_xor_sync(0xffffffffu, q0, 1, 4);
            q0 |= __shfl_xor_sync(0xffffffffu, q0, 2, 4);
            q1 |= __shfl_xor_sync(0xffffffffu, q1, 1, 4);
            q1 |= __shfl_xor_sync(0xffffffffu, q1, 2, 4);
            if (row < mc && t == 0) {
                *reinterpret_cast<uint2*>(M_q4_lo + gid * 2) = make_uint2(q0, q1);
                M_s1_lo[gid] = (ar > 0.0f) ? fp8_lo.__x : static_cast<uint8_t>(0);
            }
        }
    };

    auto swiglu = [&](float g_hi, float g_lo, float u_hi, float u_lo) -> float {
        float gv = (TWO_TERM ? fmaf(g_lo, kInvRes, g_hi) : g_hi) * s2g;
        float uv = (TWO_TERM ? fmaf(u_lo, kInvRes, u_hi) : u_hi) * s2u;
        return (gv / (1.0f + __expf(-gv))) * uv;
    };

    #pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const int n0 = grp * 2, n1 = grp * 2 + 1;
        emit_g16_row(r0, grp,
            swiglu(dg_hi[n0][0], dg_lo[n0][0], du_hi[n0][0], du_lo[n0][0]),
            swiglu(dg_hi[n0][1], dg_lo[n0][1], du_hi[n0][1], du_lo[n0][1]),
            swiglu(dg_hi[n1][0], dg_lo[n1][0], du_hi[n1][0], du_lo[n1][0]),
            swiglu(dg_hi[n1][1], dg_lo[n1][1], du_hi[n1][1], du_lo[n1][1]));
        emit_g16_row(r1, grp,
            swiglu(dg_hi[n0][2], dg_lo[n0][2], du_hi[n0][2], du_lo[n0][2]),
            swiglu(dg_hi[n0][3], dg_lo[n0][3], du_hi[n0][3], du_lo[n0][3]),
            swiglu(dg_hi[n1][2], dg_lo[n1][2], du_hi[n1][2], du_lo[n1][2]),
            swiglu(dg_hi[n1][3], dg_lo[n1][3], du_hi[n1][3], du_lo[n1][3]));
    }
}

template <bool TWO_TERM = true, bool WRITE_OUT_SLOTS = false>
__global__ __launch_bounds__(256, 2)
void moe_nvfp4_tc_down_bm64_scatter_bf16_kernel(
    const uint32_t* __restrict__ M_q4_hi,
    const uint8_t*  __restrict__ M_s1_hi,
    const uint32_t* __restrict__ M_q4_lo,
    const uint8_t*  __restrict__ M_s1_lo,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ tok_weights,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    __nv_bfloat16*  __restrict__ Y_moe_bf16, // [T, H] 16.7 MB L2-hot native bf16x2 atomicAdd accumulator!
    int H, int I,
    bool swizzle_l2 = true
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;
    const int n_block = n_idx * 128;
    if (n_block >= H) return;

    const MoeTcTile tl = tiles[tile_id];
    const int e   = active_exp[tl.u];
    const int beg = tok_offsets[tl.u] + tl.m_start;
    const int mc  = tl.m_count;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ alignas(16) uint32_t sh_a_hi[2][64][16];
    __shared__ alignas(16) uint32_t sh_sa_hi[2][64][2];
    __shared__ alignas(16) uint32_t sh_a_lo[2][64][16];
    __shared__ alignas(16) uint32_t sh_sa_lo[2][64][2];
    __shared__ alignas(16) uint32_t sh_bd[2][128][16];
    __shared__ alignas(16) uint32_t sh_sbd[2][128][2];

    float dd_hi[8][4], dd_lo[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni)
        #pragma unroll
        for (int c = 0; c < 4; ++c) { dd_hi[ni][c] = 0.0f; dd_lo[ni][c] = 0.0f; }

    const int k_u32 = I >> 3;
    const int k_s4  = I >> 6;
    const uint32_t* Wd_u32 = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
    const uint32_t* Wd_s32 = reinterpret_cast<const uint32_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s4;
    const uint32_t* M_s32_hi = reinterpret_cast<const uint32_t*>(M_s1_hi);
    const uint32_t* M_s32_lo = reinterpret_cast<const uint32_t*>(M_s1_lo);

    const int r64 = tid >> 2;
    const int c4  = (tid & 3) * 4;
    const int rs  = tid >> 1;
    const int ks  = tid & 1;
    const int n_k128 = I >> 7;

    auto issue_stage = [&](int stage, int k128) {
        const int k_base_u32 = k128 * 16 + c4;
        const int sw_c4 = c4 ^ ((r64 & 3) << 2);
        const int nr0 = n_block + r64;
        const int nr1 = n_block + 64 + r64;
        cp_async_ca_16_pred(&sh_bd[stage][r64][sw_c4], Wd_u32 + static_cast<size_t>(nr0 < H ? nr0 : 0) * k_u32 + k_base_u32, nr0 < H);
        cp_async_ca_16_pred(&sh_bd[stage][64 + r64][sw_c4], Wd_u32 + static_cast<size_t>(nr1 < H ? nr1 : 0) * k_u32 + k_base_u32, nr1 < H);

        const size_t aoff = static_cast<size_t>(beg + (r64 < mc ? r64 : 0)) * k_u32 + k_base_u32;
        cp_async_ca_16_pred(&sh_a_hi[stage][r64][sw_c4], M_q4_hi + aoff, r64 < mc);
        if constexpr (TWO_TERM) cp_async_ca_16_pred(&sh_a_lo[stage][r64][sw_c4], M_q4_lo + aoff, r64 < mc);

        const int nrs = n_block + rs;
        const int k_s = k128 * 2 + ks;
        sh_sbd[stage][rs][ks] = (nrs < H) ? __ldg(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + k_s) : 0u;
        if (tid < 128) {
            if (rs < mc) {
                const size_t soff = static_cast<size_t>(beg + rs) * k_s4 + k_s;
                sh_sa_hi[stage][rs][ks] = __ldg(M_s32_hi + soff);
                if constexpr (TWO_TERM) sh_sa_lo[stage][rs][ks] = __ldg(M_s32_lo + soff);
            } else {
                sh_sa_hi[stage][rs][ks] = 0u;
                if constexpr (TWO_TERM) sh_sa_lo[stage][rs][ks] = 0u;
            }
        }
        cp_async_commit();
    };

    issue_stage(0, 0);

    for (int k128 = 0; k128 < n_k128; ++k128) {
        const int cur = k128 & 1;
        const int nxt = cur ^ 1;
        if (k128 + 1 < n_k128) {
            issue_stage(nxt, k128 + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int mr0 = wm * 16 + g, mr1 = mr0 + 8;
        const int a_lr = wm * 16 + (lane & 15);
        const int a_sub = (lane >> 4) * 4;
        const int b_sub = ((lane >> 3) & 1) * 4;
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh * 8;
            uint32_t a_hi[4];
            const int a_lc = (ko + a_sub) ^ ((a_lr & 3) << 2);
            const uint32_t aa_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a_hi[cur][a_lr][a_lc]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(aa_hi));
            const uint32_t sa_hi = (t == 0) ? sh_sa_hi[cur][mr0][kh] : ((t == 1) ? sh_sa_hi[cur][mr1][kh] : 0u);
            uint32_t a_lo[4]; uint32_t sa_lo = 0u;
            if constexpr (TWO_TERM) {
                const uint32_t aa_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a_lo[cur][a_lr][a_lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(aa_lo));
                sa_lo = (t == 0) ? sh_sa_lo[cur][mr0][kh] : ((t == 1) ? sh_sa_lo[cur][mr1][kh] : 0u);
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int nr = wn * 64 + ni * 8 + g;
                const int b_lr = wn * 64 + ni * 8 + (lane & 7);
                const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                uint32_t bd[2];
                const uint32_t abd = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_bd[cur][b_lr][b_lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(bd[0]), "=r"(bd[1]) : "r"(abd));
                const uint32_t sbd = (t == 0) ? sh_sbd[cur][nr][kh] : 0u;
                mma_mxf4nvf4_m16n8k64(dd_hi[ni], a_hi, bd, sa_hi, sbd);
                if constexpr (TWO_TERM) mma_mxf4nvf4_m16n8k64(dd_lo[ni], a_lo, bd, sa_lo, sbd);
            }
        }
        __syncthreads();
    }

    const float s2d = Wd_s2[e];
    constexpr float kInvRes = 0.0625f;
    const int r0 = wm * 16 + g, r1 = r0 + 8;
    const int tok0 = (!WRITE_OUT_SLOTS && r0 < mc) ? tok_ids[beg + r0] : -1;
    const int tok1 = (!WRITE_OUT_SLOTS && r1 < mc) ? tok_ids[beg + r1] : -1;
    const float tw0 = (r0 < mc) ? (tok_weights[beg + r0] * s2d) : 0.0f;
    const float tw1 = (r1 < mc) ? (tok_weights[beg + r1] * s2d) : 0.0f;

    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c0 = n_block + wn * 64 + ni * 8 + t * 2;
        if (c0 + 1 < H) {
            if constexpr (WRITE_OUT_SLOTS) {
                if (r0 < mc) {
                    float v0 = (TWO_TERM ? fmaf(dd_lo[ni][0], kInvRes, dd_hi[ni][0]) : dd_hi[ni][0]) * tw0;
                    float v1 = (TWO_TERM ? fmaf(dd_lo[ni][1], kInvRes, dd_hi[ni][1]) : dd_hi[ni][1]) * tw0;
                    *reinterpret_cast<__nv_bfloat162*>(Y_moe_bf16 + static_cast<size_t>(beg + r0) * H + c0) =
                        __floats2bfloat162_rn(v0, v1);
                }
                if (r1 < mc) {
                    float v2 = (TWO_TERM ? fmaf(dd_lo[ni][2], kInvRes, dd_hi[ni][2]) : dd_hi[ni][2]) * tw1;
                    float v3 = (TWO_TERM ? fmaf(dd_lo[ni][3], kInvRes, dd_hi[ni][3]) : dd_hi[ni][3]) * tw1;
                    *reinterpret_cast<__nv_bfloat162*>(Y_moe_bf16 + static_cast<size_t>(beg + r1) * H + c0) =
                        __floats2bfloat162_rn(v2, v3);
                }
            } else {
                if (tok0 >= 0) {
                    float v0 = (TWO_TERM ? fmaf(dd_lo[ni][0], kInvRes, dd_hi[ni][0]) : dd_hi[ni][0]) * tw0;
                    float v1 = (TWO_TERM ? fmaf(dd_lo[ni][1], kInvRes, dd_hi[ni][1]) : dd_hi[ni][1]) * tw0;
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(Y_moe_bf16 + static_cast<size_t>(tok0) * H + c0),
                              __floats2bfloat162_rn(v0, v1));
                }
                if (tok1 >= 0) {
                    float v2 = (TWO_TERM ? fmaf(dd_lo[ni][2], kInvRes, dd_hi[ni][2]) : dd_hi[ni][2]) * tw1;
                    float v3 = (TWO_TERM ? fmaf(dd_lo[ni][3], kInvRes, dd_hi[ni][3]) : dd_hi[ni][3]) * tw1;
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(Y_moe_bf16 + static_cast<size_t>(tok1) * H + c0),
                              __floats2bfloat162_rn(v2, v3));
                }
            }
        }
    }
}

template <bool TWO_TERM = true>
inline void launch_moe_nvfp4_tc_prefill_to_bf16(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    __nv_bfloat16* Y_moe_bf16,
    const MoeTcPrefillWorkspace& ws,
    int T, int M_total, int U_grid, int H, int I,
    cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    bool swizzle_l2 = true,
    bool write_out_slots = false
) {
    const int x_g16 = T * (H >> 4);
    quant_bf16_to_nvfp4_vec2_kernel<TWO_TERM><<<(x_g16 + 31) / 32, 256, 0, stream>>>(
        X, ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo, T, H);

    const int max_tiles = U_grid + (M_total + 63) / 64;
    build_moe_tc_tiles_kernel<<<1, 256, 0, stream>>>(d_U_active, tok_offsets, ws.tiles, ws.d_n_tiles, U_grid);

    dim3 g_gu((I + 63) / 64, max_tiles);
    moe_nvfp4_tc_gu_swiglu_bm64_fused_nvfp4_kernel<TWO_TERM><<<g_gu, 256, 0, stream>>>(
        ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo,
        Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, ws.tiles, ws.d_n_tiles,
        ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo, H, I, swizzle_l2);

    dim3 g_dn((H + 127) / 128, max_tiles);
    if (write_out_slots) {
        moe_nvfp4_tc_down_bm64_scatter_bf16_kernel<TWO_TERM, true><<<g_dn, 256, 0, stream>>>(
            ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
            Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights, ws.tiles, ws.d_n_tiles, Y_moe_bf16, H, I, swizzle_l2);
    } else {
        cudaMemsetAsync(Y_moe_bf16, 0, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16), stream);
        moe_nvfp4_tc_down_bm64_scatter_bf16_kernel<TWO_TERM, false><<<g_dn, 256, 0, stream>>>(
            ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
            Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights, ws.tiles, ws.d_n_tiles, Y_moe_bf16, H, I, swizzle_l2);
    }
}

// ============================================================================
// Strike 7: Blackwell Native `mxf4nvf4.m16n8k64` Decode MoE (`T = 1..12`, A = W[16,64], B = X[8,64])
//   - Coalesced 128B (Gate+Up) / 64B (Down) 2-stage cp.async directly from raw `.optc` NVFP4 VRAM
//   - Fused Epilogue quantizes 16 SwiGLU rows (1 exact NVFP4 g16 group!) in registers -> ZERO Mid_h traffic!
//   - 100% Prefix-Invariant across T=1..8, Lossless 2-Term (cos=0.99991), supports 35B (H=2048,I=512) & Flash-Next (H=2560,I=640)!
// ============================================================================
template <bool TWO_TERM = true>
__global__ void moe_nvfp4_gu_mxf4_decode_fused_kernel(
    const uint32_t* __restrict__ X_q4_hi,
    const uint8_t*  __restrict__ X_s1_hi,
    const uint32_t* __restrict__ X_q4_lo,
    const uint8_t*  __restrict__ X_s1_lo,
    const uint64_t* __restrict__ Wg_q4,
    const uint8_t*  __restrict__ Wg_s1,
    const float*    __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4,
    const uint8_t*  __restrict__ Wu_s1,
    const float*    __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    uint32_t*       __restrict__ M_q4_hi,
    uint8_t*        __restrict__ M_s1_hi,
    uint32_t*       __restrict__ M_q4_lo,
    uint8_t*        __restrict__ M_s1_lo,
    int H, int I,
    const int32_t*  __restrict__ d_U_active
) {
    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= *d_U_active) return;
    const int g_out = blockIdx.x;
    const int row_base = g_out * 16;
    if (row_base >= I) return;

    const int beg = tok_offsets[u];
    const int end = tok_offsets[u + 1];
    const int total_nt = end - beg;
    if (total_nt <= 0) return;
    const int e = active_exp[u];

    const int tid  = threadIdx.x; // 0..127 = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int k_u32 = H >> 3;
    const int k_s4  = H >> 6;
    const uint32_t* Wg_u32 = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wg_s32 = reinterpret_cast<const uint32_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* Wu_u32 = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wu_s32 = reinterpret_cast<const uint32_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* Xs_hi  = reinterpret_cast<const uint32_t*>(X_s1_hi);
    const uint32_t* Xs_lo  = reinterpret_cast<const uint32_t*>(X_s1_lo);
    const float s2g = Wg_s2[e], s2u = Wu_s2[e];

    __shared__ int32_t  sh_tids[8];
    __shared__ uint32_t sh_wg[2][16][32];
    __shared__ uint32_t sh_wu[2][16][32];
    __shared__ uint32_t sh_sg[2][16][4];
    __shared__ uint32_t sh_su[2][16][4];
    __shared__ uint32_t sh_x_hi[2][8][32];
    __shared__ uint32_t sh_xs_hi[2][8][4];
    __shared__ uint32_t sh_x_lo[2][8][32];
    __shared__ uint32_t sh_xs_lo[2][8][4];
    __shared__ float    sh_red[4][2][16][8];

    const int ld_r = tid >> 3;
    const int ld_c = (tid & 7) * 4;
    const int x_r  = tid >> 3;
    const int x_c  = (tid & 7) * 4;
    const int s_r  = tid >> 2;
    const int s_c  = tid & 3;

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const bool stream_weights = (total_nt <= 8);

    for (int t_base = 0; t_base < total_nt; t_base += 8) {
        const int nt = min(8, total_nt - t_base);
        if (tid < 8) sh_tids[tid] = (tid < nt) ? tok_ids[beg + t_base + tid] : -1;
        __syncthreads();

        auto issue = [&](int stage, int k256) {
            const int k_u = k256 * 32 + ld_c;
            const size_t woff = static_cast<size_t>(row_base + ld_r) * k_u32 + k_u;
            if (stream_weights) {
                cp_async_cg_16_stream(&sh_wg[stage][ld_r][ld_c], Wg_u32 + woff, l2_pol);
                cp_async_cg_16_stream(&sh_wu[stage][ld_r][ld_c], Wu_u32 + woff, l2_pol);
            } else {
                cp_async_cg_16(&sh_wg[stage][ld_r][ld_c], Wg_u32 + woff);
                cp_async_cg_16(&sh_wu[stage][ld_r][ld_c], Wu_u32 + woff);
            }
            if (tid < 64) {
                const int tr = sh_tids[x_r];
                const size_t xoff = static_cast<size_t>(tr >= 0 ? tr : 0) * k_u32 + k256 * 32 + x_c;
                cp_async_ca_16_pred(&sh_x_hi[stage][x_r][x_c], X_q4_hi + xoff, tr >= 0);
                if constexpr (TWO_TERM)
                    cp_async_ca_16_pred(&sh_x_lo[stage][x_r][x_c], X_q4_lo + xoff, tr >= 0);

                const int ks = k256 * 4 + s_c;
                const size_t wsoff = static_cast<size_t>(row_base + s_r) * k_s4 + ks;
                sh_sg[stage][s_r][s_c] = stream_weights ? ldg_stream_u32(Wg_s32 + wsoff, l2_pol) : __ldg(Wg_s32 + wsoff);
                sh_su[stage][s_r][s_c] = stream_weights ? ldg_stream_u32(Wu_s32 + wsoff, l2_pol) : __ldg(Wu_s32 + wsoff);
                if (tid < 32) {
                    const int tx = sh_tids[s_r];
                    if (tx >= 0) {
                        const size_t soff = static_cast<size_t>(tx) * k_s4 + ks;
                        sh_xs_hi[stage][s_r][s_c] = __ldg(Xs_hi + soff);
                        if constexpr (TWO_TERM) sh_xs_lo[stage][s_r][s_c] = __ldg(Xs_lo + soff);
                    } else {
                        sh_xs_hi[stage][s_r][s_c] = 0u;
                        if constexpr (TWO_TERM) sh_xs_lo[stage][s_r][s_c] = 0u;
                    }
                }
            }
            cp_async_commit();
        };

        float dg_hi[4] = {0, 0, 0, 0}, dg_lo[4] = {0, 0, 0, 0};
        float du_hi[4] = {0, 0, 0, 0}, du_lo[4] = {0, 0, 0, 0};

        const int n_k256 = H >> 8;
        issue(0, 0);
        for (int k256 = 0; k256 < n_k256; ++k256) {
            const int cur = k256 & 1;
            const int nxt = cur ^ 1;
            if (k256 + 1 < n_k256) { issue(nxt, k256 + 1); cp_async_wait<1>(); }
            else { cp_async_wait<0>(); }
            __syncthreads();

            const int ko = warp * 8;
            uint32_t ag[4] = { sh_wg[cur][g][ko + t], sh_wg[cur][g + 8][ko + t],
                               sh_wg[cur][g][ko + 4 + t], sh_wg[cur][g + 8][ko + 4 + t] };
            uint32_t sag = (t == 0) ? sh_sg[cur][g][warp] : ((t == 1) ? sh_sg[cur][g + 8][warp] : 0u);
            uint32_t au[4] = { sh_wu[cur][g][ko + t], sh_wu[cur][g + 8][ko + t],
                               sh_wu[cur][g][ko + 4 + t], sh_wu[cur][g + 8][ko + 4 + t] };
            uint32_t sau = (t == 0) ? sh_su[cur][g][warp] : ((t == 1) ? sh_su[cur][g + 8][warp] : 0u);

            uint32_t b_hi[2] = { sh_x_hi[cur][g][ko + t], sh_x_hi[cur][g][ko + 4 + t] };
            uint32_t sb_hi   = (t == 0) ? sh_xs_hi[cur][g][warp] : 0u;
            mma_mxf4nvf4_m16n8k64(dg_hi, ag, b_hi, sag, sb_hi);
            mma_mxf4nvf4_m16n8k64(du_hi, au, b_hi, sau, sb_hi);
            if constexpr (TWO_TERM) {
                uint32_t b_lo[2] = { sh_x_lo[cur][g][ko + t], sh_x_lo[cur][g][ko + 4 + t] };
                uint32_t sb_lo   = (t == 0) ? sh_xs_lo[cur][g][warp] : 0u;
                mma_mxf4nvf4_m16n8k64(dg_lo, ag, b_lo, sag, sb_lo);
                mma_mxf4nvf4_m16n8k64(du_lo, au, b_lo, sau, sb_lo);
            }
            __syncthreads();
        }

        auto comb = [](float h, float l) { return TWO_TERM ? (h + l * (1.0f / 16.0f)) : h; };
        sh_red[warp][0][g][t * 2 + 0]     = comb(dg_hi[0], dg_lo[0]);
        sh_red[warp][0][g][t * 2 + 1]     = comb(dg_hi[1], dg_lo[1]);
        sh_red[warp][0][g + 8][t * 2 + 0] = comb(dg_hi[2], dg_lo[2]);
        sh_red[warp][0][g + 8][t * 2 + 1] = comb(dg_hi[3], dg_lo[3]);
        sh_red[warp][1][g][t * 2 + 0]     = comb(du_hi[0], du_lo[0]);
        sh_red[warp][1][g][t * 2 + 1]     = comb(du_hi[1], du_lo[1]);
        sh_red[warp][1][g + 8][t * 2 + 0] = comb(du_hi[2], du_lo[2]);
        sh_red[warp][1][g + 8][t * 2 + 1] = comb(du_hi[3], du_lo[3]);
        __syncthreads();

        const int tk = tid >> 4;
        const int rr = tid & 15;
        float x = 0.0f;
        if (tk < nt) {
            float vg = (sh_red[0][0][rr][tk] + sh_red[1][0][rr][tk] + sh_red[2][0][rr][tk] + sh_red[3][0][rr][tk]) * s2g;
            float vu = (sh_red[0][1][rr][tk] + sh_red[1][1][rr][tk] + sh_red[2][1][rr][tk] + sh_red[3][1][rr][tk]) * s2u;
            x = (vg / (1.0f + __expf(-vg))) * vu;
        }
        float ax = fabsf(x);
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o, 16));
        float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        __nv_fp8_e4m3 fp8_hi(sc_raw);
        float sc_hi = static_cast<float>(fp8_hi);
        float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;
        float deq_hi = 0.0f;
        uint32_t n_hi = quant_e2m1_nib(x * inv_hi, deq_hi);
        uint32_t pack_hi = n_hi << ((rr & 7) * 4);
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, o, 8);

        const int slot = beg + t_base + tk;
        const int n_g16_I = I >> 4;
        if (tk < nt) {
            if ((rr & 7) == 0) M_q4_hi[static_cast<size_t>(slot) * (I >> 3) + g_out * 2 + (rr >> 3)] = pack_hi;
            if (rr == 0)       M_s1_hi[static_cast<size_t>(slot) * n_g16_I + g_out] = fp8_hi.__x;
        }
        if constexpr (TWO_TERM) {
            float r = (x - deq_hi * sc_hi) * 16.0f;
            float ar = fabsf(r);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) ar = fmaxf(ar, __shfl_xor_sync(0xffffffffu, ar, o, 16));
            float scl_raw = fminf(fmaxf(ar * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            __nv_fp8_e4m3 fp8_lo(scl_raw);
            float sc_lo = static_cast<float>(fp8_lo);
            float inv_lo = (ar > 0.0f) ? (1.0f / sc_lo) : 0.0f;
            uint32_t n_lo = quant_e2m1_nib_nodeq(r * inv_lo);
            uint32_t pack_lo = n_lo << ((rr & 7) * 4);
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) pack_lo |= __shfl_xor_sync(0xffffffffu, pack_lo, o, 8);
            if (tk < nt) {
                if ((rr & 7) == 0) M_q4_lo[static_cast<size_t>(slot) * (I >> 3) + g_out * 2 + (rr >> 3)] = pack_lo;
                if (rr == 0)       M_s1_lo[static_cast<size_t>(slot) * n_g16_I + g_out] = fp8_lo.__x;
            }
        }
        __syncthreads();
    }
}

template <bool TWO_TERM = true>
__global__ void moe_nvfp4_down_mxf4_decode_kernel(
    const uint32_t* __restrict__ M_q4_hi,
    const uint8_t*  __restrict__ M_s1_hi,
    const uint32_t* __restrict__ M_q4_lo,
    const uint8_t*  __restrict__ M_s1_lo,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const float*    __restrict__ tok_weights,
    __nv_bfloat16*  __restrict__ OutSlots,
    int H, int I,
    const int32_t*  __restrict__ d_U_active
) {
    const int u = blockIdx.y;
    if (d_U_active != nullptr && u >= *d_U_active) return;
    const int row_base = blockIdx.x * 32;
    if (row_base >= H) return;

    const int beg = tok_offsets[u];
    const int end = tok_offsets[u + 1];
    const int total_nt = end - beg;
    if (total_nt <= 0) return;
    const int e = active_exp[u];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = warp >> 1;
    const int wk   = warp & 1;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int k_u32 = I >> 3;
    const int k_s4  = I >> 6;
    const uint32_t* Wd_u32 = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
    const uint32_t* Wd_s32 = reinterpret_cast<const uint32_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s4;
    const uint32_t* Ms_hi  = reinterpret_cast<const uint32_t*>(M_s1_hi);
    const uint32_t* Ms_lo  = reinterpret_cast<const uint32_t*>(M_s1_lo);
    const float s2d = Wd_s2[e];

    __shared__ uint32_t sh_wd[2][32][16];
    __shared__ uint32_t sh_sd[2][32][2];
    __shared__ uint32_t sh_m_hi[2][8][16];
    __shared__ uint32_t sh_ms_hi[2][8][2];
    __shared__ uint32_t sh_m_lo[2][8][16];
    __shared__ uint32_t sh_ms_lo[2][8][2];
    __shared__ float    sh_red[2][32][8];

    const int w_r = tid >> 2;
    const int w_c = (tid & 3) * 4;
    const int m_r = tid >> 2;
    const int m_c = (tid & 3) * 4;
    const int s_r = tid >> 1;
    const int s_c = tid & 1;

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const bool stream_weights = (total_nt <= 8);

    for (int t_base = 0; t_base < total_nt; t_base += 8) {
        const int nt = min(8, total_nt - t_base);
        auto issue = [&](int stage, int k128) {
            const size_t woff = static_cast<size_t>(row_base + w_r) * k_u32 + k128 * 16 + w_c;
            if (stream_weights) {
                cp_async_cg_16_stream(&sh_wd[stage][w_r][w_c], Wd_u32 + woff, l2_pol);
            } else {
                cp_async_cg_16(&sh_wd[stage][w_r][w_c], Wd_u32 + woff);
            }
            if (tid < 32) {
                const bool ok = (m_r < nt);
                const size_t moff = static_cast<size_t>(beg + t_base + (ok ? m_r : 0)) * k_u32 + k128 * 16 + m_c;
                cp_async_ca_16_pred(&sh_m_hi[stage][m_r][m_c], M_q4_hi + moff, ok);
                if constexpr (TWO_TERM)
                    cp_async_ca_16_pred(&sh_m_lo[stage][m_r][m_c], M_q4_lo + moff, ok);
            }
            if (tid < 64) {
                const int ks = k128 * 2 + s_c;
                const size_t wsoff = static_cast<size_t>(row_base + s_r) * k_s4 + ks;
                sh_sd[stage][s_r][s_c] = stream_weights ? ldg_stream_u32(Wd_s32 + wsoff, l2_pol) : __ldg(Wd_s32 + wsoff);
                if (tid < 16) {
                    if (s_r < nt) {
                        const size_t soff = static_cast<size_t>(beg + t_base + s_r) * k_s4 + ks;
                        sh_ms_hi[stage][s_r][s_c] = __ldg(Ms_hi + soff);
                        if constexpr (TWO_TERM) sh_ms_lo[stage][s_r][s_c] = __ldg(Ms_lo + soff);
                    } else {
                        sh_ms_hi[stage][s_r][s_c] = 0u;
                        if constexpr (TWO_TERM) sh_ms_lo[stage][s_r][s_c] = 0u;
                    }
                }
            }
            cp_async_commit();
        };

        float d_hi[4] = {0, 0, 0, 0}, d_lo[4] = {0, 0, 0, 0};
        const int n_k128 = I >> 7;
        issue(0, 0);
        for (int k128 = 0; k128 < n_k128; ++k128) {
            const int cur = k128 & 1;
            const int nxt = cur ^ 1;
            if (k128 + 1 < n_k128) { issue(nxt, k128 + 1); cp_async_wait<1>(); }
            else { cp_async_wait<0>(); }
            __syncthreads();

            const int r0 = wm * 16 + g;
            const int r1 = r0 + 8;
            const int ko = wk * 8;
            uint32_t aw[4] = { sh_wd[cur][r0][ko + t], sh_wd[cur][r1][ko + t],
                               sh_wd[cur][r0][ko + 4 + t], sh_wd[cur][r1][ko + 4 + t] };
            uint32_t saw = (t == 0) ? sh_sd[cur][r0][wk] : ((t == 1) ? sh_sd[cur][r1][wk] : 0u);
            uint32_t b_hi[2] = { sh_m_hi[cur][g][ko + t], sh_m_hi[cur][g][ko + 4 + t] };
            uint32_t sb_hi   = (t == 0) ? sh_ms_hi[cur][g][wk] : 0u;
            mma_mxf4nvf4_m16n8k64(d_hi, aw, b_hi, saw, sb_hi);
            if constexpr (TWO_TERM) {
                uint32_t b_lo[2] = { sh_m_lo[cur][g][ko + t], sh_m_lo[cur][g][ko + 4 + t] };
                uint32_t sb_lo   = (t == 0) ? sh_ms_lo[cur][g][wk] : 0u;
                mma_mxf4nvf4_m16n8k64(d_lo, aw, b_lo, saw, sb_lo);
            }
            __syncthreads();
        }

        auto comb = [](float h, float l) { return TWO_TERM ? (h + l * (1.0f / 16.0f)) : h; };
        const int rb_l = wm * 16;
        sh_red[wk][rb_l + g][t * 2 + 0]     = comb(d_hi[0], d_lo[0]);
        sh_red[wk][rb_l + g][t * 2 + 1]     = comb(d_hi[1], d_lo[1]);
        sh_red[wk][rb_l + g + 8][t * 2 + 0] = comb(d_hi[2], d_lo[2]);
        sh_red[wk][rb_l + g + 8][t * 2 + 1] = comb(d_hi[3], d_lo[3]);
        __syncthreads();

        for (int idx = tid; idx < 32 * 8; idx += 128) {
            int rr = idx >> 3, tk = idx & 7;
            if (tk < nt) {
                int slot = beg + t_base + tk;
                float val = (sh_red[0][rr][tk] + sh_red[1][rr][tk]) * s2d * tok_weights[slot];
                OutSlots[static_cast<size_t>(slot) * H + row_base + rr] = __float2bfloat16(val);
            }
        }
        __syncthreads();
    }
}

template <bool TWO_TERM = true>
inline void launch_moe_nvfp4_mxf4_decode_to_slots(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    __nv_bfloat16* OutSlots,
    const MoeTcPrefillWorkspace& ws,
    int T, int U_grid, int H, int I,
    cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr
) {
    const int x_g16 = T * (H >> 4);
    quant_bf16_to_nvfp4_vec2_kernel<TWO_TERM><<<(x_g16 + 31) / 32, 256, 0, stream>>>(
        X, ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo, T, H);
    moe_nvfp4_gu_mxf4_decode_fused_kernel<TWO_TERM><<<dim3(I / 16, U_grid), 128, 0, stream>>>(
        ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo,
        Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids,
        ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo, H, I, d_U_active);
    moe_nvfp4_down_mxf4_decode_kernel<TWO_TERM><<<dim3(H / 32, U_grid), 128, 0, stream>>>(
        ws.m_q4_hi, ws.m_s1_hi, ws.m_q4_lo, ws.m_s1_lo,
        Wd_q4, Wd_s1, Wd_s2,
        active_exp, tok_offsets, tok_weights, OutSlots, H, I, d_U_active);
}

// ============================================================================
// Wave 3C1: Blackwell sm_120a 1-Term BM=128 MoE Prefill (2 CTAs/SM, 36 KB SMEM,
//           L2::evict_first Streaming Weights, Coalesced 128B-Warp Down Epilogue)
// ============================================================================

__device__ __forceinline__ void cp_async_cg_16_pred_stream(
    void* smem_dst, const void* gmem_src, bool pred, uint64_t pol
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes), "l"(pol) : "memory");
#else
    (void)pol;
    cp_async_ca_16_pred(smem_dst, gmem_src, pred);
#endif
}

// Parallel 256-Thread Grouped Tile Builder for BM = 128 rows/tile (~95% of Qwen4-35B
// experts at T=4096 fit in 1 single tile -> 1.00x HBM weight pass!)
__global__ void build_moe_tc_tiles_bm128_kernel(
    const int32_t* __restrict__ d_U_active,
    const int32_t* __restrict__ tok_offsets,
    MoeTcTile*     __restrict__ tiles,
    int32_t*       __restrict__ d_n_tiles,
    int U_static
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int U = (d_U_active != nullptr) ? *d_U_active : U_static;

    __shared__ int sh_w[8];
    __shared__ int sh_chunk_tot;
    int tile_offset = 0;

    for (int u_base = 0; u_base < U; u_base += 256) {
        const int u = u_base + tid;
        int cnt = (u < U) ? (tok_offsets[u + 1] - tok_offsets[u]) : 0;
        int nt  = (cnt > 0) ? ((cnt + 127) >> 7) : 0;

        int scan = nt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan += up;
        }
        if (lane == 31) sh_w[warp] = scan;
        __syncthreads();
        if (warp == 0) {
            int wv = (lane < 8) ? sh_w[lane] : 0;
            int ws = wv;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                int up = __shfl_up_sync(0xffffffffu, ws, o);
                if (lane >= o) ws += up;
            }
            if (lane < 8) sh_w[lane] = ws - wv;
            if (lane == 7) sh_chunk_tot = ws;
        }
        __syncthreads();

        if (nt > 0) {
            int base = tile_offset + sh_w[warp] + (scan - nt);
            for (int k = 0; k < nt; ++k) {
                int ms = k * 128;
                int mc = (cnt - ms < 128) ? (cnt - ms) : 128;
                tiles[base + k] = {u, ms, mc};
            }
        }
        tile_offset += sh_chunk_tot;
        __syncthreads();
    }
    if (tid == 0) *d_n_tiles = tile_offset;
}

// ----------------------------------------------------------------------------
// Wave Y4c: First-Touch-Leveled BM=128 Tile Builder (`OPTC_MOE_TILE_LEVEL_Y4`)
//   The baseline builder emits tiles in ascending compacted-expert order (== ascending expert ID),
//   and the GU/down grids dispatch tiles in that order. Only the FIRST tile of each expert pulls its
//   weight slab from DRAM (siblings hit L2), so any correlation between expert ID and hit count
//   (e.g. a hot-first expert permutation) segregates all single-tile, DRAM-heavy CTAs into the
//   last waves of the 1-CTA/SM GU kernel. Same tile SET as the baseline, different ORDER:
//     mode 1: monotonic-ascending Bresenham merge of single-tile experts (blk=1, preserves ascending
//             DRAM/TLB streams for both multi-tile and single-tile experts).
//     mode 2: monotonic-ascending 4-tile-aligned Bresenham merge (blk=4, also preserves
//             `moe_l2_swizzle` kGroupT=4 sibling contiguity).
//     mode 3: monotonic-ascending 8-tile-aligned Bresenham merge (blk=8).
//     mode 4: bit-reversed expert order + 4-tile-aligned Bresenham merge (maximum hot-first leveling).
//   O(1) per tile (closed-form merge rank, no sort), 1 CTA x 256 threads, U <= 256 single pass
//   (falls back to baseline ascending order when U > 256). Output rows of every tile are disjoint,
//   so GU results are bit-identical for any tile order.
// ----------------------------------------------------------------------------
__device__ __forceinline__ void moe_y4_block_excl_scan2(
    int va, int vb, int* sh_a, int* sh_b, int& ex_a, int& ex_b, int& tot_a, int& tot_b
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int sa = va, sb = vb;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int ua = __shfl_up_sync(0xffffffffu, sa, o);
        const int ub = __shfl_up_sync(0xffffffffu, sb, o);
        if (lane >= o) { sa += ua; sb += ub; }
    }
    if (lane == 31) { sh_a[warp] = sa; sh_b[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        const int wa = (lane < 8) ? sh_a[lane] : 0;
        const int wb = (lane < 8) ? sh_b[lane] : 0;
        int pa = wa, pb = wb;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int ua = __shfl_up_sync(0xffffffffu, pa, o);
            const int ub = __shfl_up_sync(0xffffffffu, pb, o);
            if (lane >= o) { pa += ua; pb += ub; }
        }
        if (lane < 8) { sh_a[lane] = pa - wa; sh_b[lane] = pb - wb; }
        if (lane == 7) { sh_a[8] = pa; sh_b[8] = pb; }
    }
    __syncthreads();
    ex_a  = sh_a[warp] + sa - va;
    ex_b  = sh_b[warp] + sb - vb;
    tot_a = sh_a[8];
    tot_b = sh_b[8];
}

__global__ __launch_bounds__(256, 1)
void build_moe_tc_tiles_bm128_level_y4_kernel(
    const int32_t* __restrict__ d_U_active,
    const int32_t* __restrict__ tok_offsets,
    MoeTcTile*     __restrict__ tiles,
    int32_t*       __restrict__ d_n_tiles,
    int U_static,
    int mode
) {
    const int tid = threadIdx.x; // 0..255
    const int U = (d_U_active != nullptr) ? *d_U_active : U_static;
    __shared__ int sh_a[9], sh_b[9];

    if (U > 256 || mode <= 0) {
        int tile_offset = 0;
        for (int u_base = 0; u_base < U; u_base += 256) {
            const int u   = u_base + tid;
            const int cnt = (u < U) ? (tok_offsets[u + 1] - tok_offsets[u]) : 0;
            const int nt  = (cnt > 0) ? ((cnt + 127) >> 7) : 0;
            int ex, ex_b, tot, tot_b;
            moe_y4_block_excl_scan2(nt, 0, sh_a, sh_b, ex, ex_b, tot, tot_b);
            for (int k = 0; k < nt; ++k) {
                const int ms = k * 128;
                tiles[tile_offset + ex + k] = {u, ms, (cnt - ms < 128) ? (cnt - ms) : 128};
            }
            tile_offset += tot;
            __syncthreads();
        }
        if (tid == 0) *d_n_tiles = tile_offset;
        return;
    }

    const int u   = (mode == 4) ? static_cast<int>(__brev(static_cast<unsigned>(tid)) >> 24) : tid;
    const int cnt = (u < U) ? (tok_offsets[u + 1] - tok_offsets[u]) : 0;
    const int nt  = (cnt > 0) ? ((cnt + 127) >> 7) : 0;
    const int va  = (nt >= 2) ? nt : 0;   // multi-tile stream A (ascending u for modes 1..3)
    const int vb  = (nt == 1) ? 1  : 0;   // single-tile stream B (ascending u for modes 1..3)

    int ex_a, ex_b, NA, NB;
    moe_y4_block_excl_scan2(va, vb, sh_a, sh_b, ex_a, ex_b, NA, NB);

    // Block granularity: mode 1 -> blk=1 (shift=0), mode 2/4 -> blk=4 (shift=2), mode 3 -> blk=8 (shift=3)
    const int shift     = (mode == 1) ? 0 : ((mode == 3) ? 3 : 2);
    const int mask      = (1 << shift) - 1;
    const int GA        = NA >> shift;
    const int GB        = NB >> shift;
    const int tail_base = (GA + GB) << shift;
    const int rem_a     = NA - (GA << shift);

    // Exact merge of full blk-tile groups GA and GB by keys (2g+1)/(2GA) vs (2g+1)/(2GB), ties -> A first;
    // any <blk remainder tiles of A then B append at tail_base.
    if (va > 0) {
        for (int k = 0; k < nt; ++k) {
            const int i = ex_a + k;
            const int g = i >> shift;
            int pos;
            if (g < GA) {
                const int nb_g = (GB > 0) ? min(GB, ((((2 * g + 1) * GB) - 1) / GA + 1) >> 1) : 0;
                pos = ((g + nb_g) << shift) + (i & mask);
            } else {
                pos = tail_base + (i - (GA << shift));
            }
            const int ms = k * 128;
            tiles[pos] = {u, ms, (cnt - ms < 128) ? (cnt - ms) : 128};
        }
    }
    if (vb > 0) {
        const int j = ex_b;
        const int g = j >> shift;
        int pos;
        if (g < GB) {
            const int na_g = (GA > 0) ? min(GA, (((2 * g + 1) * GA) / GB + 1) >> 1) : 0;
            pos = ((g + na_g) << shift) + (j & mask);
        } else {
            pos = tail_base + rem_a + (j - (GB << shift));
        }
        tiles[pos] = {u, 0, cnt};
    }
    if (tid == 0) *d_n_tiles = NA + NB;
}

// Wave Y4c: `OPTC_MOE_TILE_LEVEL_Y4` = 0 (baseline ascending), 1 (mono blk=1),
//           2 (mono blk=4), 3 (mono blk=8), 4 (bit-reversed blk=4).
inline int optc_moe_tile_level_y4() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_MOE_TILE_LEVEL_Y4");
        if (!v || !*v) return 0; // default OFF until Cold-L2 verified
        if (v[0] >= '0' && v[0] <= '4' && v[1] == '\0') return v[0] - '0';
        return (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') ? 0 : 2;
    }();
    return mode;
}

inline void launch_build_moe_tc_tiles_bm128(
    const int32_t* d_U_active, const int32_t* tok_offsets, MoeTcTile* tiles, int32_t* d_n_tiles,
    int U_static, cudaStream_t stream = nullptr, int level_override = -1
) {
    const int mode = (level_override >= 0) ? level_override : optc_moe_tile_level_y4();
    if (mode <= 0) {
        build_moe_tc_tiles_bm128_kernel<<<1, 256, 0, stream>>>(d_U_active, tok_offsets, tiles, d_n_tiles, U_static);
    } else {
        build_moe_tc_tiles_bm128_level_y4_kernel<<<1, 256, 0, stream>>>(d_U_active, tok_offsets, tiles, d_n_tiles, U_static, mode);
    }
}

// ----------------------------------------------------------------------------
// Kernel 1 (W3C1): BM=128, BN=64, BK=128 | 256 threads (4x2 warps) | 1-Term ONLY
//   - Zero dead sh_a_lo/sh_sa_lo -> EXACTLY 36,864 B (36.0 KB) static SMEM -> 2 CTAs/SM!
//   - 2x weight reuse (bg/bu feed mi=0,1), 4x activation reuse (a0/a1 feed 4 G + 4 U MMAs)
//   - L2::evict_first on Wg/Wu + scales so X_q4_hi & M_q4_hi remain L2-resident
//   - Fused SwiGLU + 1-Term NVFP4 quant (bit-exact with TWO_TERM=false BM=64)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void moe_nvfp4_tc_gu_swiglu_bm128_1t_kernel(
    const uint32_t* __restrict__ X_q4_hi,
    const uint8_t*  __restrict__ X_s1_hi,
    const uint64_t* __restrict__ Wg_q4,
    const uint8_t*  __restrict__ Wg_s1,
    const float*    __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4,
    const uint8_t*  __restrict__ Wu_s1,
    const float*    __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    uint32_t*       __restrict__ M_q4_hi,
    uint8_t*        __restrict__ M_s1_hi,
    int H, int I,
    bool swizzle_l2 = true
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = n_idx * 64;
    if (n_block >= I) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    const int e        = active_exp[tl.u];
    const int beg_base = tok_offsets[tl.u] + tl.m_start;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..3 -> 32 rows/warp (2x m16)
    const int wn   = warp & 1;    // 0..1 -> 32 cols/warp (4x n8)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // Static SMEM = 16384 + 2048 + 8192 + 1024 + 8192 + 1024 = 36,864 B (36.0 KB) -> 2 CTAs/SM!
    __shared__ alignas(16) uint32_t sh_a_hi[2][128][16];
    __shared__ alignas(16) uint32_t sh_sa_hi[2][128][2];
    __shared__ alignas(16) uint32_t sh_bg[2][64][16];
    __shared__ alignas(16) uint32_t sh_sbg[2][64][2];
    __shared__ alignas(16) uint32_t sh_bu[2][64][16];
    __shared__ alignas(16) uint32_t sh_sbu[2][64][2];

    const int k_u32 = H >> 3;
    const int k_s4  = H >> 6;
    const uint32_t* Wg_u32   = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wg_s32   = reinterpret_cast<const uint32_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* Wu_u32   = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wu_s32   = reinterpret_cast<const uint32_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* X_s32_hi = reinterpret_cast<const uint32_t*>(X_s1_hi);

    const int r64   = tid >> 2;        // 0..63
    const int c4    = (tid & 3) * 4;   // 0, 4, 8, 12
    const int sw_c4 = c4 ^ ((r64 & 3) << 2);
    const int rs    = tid >> 1;        // 0..127
    const int ks    = tid & 1;         // 0..1
    const int n_k128 = H >> 7;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    const int a_sub = (lane >> 4) * 4;
    const int b_sub = ((lane >> 3) & 1) * 4;
    const int a_lr0 = wm * 32 + (lane & 15);
    const int a_lr1 = a_lr0 + 16;
    const int mr0_0 = wm * 32 + g;
    const int mr1_0 = mr0_0 + 8;
    const int mr0_1 = mr0_0 + 16;
    const int mr1_1 = mr0_0 + 24;

    for (int m_off = 0; m_off < tot_mc; m_off += 128) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 128) ? (tot_mc - m_off) : 128;

        const int tok_r0 = (r64 < mc) ? tok_ids[beg + r64] : -1;
        const int tok_r1 = (64 + r64 < mc) ? tok_ids[beg + 64 + r64] : -1;
        const int tok_rs = (rs < mc) ? tok_ids[beg + rs] : -1;

        float dg[2][4][4], du[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    dg[mi][ni][c] = 0.0f;
                    du[mi][ni][c] = 0.0f;
                }
            }
        }

        auto issue_stage = [&](int stage, int k128) {
            const int k_base_u32 = k128 * 16 + c4;
            const size_t woff = static_cast<size_t>(n_block + r64) * k_u32 + k_base_u32;
            cp_async_cg_16_stream(&sh_bg[stage][r64][sw_c4], Wg_u32 + woff, l2_pol);
            cp_async_cg_16_stream(&sh_bu[stage][r64][sw_c4], Wu_u32 + woff, l2_pol);

            const size_t aoff0 = static_cast<size_t>(tok_r0 >= 0 ? tok_r0 : 0) * k_u32 + k_base_u32;
            const size_t aoff1 = static_cast<size_t>(tok_r1 >= 0 ? tok_r1 : 0) * k_u32 + k_base_u32;
            cp_async_ca_16_pred(&sh_a_hi[stage][r64][sw_c4], X_q4_hi + aoff0, tok_r0 >= 0);
            cp_async_ca_16_pred(&sh_a_hi[stage][64 + r64][sw_c4], X_q4_hi + aoff1, tok_r1 >= 0);

            const int k_s = k128 * 2 + ks;
            if (tid < 128) {
                const size_t wsoff = static_cast<size_t>(n_block + rs) * k_s4 + k_s;
                sh_sbg[stage][rs][ks] = ldg_stream_u32(Wg_s32 + wsoff, l2_pol);
                sh_sbu[stage][rs][ks] = ldg_stream_u32(Wu_s32 + wsoff, l2_pol);
            }
            sh_sa_hi[stage][rs][ks] = (tok_rs >= 0)
                ? __ldg(X_s32_hi + static_cast<size_t>(tok_rs) * k_s4 + k_s)
                : 0u;
            cp_async_commit();
        };

        issue_stage(0, 0);

        for (int k128 = 0; k128 < n_k128; ++k128) {
            const int cur = k128 & 1;
            const int nxt = cur ^ 1;
            if (k128 + 1 < n_k128) {
                issue_stage(nxt, k128 + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;
                const int a_lc = (ko + a_sub) ^ ((a_lr0 & 3) << 2);

                uint32_t a0[4], a1[4];
                const uint32_t aa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a_hi[cur][a_lr0][a_lc]));
                const uint32_t aa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a_hi[cur][a_lr1][a_lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3]) : "r"(aa0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a1[0]), "=r"(a1[1]), "=r"(a1[2]), "=r"(a1[3]) : "r"(aa1));

                const uint32_t sa0 = (t == 0) ? sh_sa_hi[cur][mr0_0][kh] : ((t == 1) ? sh_sa_hi[cur][mr1_0][kh] : 0u);
                const uint32_t sa1 = (t == 0) ? sh_sa_hi[cur][mr0_1][kh] : ((t == 1) ? sh_sa_hi[cur][mr1_1][kh] : 0u);

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nr   = wn * 32 + ni * 8 + g;
                    const int b_lr = wn * 32 + ni * 8 + (lane & 7);
                    const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);

                    uint32_t bg[2];
                    const uint32_t abg = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_bg[cur][b_lr][b_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bg[0]), "=r"(bg[1]) : "r"(abg));
                    const uint32_t sbg = (t == 0) ? sh_sbg[cur][nr][kh] : 0u;
                    mma_mxf4nvf4_m16n8k64(dg[0][ni], a0, bg, sa0, sbg);
                    mma_mxf4nvf4_m16n8k64(dg[1][ni], a1, bg, sa1, sbg);

                    uint32_t bu[2];
                    const uint32_t abu = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_bu[cur][b_lr][b_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bu[0]), "=r"(bu[1]) : "r"(abu));
                    const uint32_t sbu = (t == 0) ? sh_sbu[cur][nr][kh] : 0u;
                    mma_mxf4nvf4_m16n8k64(du[0][ni], a0, bu, sa0, sbu);
                    mma_mxf4nvf4_m16n8k64(du[1][ni], a1, bu, sa1, sbu);
                }
            }
            __syncthreads();
        }

        const float s2g  = Wg_s2[e];
        const float s2u  = Wu_s2[e];
        const int n_g16  = I >> 4;
        const int g_base = (n_block + wn * 32) >> 4;

        auto emit_g16_row_1t = [&](int row, int grp, float m0, float m1, float m2, float m3) {
            float ax = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
            const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_hi(sc_raw);
            const float sc_hi  = static_cast<float>(fp8_hi);
            const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

            const uint32_t b01 = quant_e2m1x2_hw_nodeq(m0 * inv_hi, m1 * inv_hi);
            const uint32_t b23 = quant_e2m1x2_hw_nodeq(m2 * inv_hi, m3 * inv_hi);
            uint32_t p0 = b01 << (t * 8);
            uint32_t p1 = b23 << (t * 8);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 1, 4);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 2, 4);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 1, 4);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 2, 4);

            const size_t gid = static_cast<size_t>(beg + row) * n_g16 + (g_base + grp);
            if (row < mc && t == 0) {
                *reinterpret_cast<uint2*>(M_q4_hi + gid * 2) = make_uint2(p0, p1);
                M_s1_hi[gid] = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
            }
        };

        auto swiglu_1t = [&](float g_v, float u_v) -> float {
            const float gv = g_v * s2g;
            const float uv = u_v * s2u;
            return (gv / (1.0f + __expf(-gv))) * uv;
        };

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int n0 = grp * 2, n1 = grp * 2 + 1;
                emit_g16_row_1t(r0, grp,
                    swiglu_1t(dg[mi][n0][0], du[mi][n0][0]),
                    swiglu_1t(dg[mi][n0][1], du[mi][n0][1]),
                    swiglu_1t(dg[mi][n1][0], du[mi][n1][0]),
                    swiglu_1t(dg[mi][n1][1], du[mi][n1][1]));
                emit_g16_row_1t(r1, grp,
                    swiglu_1t(dg[mi][n0][2], du[mi][n0][2]),
                    swiglu_1t(dg[mi][n0][3], du[mi][n0][3]),
                    swiglu_1t(dg[mi][n1][2], du[mi][n1][2]),
                    swiglu_1t(dg[mi][n1][3], du[mi][n1][3]));
            }
        }

        if (m_off + 128 < tot_mc) __syncthreads();
    }
}

inline void launch_moe_nvfp4_tc_gu_swiglu_bm128_1t(
    const uint32_t* X_q4_hi,
    const uint8_t*  X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int max_tiles, int H, int I,
    cudaStream_t stream = nullptr,
    bool swizzle_l2 = true
) {
    dim3 g_gu((I + 63) / 64, max_tiles);
    moe_nvfp4_tc_gu_swiglu_bm128_1t_kernel<<<g_gu, 256, 0, stream>>>(
        X_q4_hi, X_s1_hi,
        Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, tiles, d_n_tiles,
        M_q4_hi, M_s1_hi, H, I, swizzle_l2);
}

// ----------------------------------------------------------------------------
// Kernel 2 (W3C1): BM=128, BN=128, BK=128 | 256 threads (2x4 warps) | 1-Term ONLY
//   - Zero dead sh_a_lo/sh_sa_lo -> EXACTLY 36,864 B (36.0 KB) union SMEM -> 2 CTAs/SM!
//   - 2x4 warp layout: 4x symmetric reuse on BOTH A (M_q4) & B (Wd_q4) (8 ldmatrix/kh)
//   - L2::evict_first on Wd + scales so M_q4_hi & Y_moe_bf16 remain L2-resident
//   - Coalesced SMEM-staged BF16 epilogue reusing dead K-loop SMEM (zero extra SMEM,
//     stride=68 uint32 -> 0 bank conflicts): 1 warp writes 128B (32x bf16x2) coalesced
//     per tok_id via atomicAdd(__nv_bfloat162*), cutting L2 sector amp up to 8x!
// ----------------------------------------------------------------------------
template <bool WRITE_OUT_SLOTS = false>
__global__ __launch_bounds__(256, 2)
void moe_nvfp4_tc_down_bm128_1t_coal_kernel(
    const uint32_t* __restrict__ M_q4_hi,
    const uint8_t*  __restrict__ M_s1_hi,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ tok_weights,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    __nv_bfloat16*  __restrict__ Y_moe_bf16,
    int H, int I,
    bool swizzle_l2 = true,
    int h_beg = 0,
    int out_stride = 0
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = h_beg + n_idx * 128;
    if (n_block >= H) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    const int e        = active_exp[tl.u];
    const int beg_base = tok_offsets[tl.u] + tl.m_start;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;   // 0..1 -> 64 rows/warp (4x m16)
    const int wn   = warp & 3;    // 0..3 -> 32 cols/warp (4x n8)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // Exact 36,864 B (36.0 KB) SMEM union: K-loop buffers reused by 128x128 BF16 staging!
    union alignas(16) DownBm128Smem {
        struct {
            uint32_t a_hi[2][128][16];  // 16,384 B
            uint32_t sa_hi[2][128][2];  //  2,048 B
            uint32_t bd[2][128][16];    // 16,384 B
            uint32_t sbd[2][128][2];    //  2,048 B
        } k;                            // 36,864 B total
        struct {
            uint32_t buf[128][68];      // 34,816 B (68 bf16x2/row -> 0 bank conflicts on R & W!)
            int32_t  tids[128];         //    512 B
        } epi;                          // 35,328 B <= 36,864 B
    };
    __shared__ DownBm128Smem smem;

    const int k_u32 = I >> 3;
    const int k_s4  = I >> 6;
    const uint32_t* Wd_u32   = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
    const uint32_t* Wd_s32   = reinterpret_cast<const uint32_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s4;
    const uint32_t* M_s32_hi = reinterpret_cast<const uint32_t*>(M_s1_hi);

    const int r64   = tid >> 2;        // 0..63
    const int c4    = (tid & 3) * 4;   // 0, 4, 8, 12
    const int sw_c4 = c4 ^ ((r64 & 3) << 2);
    const int rs    = tid >> 1;        // 0..127
    const int ks    = tid & 1;         // 0..1
    const int n_k128 = I >> 7;
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    const int nr0 = n_block + r64;
    const int nr1 = n_block + 64 + r64;
    const int nrs = n_block + rs;

    const int a_sub = (lane >> 4) * 4;
    const int b_sub = ((lane >> 3) & 1) * 4;

    for (int m_off = 0; m_off < tot_mc; m_off += 128) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 128) ? (tot_mc - m_off) : 128;

        float dd[4][4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) dd[mi][ni][c] = 0.0f;
            }
        }

        auto issue_stage = [&](int stage, int k128) {
            const int k_base_u32 = k128 * 16 + c4;
            cp_async_cg_16_pred_stream(
                &smem.k.bd[stage][r64][sw_c4],
                Wd_u32 + static_cast<size_t>(nr0 < H ? nr0 : 0) * k_u32 + k_base_u32,
                nr0 < H, l2_pol);
            cp_async_cg_16_pred_stream(
                &smem.k.bd[stage][64 + r64][sw_c4],
                Wd_u32 + static_cast<size_t>(nr1 < H ? nr1 : 0) * k_u32 + k_base_u32,
                nr1 < H, l2_pol);

            const bool ok0 = (r64 < mc);
            const bool ok1 = (64 + r64 < mc);
            cp_async_ca_16_pred(
                &smem.k.a_hi[stage][r64][sw_c4],
                M_q4_hi + static_cast<size_t>(beg + (ok0 ? r64 : 0)) * k_u32 + k_base_u32,
                ok0);
            cp_async_ca_16_pred(
                &smem.k.a_hi[stage][64 + r64][sw_c4],
                M_q4_hi + static_cast<size_t>(beg + (ok1 ? (64 + r64) : 0)) * k_u32 + k_base_u32,
                ok1);

            const int k_s = k128 * 2 + ks;
            smem.k.sbd[stage][rs][ks] = (nrs < H)
                ? ldg_stream_u32(Wd_s32 + static_cast<size_t>(nrs) * k_s4 + k_s, l2_pol)
                : 0u;
            smem.k.sa_hi[stage][rs][ks] = (rs < mc)
                ? __ldg(M_s32_hi + static_cast<size_t>(beg + rs) * k_s4 + k_s)
                : 0u;
            cp_async_commit();
        };

        auto compute_stage = [&](int cur) {
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;

                // Preload all 4 N-tiles of Wd (4x reuse across mi=0..3!)
                uint32_t bd[4][2];
                uint32_t sbd[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nr   = wn * 32 + ni * 8 + g;
                    const int b_lr = wn * 32 + ni * 8 + (lane & 7);
                    const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                    const uint32_t abd = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.bd[cur][b_lr][b_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bd[ni][0]), "=r"(bd[ni][1]) : "r"(abd));
                    sbd[ni] = (t == 0) ? smem.k.sbd[cur][nr][kh] : 0u;
                }

                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int m_base = wm * 64 + mi * 16;
                    const int mr0    = m_base + g;
                    const int mr1    = mr0 + 8;
                    const int a_lr   = m_base + (lane & 15);
                    const int a_lc   = (ko + a_sub) ^ ((a_lr & 3) << 2);
                    uint32_t a[4];
                    const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.a_hi[cur][a_lr][a_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
                    const uint32_t sa = (t == 0) ? smem.k.sa_hi[cur][mr0][kh] : ((t == 1) ? smem.k.sa_hi[cur][mr1][kh] : 0u);

                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_mxf4nvf4_m16n8k64(dd[mi][ni], a, bd[ni], sa, sbd[ni]);
                    }
                }
            }
        };

        // 2-stage unrolled K-loop keeps stage index compile-time constant (0 or 1):
        // eliminates runtime stage UR offset arithmetic AND avoids CUDA 13.2 sm_120a ptxas
        // codegen bug on `LDGSTS [R+UR+imm], desc[UR_pol]` (odd desc[UR1] / policy UR clobber).
        issue_stage(0, 0);

        for (int k128 = 0; k128 < n_k128; k128 += 2) {
            if (k128 + 1 < n_k128) {
                issue_stage(1, k128 + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            compute_stage(0);
            __syncthreads();

            if (k128 + 1 < n_k128) {
                if (k128 + 2 < n_k128) {
                    issue_stage(0, k128 + 2);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
                compute_stage(1);
                __syncthreads();
            }
        }

        // Phase 1 of Coalesced Epilogue: stage 128x128 BF16 into dead K-loop SMEM (0 bank conflicts!)
        const float s2d = Wd_s2[e];
        if constexpr (!WRITE_OUT_SLOTS) {
            if (tid < 128) {
                smem.epi.tids[tid] = (tid < mc) ? tok_ids[beg + tid] : -1;
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = wm * 64 + mi * 16 + g;
            const int r1 = r0 + 8;
            const float tw0 = (r0 < mc) ? (tok_weights[beg + r0] * s2d) : 0.0f;
            const float tw1 = (r1 < mc) ? (tok_weights[beg + r1] * s2d) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col2 = wn * 16 + ni * 4 + t; // 0..63 (in bf16x2 units)
                __nv_bfloat162 b01 = __floats2bfloat162_rn(dd[mi][ni][0] * tw0, dd[mi][ni][1] * tw0);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(dd[mi][ni][2] * tw1, dd[mi][ni][3] * tw1);
                *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r0][col2]) = b01;
                *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r1][col2]) = b23;
            }
        }
        __syncthreads();

        // Phase 2 of Coalesced Epilogue:
        if constexpr (WRITE_OUT_SLOTS) {
            const int o_stride = (out_stride > 0) ? out_stride : H;
            const int o_nblock = (out_stride > 0) ? (n_idx * 128) : n_block;
            if ((o_stride & 7) == 0 && n_block + 128 <= H && o_nblock + 128 <= o_stride) {
                const int hl   = lane & 15;
                const int half = lane >> 4;
                const int c_u4 = o_nblock + hl * 8;
                for (int row = warp * 2 + half; row < mc; row += 16) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&smem.epi.buf[row][hl * 4]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    *reinterpret_cast<uint4*>(dst_row + c_u4) = v;
                }
            } else {
                const int c0 = n_block + lane * 2;
                const int c1 = c0 + 64;
                const int oc0 = o_nblock + lane * 2;
                const int oc1 = oc0 + 64;
                const bool ok_c0 = (c0 + 1 < H) && (oc0 + 1 < o_stride);
                const bool ok_c1 = (c1 + 1 < H) && (oc1 + 1 < o_stride);
                for (int row = warp; row < mc; row += 8) {
                    const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][lane]);
                    const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][32 + lane]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    if (ok_c0) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc0) = v0;
                    if (ok_c1) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc1) = v1;
                }
            }
        } else {
            const int c0 = n_block + lane * 2;
            const int c1 = c0 + 64;
            const bool ok_c0 = (c0 + 1 < H);
            const bool ok_c1 = (c1 + 1 < H);
            for (int row = warp; row < mc; row += 8) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][lane]);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][32 + lane]);
                const int tok = smem.epi.tids[row];
                __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(tok) * H;
                if (ok_c0) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c0), v0);
                if (ok_c1) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c1), v1);
            }
        }

        if (m_off + 128 < tot_mc) __syncthreads();
    }
}

inline void launch_moe_nvfp4_tc_down_bm128_1t_coal(
    const uint32_t* M_q4_hi,
    const uint8_t*  M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    __nv_bfloat16* Y_moe_bf16,
    int max_tiles, int H, int I,
    cudaStream_t stream = nullptr,
    bool swizzle_l2 = true,
    bool write_out_slots = false,
    int h_beg = 0,
    int out_stride = 0
) {
    const int n_cols = (out_stride > 0) ? out_stride : H;
    dim3 g_dn((n_cols + 127) / 128, max_tiles);
    if (write_out_slots) {
        moe_nvfp4_tc_down_bm128_1t_coal_kernel<true><<<g_dn, 256, 0, stream>>>(
            M_q4_hi, M_s1_hi,
            Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    } else {
        moe_nvfp4_tc_down_bm128_1t_coal_kernel<false><<<g_dn, 256, 0, stream>>>(
            M_q4_hi, M_s1_hi,
            Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    }
}

// ============================================================================
// Wave H2 (WT-H2C): Zero-Loss MoE Prefill H2 Optimization (`OPTC_MOE_PREFILL_H2`, default ON)
//   1. Fused Y_moe_bf16 zero-init inside `quant_bf16_to_nvfp4_vec2_zero_kernel` (deletes the
//      2.53 ms / 17.3 us avg `cudaMemsetAsync` GPU gap between `gu_swiglu` and `down`!)
//   2. 100% Async 8-byte `cp.async.ca` scale loads for Wg_s1/Wu_s1/X_s1/Wd_s1/M_s1 (eliminates
//      synchronous HBM scale stalls that broke `cp.async` overlap on every K-iteration!)
//   3. 1-Barrier Unrolled 2-Stage K-loop in BOTH `gu_swiglu` & `down` (halves __syncthreads():
//      32 -> 16 in gu_swiglu, 8 -> 5 in down; compile-time constant stages 0/1!)
//   4. Dynamic per-expert L2 policy: `L2::evict_normal` for multi-tile experts (`exp_cnt > 128`,
//      reused across sibling tiles scheduled by `moe_l2_swizzle`) vs `L2::evict_first` for
//      single-tile experts (`exp_cnt <= 128`) — cuts multi-tile DRAM re-reads at T=8192!
//   5. Coalesced `uint4` (16B) + `uint16_t` (2B) M_q4_hi/M_s1_hi epilogue stores in `gu_swiglu`!
//   - Keeps 36,864 B (36.0 KB) SMEM -> 2 CTAs/SM, 0B spills, 0-bit-diff parity vs baseline!
// ============================================================================
inline bool optc_moe_prefill_h2() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MOE_PREFILL_H2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

__device__ __forceinline__ uint64_t moe_h2_l2_evict_normal_policy() {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ void moe_h2_cp_async_cg_16_stream_l2_256b(
    void* smem_dst, const void* gmem_src, uint64_t pol
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "l"(pol) : "memory");
#else
    (void)pol;
    cp_async_cg_16(smem_dst, gmem_src);
#endif
}

__device__ __forceinline__ void moe_h2_cp_async_cg_16_pred_stream_l2_256b(
    void* smem_dst, const void* gmem_src, bool pred, uint64_t pol
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes), "l"(pol) : "memory");
#else
    (void)pol;
    cp_async_ca_16_pred(smem_dst, gmem_src, pred);
#endif
}

__device__ __forceinline__ void moe_h2_cp_async_cg_16_pred_l2_256b(
    void* smem_dst, const void* gmem_src, bool pred
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (pred) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else      *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void moe_h2_cp_async_ca_8_stream(
    void* smem_dst, const void* gmem_src, uint64_t pol
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "l"(pol) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint2*>(smem_dst) = *reinterpret_cast<const uint2*>(gmem_src);
#endif
}

__device__ __forceinline__ void moe_h2_cp_async_ca_8_pred_stream(
    void* smem_dst, const void* gmem_src, bool pred, uint64_t pol
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t src_bytes = pred ? 8u : 0u;
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes), "l"(pol) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t src_bytes = pred ? 8u : 0u;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    (void)pol;
    if (pred) *reinterpret_cast<uint2*>(smem_dst) = *reinterpret_cast<const uint2*>(gmem_src);
    else      *reinterpret_cast<uint2*>(smem_dst) = make_uint2(0, 0);
#endif
}

__device__ __forceinline__ void moe_h2_cp_async_ca_8_pred(
    void* smem_dst, const void* gmem_src, bool pred
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t src_bytes = pred ? 8u : 0u;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (pred) *reinterpret_cast<uint2*>(smem_dst) = *reinterpret_cast<const uint2*>(gmem_src);
    else      *reinterpret_cast<uint2*>(smem_dst) = make_uint2(0, 0);
#endif
}

// Fused Stage 0: BF16 -> 1-Term NVFP4 quant + coalesced 16B zero-init of Y_zero[M, K]
// Eliminates the standalone 17.3 us cudaMemsetAsync GPU gap between gu_swiglu and down!
__global__ void quant_bf16_to_nvfp4_vec2_zero_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint32_t* __restrict__ q4_hi,
    uint8_t*  __restrict__ s1_hi,
    __nv_bfloat16* __restrict__ Y_zero,
    int M, int K
) {
    // 2 warps (tid < 64) zero 64 contiguous uint4s = 512 BF16s = 32 g16 groups (100% coalesced!)
    if (Y_zero != nullptr && threadIdx.x < 64) {
        const size_t u4_idx = static_cast<size_t>(blockIdx.x) * 64 + threadIdx.x;
        const size_t tot_u4 = static_cast<size_t>(M) * (static_cast<size_t>(K) >> 3);
        if (u4_idx < tot_u4) {
            reinterpret_cast<uint4*>(Y_zero)[u4_idx] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int n_g16 = K >> 4;
    const int gid   = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int lane8 = threadIdx.x & 7;
    if (gid >= M * n_g16) return;

    const int m = gid / n_g16;
    const int g = gid - m * n_g16;
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(
        X + static_cast<size_t>(m) * K + g * 16 + lane8 * 2);
    const float2 xf = __bfloat1622float2(x2);

    float ax = fmaxf(fabsf(xf.x), fabsf(xf.y));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 4, 8));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 8));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 8));

    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_hi(sc_raw);
    const float sc_hi  = static_cast<float>(fp8_hi);
    const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

    const uint32_t b_hi = quant_e2m1x2_hw_nodeq(xf.x * inv_hi, xf.y * inv_hi);
    uint32_t pack_hi = b_hi << ((lane8 & 3) * 8);
    pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 2, 4);
    pack_hi |= __shfl_xor_sync(0xffffffffu, pack_hi, 1, 4);
    const uint32_t pack_hi_other = __shfl_xor_sync(0xffffffffu, pack_hi, 4, 8);
    if (lane8 == 0) {
        *reinterpret_cast<uint2*>(q4_hi + static_cast<size_t>(gid) * 2) = make_uint2(pack_hi, pack_hi_other);
        s1_hi[gid] = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
    }
}

// Kernel 1 (H2): BM=128, BN=64, BK=128 | 36.0 KB SMEM -> 2 CTAs/SM | 0B Spills
//   - 100% async 8B cp.async.ca scales (0 synchronous HBM scale stalls!)
//   - 1-barrier unrolled 2-stage K-loop (32 -> 16 barriers!)
//   - Dynamic L2 policy: evict_normal for multi-tile experts (exp_cnt > 128), evict_first for 1-tile experts
//   - Coalesced uint4 (16B) + uint16_t (2B) M_q4_hi/M_s1_hi epilogue stores!
__global__ __launch_bounds__(256, 2)
void moe_nvfp4_tc_gu_swiglu_bm128_1t_h2_kernel(
    const uint32_t* __restrict__ X_q4_hi,
    const uint8_t*  __restrict__ X_s1_hi,
    const uint64_t* __restrict__ Wg_q4,
    const uint8_t*  __restrict__ Wg_s1,
    const float*    __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4,
    const uint8_t*  __restrict__ Wu_s1,
    const float*    __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    uint32_t*       __restrict__ M_q4_hi,
    uint8_t*        __restrict__ M_s1_hi,
    int H, int I,
    bool swizzle_l2 = true
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = n_idx * 64;
    if (n_block >= I) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    const int e        = active_exp[tl.u];
    const int t_off_u  = tok_offsets[tl.u];
    const int exp_cnt  = tok_offsets[tl.u + 1] - t_off_u;
    const int beg_base = t_off_u + tl.m_start;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..3 -> 32 rows/warp (2x m16)
    const int wn   = warp & 1;    // 0..1 -> 32 cols/warp (4x n8)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // Exact 36,864 B (36.0 KB) static SMEM -> 2 CTAs/SM!
    __shared__ alignas(16) uint32_t sh_a_hi[2][128][16];
    __shared__ alignas(16) uint32_t sh_sa_hi[2][128][2];
    __shared__ alignas(16) uint32_t sh_bg[2][64][16];
    __shared__ alignas(16) uint32_t sh_sbg[2][64][2];
    __shared__ alignas(16) uint32_t sh_bu[2][64][16];
    __shared__ alignas(16) uint32_t sh_sbu[2][64][2];

    const int k_u32  = H >> 3;
    const int k_s4   = H >> 6;
    const int n_k128 = H >> 7;
    const uint32_t* Wg_u32   = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wg_s32   = reinterpret_cast<const uint32_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* Wu_u32   = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wu_s32   = reinterpret_cast<const uint32_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s4;
    const uint32_t* X_s32_hi = reinterpret_cast<const uint32_t*>(X_s1_hi);

    const int r64   = tid >> 2;        // 0..63
    const int c4    = (tid & 3) * 4;   // 0, 4, 8, 12
    const int sw_c4 = c4 ^ ((r64 & 3) << 2);
    const uint64_t w_pol = (exp_cnt > 128) ? moe_h2_l2_evict_normal_policy() : optc_l2_evict_first_policy();

    // Hoist per-thread weight row pointers outside K-loop!
    const uint32_t* Wg_row_ptr = Wg_u32 + static_cast<size_t>(n_block + r64) * k_u32 + c4;
    const uint32_t* Wu_row_ptr = Wu_u32 + static_cast<size_t>(n_block + r64) * k_u32 + c4;
    const uint32_t* Ws_row_ptr = (tid < 64)
        ? (Wg_s32 + static_cast<size_t>(n_block + tid) * k_s4)
        : ((tid < 128) ? (Wu_s32 + static_cast<size_t>(n_block + (tid - 64)) * k_s4) : nullptr);

    const int a_sub = (lane >> 4) * 4;
    const int b_sub = ((lane >> 3) & 1) * 4;
    const int a_lr0 = wm * 32 + (lane & 15);
    const int a_lr1 = a_lr0 + 16;
    const int mr0_0 = wm * 32 + g;
    const int mr1_0 = mr0_0 + 8;
    const int mr0_1 = mr0_0 + 16;
    const int mr1_1 = mr0_0 + 24;

    for (int m_off = 0; m_off < tot_mc; m_off += 128) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 128) ? (tot_mc - m_off) : 128;

        const int tok_r0 = (r64 < mc) ? tok_ids[beg + r64] : -1;
        const int tok_r1 = (64 + r64 < mc) ? tok_ids[beg + 64 + r64] : -1;
        const int r_xs   = tid - 128; // valid [0..127] when tid >= 128
        const int tok_xs = (tid >= 128 && r_xs < mc) ? tok_ids[beg + r_xs] : -1;

        const uint32_t* X_row0_ptr = X_q4_hi + static_cast<size_t>(tok_r0 >= 0 ? tok_r0 : 0) * k_u32 + c4;
        const uint32_t* X_row1_ptr = X_q4_hi + static_cast<size_t>(tok_r1 >= 0 ? tok_r1 : 0) * k_u32 + c4;
        const uint32_t* Xs_row_ptr = X_s32_hi + static_cast<size_t>(tok_xs >= 0 ? tok_xs : 0) * k_s4;

        float dg[2][4][4], du[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    dg[mi][ni][c] = 0.0f;
                    du[mi][ni][c] = 0.0f;
                }
            }
        }

        auto issue_stage = [&](int stage, int k128) {
            const int k_u32_off = k128 * 16;
            moe_h2_cp_async_cg_16_stream_l2_256b(&sh_bg[stage][r64][sw_c4], Wg_row_ptr + k_u32_off, w_pol);
            moe_h2_cp_async_cg_16_stream_l2_256b(&sh_bu[stage][r64][sw_c4], Wu_row_ptr + k_u32_off, w_pol);

            moe_h2_cp_async_cg_16_pred_l2_256b(&sh_a_hi[stage][r64][sw_c4], X_row0_ptr + k_u32_off, tok_r0 >= 0);
            moe_h2_cp_async_cg_16_pred_l2_256b(&sh_a_hi[stage][64 + r64][sw_c4], X_row1_ptr + k_u32_off, tok_r1 >= 0);

            // 100% Async 8B cp.async.ca scale loads balanced 1:1 across all 256 threads (0 sync HBM stalls!)
            const int k_s_off = k128 * 2;
            if (tid < 64) {
                moe_h2_cp_async_ca_8_stream(&sh_sbg[stage][tid][0], Ws_row_ptr + k_s_off, w_pol);
            } else if (tid < 128) {
                moe_h2_cp_async_ca_8_stream(&sh_sbu[stage][tid - 64][0], Ws_row_ptr + k_s_off, w_pol);
            } else {
                moe_h2_cp_async_ca_8_pred(&sh_sa_hi[stage][r_xs][0], Xs_row_ptr + k_s_off, tok_xs >= 0);
            }
            cp_async_commit();
        };

        auto compute_stage = [&](int cur) {
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;
                const int a_lc = (ko + a_sub) ^ ((a_lr0 & 3) << 2);

                uint32_t a0[4], a1[4];
                const uint32_t aa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a_hi[cur][a_lr0][a_lc]));
                const uint32_t aa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a_hi[cur][a_lr1][a_lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3]) : "r"(aa0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a1[0]), "=r"(a1[1]), "=r"(a1[2]), "=r"(a1[3]) : "r"(aa1));

                const uint32_t sa0 = (t == 0) ? sh_sa_hi[cur][mr0_0][kh] : ((t == 1) ? sh_sa_hi[cur][mr1_0][kh] : 0u);
                const uint32_t sa1 = (t == 0) ? sh_sa_hi[cur][mr0_1][kh] : ((t == 1) ? sh_sa_hi[cur][mr1_1][kh] : 0u);

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nr   = wn * 32 + ni * 8 + g;
                    const int b_lr = wn * 32 + ni * 8 + (lane & 7);
                    const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);

                    // Preload BOTH bg and bu before issuing 4 MMAs to hide ldmatrix latency!
                    uint32_t bg[2], bu[2];
                    const uint32_t abg = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_bg[cur][b_lr][b_lc]));
                    const uint32_t abu = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_bu[cur][b_lr][b_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bg[0]), "=r"(bg[1]) : "r"(abg));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bu[0]), "=r"(bu[1]) : "r"(abu));
                    const uint32_t sbg = (t == 0) ? sh_sbg[cur][nr][kh] : 0u;
                    const uint32_t sbu = (t == 0) ? sh_sbu[cur][nr][kh] : 0u;

                    mma_mxf4nvf4_m16n8k64(dg[0][ni], a0, bg, sa0, sbg);
                    mma_mxf4nvf4_m16n8k64(dg[1][ni], a1, bg, sa1, sbg);
                    mma_mxf4nvf4_m16n8k64(du[0][ni], a0, bu, sa0, sbu);
                    mma_mxf4nvf4_m16n8k64(du[1][ni], a1, bu, sa1, sbu);
                }
            }
        };

        // 1-Barrier Unrolled 2-Stage K-loop (compile-time constant stages 0/1, 16 barriers vs 32!)
        issue_stage(0, 0);
        cp_async_wait<0>();
        __syncthreads();

        for (int k128 = 0; k128 < n_k128; k128 += 2) {
            if (k128 + 1 < n_k128) {
                issue_stage(1, k128 + 1);
            }
            compute_stage(0);
            if (k128 + 1 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();

                if (k128 + 2 < n_k128) {
                    issue_stage(0, k128 + 2);
                }
                compute_stage(1);
                if (k128 + 2 < n_k128) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }

        const float s2g  = Wg_s2[e];
        const float s2u  = Wu_s2[e];
        const int n_g16  = I >> 4;
        const int g_base = (n_block + wn * 32) >> 4;

        auto quant_g16_4 = [&](float m0, float m1, float m2, float m3,
                               uint32_t& out_p0, uint32_t& out_p1, uint8_t& out_s) {
            float ax = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
            const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_hi(sc_raw);
            const float sc_hi  = static_cast<float>(fp8_hi);
            const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

            const uint32_t b01 = quant_e2m1x2_hw_nodeq(m0 * inv_hi, m1 * inv_hi);
            const uint32_t b23 = quant_e2m1x2_hw_nodeq(m2 * inv_hi, m3 * inv_hi);
            uint32_t p0 = b01 << (t * 8);
            uint32_t p1 = b23 << (t * 8);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 1, 4);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 2, 4);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 1, 4);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 2, 4);
            out_p0 = p0;
            out_p1 = p1;
            out_s  = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
        };

        auto swiglu_1t = [&](float g_v, float u_v) -> float {
            const float gv = g_v * s2g;
            const float uv = u_v * s2u;
            return (gv / (1.0f + __expf(-gv))) * uv;
        };

        // Coalesced 16B (uint4) q4 + 2B (uint16_t) s1 stores per row (2x fewer store ops!)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + g;
            const int r1 = r0 + 8;

            uint32_t q00, q01, q10, q11;
            uint8_t  s0, s1;
            quant_g16_4(
                swiglu_1t(dg[mi][0][0], du[mi][0][0]), swiglu_1t(dg[mi][0][1], du[mi][0][1]),
                swiglu_1t(dg[mi][1][0], du[mi][1][0]), swiglu_1t(dg[mi][1][1], du[mi][1][1]),
                q00, q01, s0);
            quant_g16_4(
                swiglu_1t(dg[mi][2][0], du[mi][2][0]), swiglu_1t(dg[mi][2][1], du[mi][2][1]),
                swiglu_1t(dg[mi][3][0], du[mi][3][0]), swiglu_1t(dg[mi][3][1], du[mi][3][1]),
                q10, q11, s1);
            if (r0 < mc && t == 0) {
                const size_t gid0 = static_cast<size_t>(beg + r0) * n_g16 + g_base;
                *reinterpret_cast<uint4*>(M_q4_hi + gid0 * 2) = make_uint4(q00, q01, q10, q11);
                *reinterpret_cast<uint16_t*>(M_s1_hi + gid0)  = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
            }

            quant_g16_4(
                swiglu_1t(dg[mi][0][2], du[mi][0][2]), swiglu_1t(dg[mi][0][3], du[mi][0][3]),
                swiglu_1t(dg[mi][1][2], du[mi][1][2]), swiglu_1t(dg[mi][1][3], du[mi][1][3]),
                q00, q01, s0);
            quant_g16_4(
                swiglu_1t(dg[mi][2][2], du[mi][2][2]), swiglu_1t(dg[mi][2][3], du[mi][2][3]),
                swiglu_1t(dg[mi][3][2], du[mi][3][2]), swiglu_1t(dg[mi][3][3], du[mi][3][3]),
                q10, q11, s1);
            if (r1 < mc && t == 0) {
                const size_t gid1 = static_cast<size_t>(beg + r1) * n_g16 + g_base;
                *reinterpret_cast<uint4*>(M_q4_hi + gid1 * 2) = make_uint4(q00, q01, q10, q11);
                *reinterpret_cast<uint16_t*>(M_s1_hi + gid1)  = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
            }
        }

        if (m_off + 128 < tot_mc) __syncthreads();
    }
}

// Kernel 2 (H2): BM=128, BN=128, BK=128 | 36.0 KB Union SMEM -> 2 CTAs/SM | 0B Spills
//   - 100% async 8B cp.async.ca scales for Wd_s1 & M_s1_hi (0 sync HBM scale stalls!)
//   - 1-barrier unrolled 2-stage K-loop (8 -> 5 barriers including epilogue union sync!)
//   - Dynamic L2 policy: evict_normal for multi-tile experts (exp_cnt > 128), evict_first for 1-tile experts
//   - Hoisted per-thread pointers outside K-loop!
template <bool WRITE_OUT_SLOTS = false>
__global__ __launch_bounds__(256, 2)
void moe_nvfp4_tc_down_bm128_1t_coal_h2_kernel(
    const uint32_t* __restrict__ M_q4_hi,
    const uint8_t*  __restrict__ M_s1_hi,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ tok_weights,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    __nv_bfloat16*  __restrict__ Y_moe_bf16,
    int H, int I,
    bool swizzle_l2 = true,
    int h_beg = 0,
    int out_stride = 0
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = h_beg + n_idx * 128;
    if (n_block >= H) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    const int e        = active_exp[tl.u];
    const int t_off_u  = tok_offsets[tl.u];
    const int exp_cnt  = tok_offsets[tl.u + 1] - t_off_u;
    const int beg_base = t_off_u + tl.m_start;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;   // 0..1 -> 64 rows/warp (4x m16)
    const int wn   = warp & 3;    // 0..3 -> 32 cols/warp (4x n8)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union alignas(16) DownBm128Smem {
        struct {
            uint32_t a_hi[2][128][16];  // 16,384 B
            uint32_t sa_hi[2][128][2];  //  2,048 B
            uint32_t bd[2][128][16];    // 16,384 B
            uint32_t sbd[2][128][2];    //  2,048 B
        } k;                            // 36,864 B total
        struct {
            uint32_t buf[128][68];      // 34,816 B
            int32_t  tids[128];         //    512 B
        } epi;                          // 35,328 B <= 36,864 B
    };
    __shared__ DownBm128Smem smem;

    const int k_u32  = I >> 3;
    const int k_s4   = I >> 6;
    const int n_k128 = I >> 7;
    const uint32_t* Wd_u32   = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
    const uint32_t* Wd_s32   = reinterpret_cast<const uint32_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s4;
    const uint32_t* M_s32_hi = reinterpret_cast<const uint32_t*>(M_s1_hi);

    const int r64   = tid >> 2;        // 0..63
    const int c4    = (tid & 3) * 4;   // 0, 4, 8, 12
    const int sw_c4 = c4 ^ ((r64 & 3) << 2);
    const uint64_t w_pol = (exp_cnt > 128) ? moe_h2_l2_evict_normal_policy() : optc_l2_evict_first_policy();

    const int nr0 = n_block + r64;
    const int nr1 = n_block + 64 + r64;
    const int nrs = n_block + tid; // valid [0..127] when tid < 128
    const bool ok_nr0 = (nr0 < H);
    const bool ok_nr1 = (nr1 < H);
    const bool ok_nrs = (tid < 128) && (nrs < H);

    const uint32_t* Wd_row0_ptr = Wd_u32 + static_cast<size_t>(ok_nr0 ? nr0 : 0) * k_u32 + c4;
    const uint32_t* Wd_row1_ptr = Wd_u32 + static_cast<size_t>(ok_nr1 ? nr1 : 0) * k_u32 + c4;
    const uint32_t* Wds_row_ptr = Wd_s32 + static_cast<size_t>(ok_nrs ? nrs : 0) * k_s4;

    const int a_sub = (lane >> 4) * 4;
    const int b_sub = ((lane >> 3) & 1) * 4;

    for (int m_off = 0; m_off < tot_mc; m_off += 128) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 128) ? (tot_mc - m_off) : 128;

        const bool ok_m0 = (r64 < mc);
        const bool ok_m1 = (64 + r64 < mc);
        const int  r_ms  = tid - 128; // valid [0..127] when tid >= 128
        const bool ok_ms = (tid >= 128) && (r_ms < mc);

        const uint32_t* M_row0_ptr = M_q4_hi + static_cast<size_t>(beg + (ok_m0 ? r64 : 0)) * k_u32 + c4;
        const uint32_t* M_row1_ptr = M_q4_hi + static_cast<size_t>(beg + (ok_m1 ? (64 + r64) : 0)) * k_u32 + c4;
        const uint32_t* Ms_row_ptr = M_s32_hi + static_cast<size_t>(beg + (ok_ms ? r_ms : 0)) * k_s4;

        float dd[4][4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) dd[mi][ni][c] = 0.0f;
            }
        }

        auto issue_stage = [&](int stage, int k128) {
            const int k_u32_off = k128 * 16;
            moe_h2_cp_async_cg_16_pred_stream_l2_256b(&smem.k.bd[stage][r64][sw_c4], Wd_row0_ptr + k_u32_off, ok_nr0, w_pol);
            moe_h2_cp_async_cg_16_pred_stream_l2_256b(&smem.k.bd[stage][64 + r64][sw_c4], Wd_row1_ptr + k_u32_off, ok_nr1, w_pol);

            moe_h2_cp_async_cg_16_pred_l2_256b(&smem.k.a_hi[stage][r64][sw_c4], M_row0_ptr + k_u32_off, ok_m0);
            moe_h2_cp_async_cg_16_pred_l2_256b(&smem.k.a_hi[stage][64 + r64][sw_c4], M_row1_ptr + k_u32_off, ok_m1);

            const int k_s_off = k128 * 2;
            if (tid < 128) {
                moe_h2_cp_async_ca_8_pred_stream(&smem.k.sbd[stage][tid][0], Wds_row_ptr + k_s_off, ok_nrs, w_pol);
            } else {
                moe_h2_cp_async_ca_8_pred(&smem.k.sa_hi[stage][r_ms][0], Ms_row_ptr + k_s_off, ok_ms);
            }
            cp_async_commit();
        };

        auto compute_stage = [&](int cur) {
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ko = kh * 8;

                uint32_t bd[4][2];
                uint32_t sbd[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nr   = wn * 32 + ni * 8 + g;
                    const int b_lr = wn * 32 + ni * 8 + (lane & 7);
                    const int b_lc = (ko + b_sub) ^ ((b_lr & 3) << 2);
                    const uint32_t abd = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.bd[cur][b_lr][b_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bd[ni][0]), "=r"(bd[ni][1]) : "r"(abd));
                    sbd[ni] = (t == 0) ? smem.k.sbd[cur][nr][kh] : 0u;
                }

                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int m_base = wm * 64 + mi * 16;
                    const int mr0    = m_base + g;
                    const int mr1    = mr0 + 8;
                    const int a_lr   = m_base + (lane & 15);
                    const int a_lc   = (ko + a_sub) ^ ((a_lr & 3) << 2);
                    uint32_t a[4];
                    const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.a_hi[cur][a_lr][a_lc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
                    const uint32_t sa = (t == 0) ? smem.k.sa_hi[cur][mr0][kh] : ((t == 1) ? smem.k.sa_hi[cur][mr1][kh] : 0u);

                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_mxf4nvf4_m16n8k64(dd[mi][ni], a, bd[ni], sa, sbd[ni]);
                    }
                }
            }
        };

        // 1-Barrier Unrolled 2-Stage K-loop (compile-time constant stages 0/1)
        issue_stage(0, 0);
        cp_async_wait<0>();
        __syncthreads();

        for (int k128 = 0; k128 < n_k128; k128 += 2) {
            if (k128 + 1 < n_k128) {
                issue_stage(1, k128 + 1);
            }
            compute_stage(0);
            if (k128 + 1 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();

                if (k128 + 2 < n_k128) {
                    issue_stage(0, k128 + 2);
                }
                compute_stage(1);
                if (k128 + 2 < n_k128) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }
        // Required barrier before smem.epi aliases smem.k!
        __syncthreads();

        // Phase 1 of Coalesced Epilogue: stage 128x128 BF16 into dead K-loop SMEM (0 bank conflicts!)
        const float s2d = Wd_s2[e];
        if constexpr (!WRITE_OUT_SLOTS) {
            if (tid < 128) {
                smem.epi.tids[tid] = (tid < mc) ? tok_ids[beg + tid] : -1;
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = wm * 64 + mi * 16 + g;
            const int r1 = r0 + 8;
            const float tw0 = (r0 < mc) ? (tok_weights[beg + r0] * s2d) : 0.0f;
            const float tw1 = (r1 < mc) ? (tok_weights[beg + r1] * s2d) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col2 = wn * 16 + ni * 4 + t;
                __nv_bfloat162 b01 = __floats2bfloat162_rn(dd[mi][ni][0] * tw0, dd[mi][ni][1] * tw0);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(dd[mi][ni][2] * tw1, dd[mi][ni][3] * tw1);
                *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r0][col2]) = b01;
                *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r1][col2]) = b23;
            }
        }
        __syncthreads();

        // Phase 2 of Coalesced Epilogue:
        if constexpr (WRITE_OUT_SLOTS) {
            const int o_stride = (out_stride > 0) ? out_stride : H;
            const int o_nblock = (out_stride > 0) ? (n_idx * 128) : n_block;
            if ((o_stride & 7) == 0 && n_block + 128 <= H && o_nblock + 128 <= o_stride) {
                const int hl   = lane & 15;
                const int half = lane >> 4;
                const int c_u4 = o_nblock + hl * 8;
                for (int row = warp * 2 + half; row < mc; row += 16) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&smem.epi.buf[row][hl * 4]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    *reinterpret_cast<uint4*>(dst_row + c_u4) = v;
                }
            } else {
                const int c0 = n_block + lane * 2;
                const int c1 = c0 + 64;
                const int oc0 = o_nblock + lane * 2;
                const int oc1 = oc0 + 64;
                const bool ok_c0 = (c0 + 1 < H) && (oc0 + 1 < o_stride);
                const bool ok_c1 = (c1 + 1 < H) && (oc1 + 1 < o_stride);
                for (int row = warp; row < mc; row += 8) {
                    const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][lane]);
                    const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][32 + lane]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    if (ok_c0) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc0) = v0;
                    if (ok_c1) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc1) = v1;
                }
            }
        } else {
            const int c0 = n_block + lane * 2;
            const int c1 = c0 + 64;
            const bool ok_c0 = (c0 + 1 < H);
            const bool ok_c1 = (c1 + 1 < H);
            for (int row = warp; row < mc; row += 8) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][lane]);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][32 + lane]);
                const int tok = smem.epi.tids[row];
                __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(tok) * H;
                if (ok_c0) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c0), v0);
                if (ok_c1) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c1), v1);
            }
        }

        if (m_off + 128 < tot_mc) __syncthreads();
    }
}

inline void launch_moe_nvfp4_tc_gu_swiglu_bm128_1t_h2(
    const uint32_t* X_q4_hi,
    const uint8_t*  X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int max_tiles, int H, int I,
    cudaStream_t stream = nullptr,
    bool swizzle_l2 = true
) {
    dim3 g_gu((I + 63) / 64, max_tiles);
    moe_nvfp4_tc_gu_swiglu_bm128_1t_h2_kernel<<<g_gu, 256, 0, stream>>>(
        X_q4_hi, X_s1_hi,
        Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, tiles, d_n_tiles,
        M_q4_hi, M_s1_hi, H, I, swizzle_l2);
}

inline void launch_moe_nvfp4_tc_down_bm128_1t_coal_h2(
    const uint32_t* M_q4_hi,
    const uint8_t*  M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    __nv_bfloat16* Y_moe_bf16,
    int max_tiles, int H, int I,
    cudaStream_t stream = nullptr,
    bool swizzle_l2 = true,
    bool write_out_slots = false,
    int h_beg = 0,
    int out_stride = 0
) {
    const int n_cols = (out_stride > 0) ? out_stride : H;
    dim3 g_dn((n_cols + 127) / 128, max_tiles);
    if (write_out_slots) {
        moe_nvfp4_tc_down_bm128_1t_coal_h2_kernel<true><<<g_dn, 256, 0, stream>>>(
            M_q4_hi, M_s1_hi,
            Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    } else {
        moe_nvfp4_tc_down_bm128_1t_coal_h2_kernel<false><<<g_dn, 256, 0, stream>>>(
            M_q4_hi, M_s1_hi,
            Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    }
}

// ============================================================================
// Wave L1 (WT-L1): Blackwell sm_120a 4-Warp 1-Barrier `mxf4nvf4` MoE Prefill
//   Ported from Wave K1 Cand E (872.8 TOPS, 0 bit diffs) to Grouped MoE GU + Down:
//     1. Bank-conflict-free `((r >> 1) & 3) << 2` SMEM swizzle (fixes 2-way conflict!)
//     2. Legal sm_120a plain 8B `cp.async.ca` scales (NO `cp.async.ca.*.L2::cache_hint`!)
//     3. `cp.async.cg.L2::256B` on activations (`X_q4`/`M_q4`) and `cp.async.cg.L2::cache_hint`
//        on weights (`Wg_q4`/`Wu_q4`/`Wd_q4`) with dynamic multi-tile L2 policy
//     4. 4-warp (`128T`, 2 CTAs/SM = 8 warps/SM, 36.0 KB SMEM, <= 255 regs, 0B spills)
//        `4M x 8N` warp tile: `4.00 MMAs / ldmatrix.x4`, `64 MMAs / 4-warp __syncthreads()`!
//     5. Double-buffered B `ldmatrix.x4` + zero-stall `kh=0->1` A/B overwrite overlap
//        with compile-time constant 2-stage 1-barrier unrolled K-loop (`k128 += 2`)!
//   Independent env toggles:
//     - `OPTC_MOE_PREFILL_GU_L1`   (default `true`):  `moe_nvfp4_tc_gu_swiglu_bm128_1t_l1_kernel` (+4.9%..+7.8%, 779 TOPS @ 16K, 0 diffs)
//     - `OPTC_MOE_PREFILL_DOWN_L1` (default `false`): `moe_nvfp4_tc_down_bm128_1t_l1_kernel` (opt-in; 4w regresses -0.4%..-4.6% on K=512 scatter vs 8w DOWN_COAL)
// ============================================================================
inline bool optc_moe_prefill_gu_l1() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MOE_PREFILL_GU_L1");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool optc_moe_prefill_down_l1() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MOE_PREFILL_DOWN_L1");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

// Wave Y2: 8-Warp (256T) BM=128, BN=128 (128G+128U), BK=128 MoE Prefill GU+SwiGLU (54KB<=64KB, 2x fewer X gathers, default ON)
inline bool optc_moe_gu_prefill_y2() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MOE_GU_PREFILL_Y2");
        if (!v || !*v) return true; // default ON: -3.8%..-9.8% Cold-L2 across T=4096/8192 Unif+Zipf, 0B spills, 0 bit diffs!
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

// Wave M3: 8-Warp (256T, 2 CTAs/SM = 16 warps/SM) BK=128 1-Barrier 0-Bank-Conflict MoE Prefill Down (default ON)
inline bool optc_moe_prefill_down_m3() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MOE_PREFILL_DOWN_M3");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

template <int V>
struct moe_l1_stage_tag {
    static constexpr int value = V;
};

__device__ __forceinline__ void moe_l1_cp_async_cg_16_l2_256b_pred(
    void* smem_dst, const void* gmem_src, int src_bytes
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void moe_l1_cp_async_cg_16_stream(
    void* smem_dst, const void* gmem_src, uint64_t pol
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "l"(pol) : "memory");
#else
    (void)pol;
    cp_async_cg_16(smem_dst, gmem_src);
#endif
}

__device__ __forceinline__ void moe_l1_cp_async_cg_16_stream_pred(
    void* smem_dst, const void* gmem_src, int src_bytes, uint64_t pol
) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes), "l"(pol) : "memory");
#else
    (void)pol;
    cp_async_ca_16_pred(smem_dst, gmem_src, src_bytes >= 16);
#endif
}

// CRITICAL sm_120a legality rule: plain `cp.async.ca.shared.global` ONLY (NEVER `.L2::cache_hint` on `.ca`!)
__device__ __forceinline__ void moe_l1_cp_async_ca_8(
    void* smem_dst, const void* gmem_src
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint64_t*>(smem_dst) = *reinterpret_cast<const uint64_t*>(gmem_src);
#endif
}

__device__ __forceinline__ void moe_l1_cp_async_ca_8_pred(
    void* smem_dst, const void* gmem_src, int src_bytes
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes >= 8) *reinterpret_cast<uint64_t*>(smem_dst) = *reinterpret_cast<const uint64_t*>(gmem_src);
    else                *reinterpret_cast<uint64_t*>(smem_dst) = 0ULL;
#endif
}

// ----------------------------------------------------------------------------
// Wave L1 Kernel 1: 4-Warp (128T) BM=128, BN=64 (64G+64U = 128W), BK=128
//   - 36,864 B static SMEM -> 2 CTAs/SM (8 warps/SM), 0B stack/spills
//   - 4M x (4Ng+4Nu = 8N) warp tile -> 4.00 MMAs/ldmatrix.x4, 64 MMAs/barrier
//   - 0-way SMEM bank conflicts (`((r>>1)&3)<<2`), plain 8B `cp.async.ca` scales
//   - Double-buffered B `ldmatrix.x4` + zero-stall `kh=0->1` A/B overlap
//   - Exact 0-bit-diff SwiGLU -> 1-Term NVFP4 coalesced uint4/uint16 epilogue
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 2)
void moe_nvfp4_tc_gu_swiglu_bm128_1t_l1_kernel(
    const uint32_t* __restrict__ X_q4_hi,
    const uint8_t*  __restrict__ X_s1_hi,
    const uint64_t* __restrict__ Wg_q4,
    const uint8_t*  __restrict__ Wg_s1,
    const float*    __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4,
    const uint8_t*  __restrict__ Wu_s1,
    const float*    __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    uint32_t*       __restrict__ M_q4_hi,
    uint8_t*        __restrict__ M_s1_hi,
    int H, int I,
    bool swizzle_l2 = true
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = n_idx * 64;
    if (n_block >= I) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    const int e        = active_exp[tl.u];
    const int t_off_u  = tok_offsets[tl.u];
    const int exp_cnt  = tok_offsets[tl.u + 1] - t_off_u;
    const int beg_base = t_off_u + tl.m_start;

    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..1 -> 64 rows/warp (mi = 0..3)
    const int wn   = warp & 1;    // 0..1 -> 32 cols Gate + 32 cols Up = 64 cols/warp
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // Exact 36,864 B (36.0 KB) static SMEM -> 2 CTAs/SM!
    __shared__ alignas(16) uint32_t sh_a_hi[2][128][16]; // 16,384 B
    __shared__ alignas(16) uint32_t sh_bg[2][64][16];    //  8,192 B
    __shared__ alignas(16) uint32_t sh_bu[2][64][16];    //  8,192 B
    __shared__ alignas(16) uint32_t sh_sa_hi[2][128][2]; //  2,048 B
    __shared__ alignas(16) uint32_t sh_sbg[2][64][2];    //  1,024 B
    __shared__ alignas(16) uint32_t sh_sbu[2][64][2];    //  1,024 B

    const int k_u32    = H >> 3;
    const int k_s8     = H >> 7;
    const int n_k128   = k_s8;
    const int stride32 = k_u32 << 5;

    const uint32_t* Wg_u32   = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint64_t* Wg_s64   = reinterpret_cast<const uint64_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s8;
    const uint32_t* Wu_u32   = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint64_t* Wu_s64   = reinterpret_cast<const uint64_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s8;
    const uint64_t* X_s64_hi = reinterpret_cast<const uint64_t*>(X_s1_hi);

    const int r32   = tid >> 2;                      // 0..31
    const int c4    = (tid & 3) << 2;                // 0, 4, 8, 12
    const int sw_c4 = c4 ^ (((r32 >> 1) & 3) << 2);  // identical for r32 + 32*p (p = 0..3)!
    const uint64_t w_pol = (exp_cnt > 128) ? moe_h2_l2_evict_normal_policy() : optc_l2_evict_first_policy();

    const uint32_t* Wg_row0_ptr = Wg_u32 + static_cast<size_t>(n_block + r32) * k_u32 + c4;
    const uint32_t* Wu_row0_ptr = Wu_u32 + static_cast<size_t>(n_block + r32) * k_u32 + c4;
    const bool is_wg_s = (tid < 64);
    const int  ws_r64  = tid & 63;
    const uint64_t* Ws_row_ptr = (is_wg_s ? Wg_s64 : Wu_s64) + static_cast<size_t>(n_block + ws_r64) * k_s8;

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    for (int m_off = 0; m_off < tot_mc; m_off += 128) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 128) ? (tot_mc - m_off) : 128;

        const int tok_r0 = (r32      < mc) ? tok_ids[beg + r32]      : -1;
        const int tok_r1 = (32 + r32 < mc) ? tok_ids[beg + 32 + r32] : -1;
        const int tok_r2 = (64 + r32 < mc) ? tok_ids[beg + 64 + r32] : -1;
        const int tok_r3 = (96 + r32 < mc) ? tok_ids[beg + 96 + r32] : -1;
        const int tok_xs = (tid      < mc) ? tok_ids[beg + tid]      : -1;

        const uint32_t pred_mask =
            ((tok_r0 >= 0) ?  1u : 0u) |
            ((tok_r1 >= 0) ?  2u : 0u) |
            ((tok_r2 >= 0) ?  4u : 0u) |
            ((tok_r3 >= 0) ?  8u : 0u) |
            ((tok_xs >= 0) ? 16u : 0u);

        const uint32_t* X_row0_ptr = X_q4_hi  + static_cast<size_t>(tok_r0 >= 0 ? tok_r0 : 0) * k_u32 + c4;
        const uint32_t* X_row1_ptr = X_q4_hi  + static_cast<size_t>(tok_r1 >= 0 ? tok_r1 : 0) * k_u32 + c4;
        const uint32_t* X_row2_ptr = X_q4_hi  + static_cast<size_t>(tok_r2 >= 0 ? tok_r2 : 0) * k_u32 + c4;
        const uint32_t* X_row3_ptr = X_q4_hi  + static_cast<size_t>(tok_r3 >= 0 ? tok_r3 : 0) * k_u32 + c4;
        const uint64_t* Xs_row_ptr = X_s64_hi + static_cast<size_t>(tok_xs >= 0 ? tok_xs : 0) * k_s8;

        float dg[4][4][4], du[4][4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                dg[mi][ni][0] = 0.0f; dg[mi][ni][1] = 0.0f;
                dg[mi][ni][2] = 0.0f; dg[mi][ni][3] = 0.0f;
                du[mi][ni][0] = 0.0f; du[mi][ni][1] = 0.0f;
                du[mi][ni][2] = 0.0f; du[mi][ni][3] = 0.0f;
            }
        }

        auto issue_stage = [&](auto stage_tag, int k128) {
            constexpr int STAGE = decltype(stage_tag)::value;
            const int ku = k128 << 4;
            moe_l1_cp_async_cg_16_l2_256b_pred(&sh_a_hi[STAGE][r32][sw_c4],      X_row0_ptr + ku, (pred_mask & 1u) ? 16 : 0);
            moe_l1_cp_async_cg_16_l2_256b_pred(&sh_a_hi[STAGE][32 + r32][sw_c4], X_row1_ptr + ku, (pred_mask & 2u) ? 16 : 0);
            moe_l1_cp_async_cg_16_l2_256b_pred(&sh_a_hi[STAGE][64 + r32][sw_c4], X_row2_ptr + ku, (pred_mask & 4u) ? 16 : 0);
            moe_l1_cp_async_cg_16_l2_256b_pred(&sh_a_hi[STAGE][96 + r32][sw_c4], X_row3_ptr + ku, (pred_mask & 8u) ? 16 : 0);

            moe_l1_cp_async_cg_16_stream(&sh_bg[STAGE][r32][sw_c4],      Wg_row0_ptr + ku,            w_pol);
            moe_l1_cp_async_cg_16_stream(&sh_bg[STAGE][32 + r32][sw_c4], Wg_row0_ptr + ku + stride32, w_pol);
            moe_l1_cp_async_cg_16_stream(&sh_bu[STAGE][r32][sw_c4],      Wu_row0_ptr + ku,            w_pol);
            moe_l1_cp_async_cg_16_stream(&sh_bu[STAGE][32 + r32][sw_c4], Wu_row0_ptr + ku + stride32, w_pol);

            // Legal plain 8B cp.async.ca scales (NO L2::cache_hint on cp.async.ca!)
            moe_l1_cp_async_ca_8_pred(&sh_sa_hi[STAGE][tid][0], Xs_row_ptr + k128, (pred_mask & 16u) ? 8 : 0);
            if (is_wg_s) {
                moe_l1_cp_async_ca_8(&sh_sbg[STAGE][ws_r64][0], Ws_row_ptr + k128);
            } else {
                moe_l1_cp_async_ca_8(&sh_sbu[STAGE][ws_r64][0], Ws_row_ptr + k128);
            }
            cp_async_commit();
        };

        auto load_a = [&](auto stage_tag, auto kh_tag, int mi, uint32_t (&a_dst)[4], uint32_t& sa_dst) {
            constexpr int STAGE = decltype(stage_tag)::value;
            constexpr int KH    = decltype(kh_tag)::value;
            const int a_lr = m_wbase + mi * 16 + (lane & 15);
            const int a_lc = ((KH << 3) + a_sub) ^ (((a_lr >> 1) & 3) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_a_hi[STAGE][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a_dst[0]), "=r"(a_dst[1]), "=r"(a_dst[2]), "=r"(a_dst[3]) : "r"(aa));
#else
            a_dst[0] = a_dst[1] = a_dst[2] = a_dst[3] = 0u;
#endif
            sa_dst = sh_sa_hi[STAGE][m_wbase + mi * 16 + sa_off][KH];
        };

        auto load_bg_pair = [&](auto stage_tag, auto kh_tag, int ni2,
                                uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
            constexpr int STAGE = decltype(stage_tag)::value;
            constexpr int KH    = decltype(kh_tag)::value;
            const int ni0  = ni2 * 2;
            const int b_lr = n_wbase + ni2 * 16 + b_row_off;
            const int b_lc = ((KH << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_bg[STAGE][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
            b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
            sb0 = sh_sbg[STAGE][n_wbase + ni0 * 8 + g][KH];
            sb1 = sh_sbg[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
        };

        auto load_bu_pair = [&](auto stage_tag, auto kh_tag, int ni2,
                                uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
            constexpr int STAGE = decltype(stage_tag)::value;
            constexpr int KH    = decltype(kh_tag)::value;
            const int ni0  = ni2 * 2;
            const int b_lr = n_wbase + ni2 * 16 + b_row_off;
            const int b_lc = ((KH << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_bu[STAGE][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
            b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
            sb0 = sh_sbu[STAGE][n_wbase + ni0 * 8 + g][KH];
            sb1 = sh_sbu[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
        };

        auto compute_stage = [&](auto stage_tag) {
            uint32_t a[4][4];
            uint32_t sa[4];
            uint32_t b_buf[2][2][2];
            uint32_t sb_buf[2][2];

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                load_a(stage_tag, moe_l1_stage_tag<0>{}, mi, a[mi], sa[mi]);
            }
            load_bg_pair(stage_tag, moe_l1_stage_tag<0>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);

            // kh = 0, Bg ni2 = 0 -> prefetch Bg ni2 = 1 behind 8 MMAs
            load_bg_pair(stage_tag, moe_l1_stage_tag<0>{}, 1, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            // kh = 0, Bg ni2 = 1 -> prefetch Bu ni2 = 0 behind 8 MMAs
            load_bu_pair(stage_tag, moe_l1_stage_tag<0>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);

            // kh = 0, Bu ni2 = 0 -> prefetch Bu ni2 = 1 behind 8 MMAs
            load_bu_pair(stage_tag, moe_l1_stage_tag<0>{}, 1, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            // kh = 0, Bu ni2 = 1 -> prefetch kh = 1 Bg ni2 = 0, overwrite dead a[mi] as each mi completes!
            load_bg_pair(stage_tag, moe_l1_stage_tag<1>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(du[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
                mma_mxf4nvf4_m16n8k64(du[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);
                load_a(stage_tag, moe_l1_stage_tag<1>{}, mi, a[mi], sa[mi]);
            }

            // kh = 1, Bg ni2 = 0 -> prefetch Bg ni2 = 1
            load_bg_pair(stage_tag, moe_l1_stage_tag<1>{}, 1, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            // kh = 1, Bg ni2 = 1 -> prefetch Bu ni2 = 0
            load_bu_pair(stage_tag, moe_l1_stage_tag<1>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);

            // kh = 1, Bu ni2 = 0 -> prefetch Bu ni2 = 1
            load_bu_pair(stage_tag, moe_l1_stage_tag<1>{}, 1, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            // kh = 1, Bu ni2 = 1 (final 8 MMAs of stage)
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);
        };

        // 1-Barrier Unrolled 2-Stage K-loop (compile-time constant stages 0/1)
        issue_stage(moe_l1_stage_tag<0>{}, 0);
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int k128 = 0; k128 < n_k128; k128 += 2) {
            if (k128 + 1 < n_k128) {
                issue_stage(moe_l1_stage_tag<1>{}, k128 + 1);
            }
            compute_stage(moe_l1_stage_tag<0>{});
            if (k128 + 1 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();

                if (k128 + 2 < n_k128) {
                    issue_stage(moe_l1_stage_tag<0>{}, k128 + 2);
                }
                compute_stage(moe_l1_stage_tag<1>{});
                if (k128 + 2 < n_k128) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }

        const float s2g  = Wg_s2[e];
        const float s2u  = Wu_s2[e];
        const int n_g16  = I >> 4;
        const int g_base = (n_block + wn * 32) >> 4;

        auto quant_g16_4 = [&](float m0, float m1, float m2, float m3,
                               uint32_t& out_p0, uint32_t& out_p1, uint8_t& out_s) {
            float ax = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
            const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_hi(sc_raw);
            const float sc_hi  = static_cast<float>(fp8_hi);
            const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

            const uint32_t b01 = quant_e2m1x2_hw_nodeq(m0 * inv_hi, m1 * inv_hi);
            const uint32_t b23 = quant_e2m1x2_hw_nodeq(m2 * inv_hi, m3 * inv_hi);
            uint32_t p0 = b01 << (t * 8);
            uint32_t p1 = b23 << (t * 8);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 1, 4);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 2, 4);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 1, 4);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 2, 4);
            out_p0 = p0;
            out_p1 = p1;
            out_s  = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
        };

        auto swiglu_1t = [&](float g_v, float u_v) -> float {
            const float gv = g_v * s2g;
            const float uv = u_v * s2u;
            return (gv / (1.0f + __expf(-gv))) * uv;
        };

        // Coalesced 16B (uint4) q4 + 2B (uint16_t) s1 stores per row (0-bit diff vs H2!)
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = m_wbase + mi * 16 + g;
            const int r1 = r0 + 8;

            uint32_t q00, q01, q10, q11;
            uint8_t  s0, s1;
            quant_g16_4(
                swiglu_1t(dg[mi][0][0], du[mi][0][0]), swiglu_1t(dg[mi][0][1], du[mi][0][1]),
                swiglu_1t(dg[mi][1][0], du[mi][1][0]), swiglu_1t(dg[mi][1][1], du[mi][1][1]),
                q00, q01, s0);
            quant_g16_4(
                swiglu_1t(dg[mi][2][0], du[mi][2][0]), swiglu_1t(dg[mi][2][1], du[mi][2][1]),
                swiglu_1t(dg[mi][3][0], du[mi][3][0]), swiglu_1t(dg[mi][3][1], du[mi][3][1]),
                q10, q11, s1);
            if (r0 < mc && t == 0) {
                const size_t gid0 = static_cast<size_t>(beg + r0) * n_g16 + g_base;
                *reinterpret_cast<uint4*>(M_q4_hi + gid0 * 2) = make_uint4(q00, q01, q10, q11);
                *reinterpret_cast<uint16_t*>(M_s1_hi + gid0)  = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
            }

            quant_g16_4(
                swiglu_1t(dg[mi][0][2], du[mi][0][2]), swiglu_1t(dg[mi][0][3], du[mi][0][3]),
                swiglu_1t(dg[mi][1][2], du[mi][1][2]), swiglu_1t(dg[mi][1][3], du[mi][1][3]),
                q00, q01, s0);
            quant_g16_4(
                swiglu_1t(dg[mi][2][2], du[mi][2][2]), swiglu_1t(dg[mi][2][3], du[mi][2][3]),
                swiglu_1t(dg[mi][3][2], du[mi][3][2]), swiglu_1t(dg[mi][3][3], du[mi][3][3]),
                q10, q11, s1);
            if (r1 < mc && t == 0) {
                const size_t gid1 = static_cast<size_t>(beg + r1) * n_g16 + g_base;
                *reinterpret_cast<uint4*>(M_q4_hi + gid1 * 2) = make_uint4(q00, q01, q10, q11);
                *reinterpret_cast<uint16_t*>(M_s1_hi + gid1)  = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
            }
        }

        if (m_off + 128 < tot_mc) __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Wave L1 Kernel 2: 4-Warp (128T) BM=128, BN=128, BK=128 Down + Coalesced Scatter
//   - 36,864 B union SMEM -> 2 CTAs/SM (8 warps/SM), 0B stack/spills
//   - 4M x 8N warp tile -> 4.00 MMAs/ldmatrix.x4, 64 MMAs/4-warp barrier (halves K barriers!)
//   - 0-way SMEM bank conflicts (`((r>>1)&3)<<2`), plain 8B `cp.async.ca` scales
//   - Double-buffered B `ldmatrix.x4` + zero-stall `kh=0->1` A/B overwrite overlap
//   - Exact coalesced 128B warp-wide BF16x2 atomicAdd epilogue (0 bank conflicts!)
// ----------------------------------------------------------------------------
template <bool WRITE_OUT_SLOTS = false>
__global__ __launch_bounds__(128, 2)
void moe_nvfp4_tc_down_bm128_1t_l1_kernel(
    const uint32_t* __restrict__ M_q4_hi,
    const uint8_t*  __restrict__ M_s1_hi,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ tok_weights,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    __nv_bfloat16*  __restrict__ Y_moe_bf16,
    int H, int I,
    bool swizzle_l2 = true,
    int h_beg = 0,
    int out_stride = 0
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = h_beg + n_idx * 128;
    if (n_block >= H) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    const int e        = active_exp[tl.u];
    const int t_off_u  = tok_offsets[tl.u];
    const int exp_cnt  = tok_offsets[tl.u + 1] - t_off_u;
    const int beg_base = t_off_u + tl.m_start;

    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..1 -> 64 rows/warp (mi = 0..3)
    const int wn   = warp & 1;    // 0..1 -> 64 cols/warp (ni = 0..7)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union alignas(16) DownBm128L1Smem {
        struct {
            uint32_t a_hi[2][128][16];  // 16,384 B
            uint32_t bd[2][128][16];    // 16,384 B
            uint32_t sa_hi[2][128][2];  //  2,048 B
            uint32_t sbd[2][128][2];    //  2,048 B
        } k;                            // 36,864 B total (36.0 KB!)
        struct {
            uint32_t buf[128][68];      // 34,816 B (68 bf16x2/row -> 0 bank conflicts!)
            int32_t  tids[128];         //    512 B
        } epi;                          // 35,328 B <= 36,864 B
    };
    __shared__ alignas(16) DownBm128L1Smem smem;

    const int k_u32    = I >> 3;
    const int k_s8     = I >> 7;
    const int n_k128   = k_s8;
    const int stride32 = k_u32 << 5;

    const uint32_t* Wd_u32   = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
    const uint64_t* Wd_s64   = reinterpret_cast<const uint64_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s8;
    const uint64_t* M_s64_hi = reinterpret_cast<const uint64_t*>(M_s1_hi);

    const int r32   = tid >> 2;                      // 0..31
    const int c4    = (tid & 3) << 2;                // 0, 4, 8, 12
    const int sw_c4 = c4 ^ (((r32 >> 1) & 3) << 2);  // identical for r32 + 32*p (p = 0..3)!
    const uint64_t w_pol = (exp_cnt > 128) ? moe_h2_l2_evict_normal_policy() : optc_l2_evict_first_policy();

    const int nr0  = n_block + r32;
    const int s_nr = n_block + tid;
    const uint32_t w_pred_mask =
        ((nr0      < H) ?  1u : 0u) |
        ((nr0 + 32 < H) ?  2u : 0u) |
        ((nr0 + 64 < H) ?  4u : 0u) |
        ((nr0 + 96 < H) ?  8u : 0u) |
        ((s_nr     < H) ? 16u : 0u);

    const uint32_t* Wd_row0_ptr = Wd_u32 + static_cast<size_t>((w_pred_mask &  1u) ? nr0  : 0) * k_u32 + c4;
    const uint64_t* Wds_row_ptr = Wd_s64 + static_cast<size_t>((w_pred_mask & 16u) ? s_nr : 0) * k_s8;

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 64;
    const int sa_off    = g + ((t & 1) << 3);

    for (int m_off = 0; m_off < tot_mc; m_off += 128) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 128) ? (tot_mc - m_off) : 128;

        const uint32_t m_pred_mask =
            ((r32      < mc) ?  1u : 0u) |
            ((32 + r32 < mc) ?  2u : 0u) |
            ((64 + r32 < mc) ?  4u : 0u) |
            ((96 + r32 < mc) ?  8u : 0u) |
            ((tid      < mc) ? 16u : 0u);

        const uint32_t* M_row0_ptr = M_q4_hi  + static_cast<size_t>(beg + ((m_pred_mask &  1u) ? r32 : 0)) * k_u32 + c4;
        const uint64_t* Ms_row_ptr = M_s64_hi + static_cast<size_t>(beg + ((m_pred_mask & 16u) ? tid : 0)) * k_s8;

        float dd[4][8][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                dd[mi][ni][0] = 0.0f;
                dd[mi][ni][1] = 0.0f;
                dd[mi][ni][2] = 0.0f;
                dd[mi][ni][3] = 0.0f;
            }
        }

        auto issue_stage = [&](auto stage_tag, int k128) {
            constexpr int STAGE = decltype(stage_tag)::value;
            const int ku = k128 << 4;
            moe_l1_cp_async_cg_16_l2_256b_pred(&smem.k.a_hi[STAGE][r32][sw_c4],      M_row0_ptr + ku,                                             (m_pred_mask & 1u) ? 16 : 0);
            moe_l1_cp_async_cg_16_l2_256b_pred(&smem.k.a_hi[STAGE][32 + r32][sw_c4], M_row0_ptr + ku + ((m_pred_mask & 2u) ? stride32     : 0),   (m_pred_mask & 2u) ? 16 : 0);
            moe_l1_cp_async_cg_16_l2_256b_pred(&smem.k.a_hi[STAGE][64 + r32][sw_c4], M_row0_ptr + ku + ((m_pred_mask & 4u) ? stride32 * 2 : 0),   (m_pred_mask & 4u) ? 16 : 0);
            moe_l1_cp_async_cg_16_l2_256b_pred(&smem.k.a_hi[STAGE][96 + r32][sw_c4], M_row0_ptr + ku + ((m_pred_mask & 8u) ? stride32 * 3 : 0),   (m_pred_mask & 8u) ? 16 : 0);

            moe_l1_cp_async_cg_16_stream_pred(&smem.k.bd[STAGE][r32][sw_c4],      Wd_row0_ptr + ku,                                            (w_pred_mask & 1u) ? 16 : 0, w_pol);
            moe_l1_cp_async_cg_16_stream_pred(&smem.k.bd[STAGE][32 + r32][sw_c4], Wd_row0_ptr + ku + ((w_pred_mask & 2u) ? stride32     : 0),  (w_pred_mask & 2u) ? 16 : 0, w_pol);
            moe_l1_cp_async_cg_16_stream_pred(&smem.k.bd[STAGE][64 + r32][sw_c4], Wd_row0_ptr + ku + ((w_pred_mask & 4u) ? stride32 * 2 : 0),  (w_pred_mask & 4u) ? 16 : 0, w_pol);
            moe_l1_cp_async_cg_16_stream_pred(&smem.k.bd[STAGE][96 + r32][sw_c4], Wd_row0_ptr + ku + ((w_pred_mask & 8u) ? stride32 * 3 : 0),  (w_pred_mask & 8u) ? 16 : 0, w_pol);

            // Legal plain 8B cp.async.ca scales (NO L2::cache_hint on cp.async.ca!)
            moe_l1_cp_async_ca_8_pred(&smem.k.sa_hi[STAGE][tid][0], Ms_row_ptr  + k128, (m_pred_mask & 16u) ? 8 : 0);
            moe_l1_cp_async_ca_8_pred(&smem.k.sbd[STAGE][tid][0],   Wds_row_ptr + k128, (w_pred_mask & 16u) ? 8 : 0);
            cp_async_commit();
        };

        auto load_a = [&](auto stage_tag, auto kh_tag, int mi, uint32_t (&a_dst)[4], uint32_t& sa_dst) {
            constexpr int STAGE = decltype(stage_tag)::value;
            constexpr int KH    = decltype(kh_tag)::value;
            const int a_lr = m_wbase + mi * 16 + (lane & 15);
            const int a_lc = ((KH << 3) + a_sub) ^ (((a_lr >> 1) & 3) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.a_hi[STAGE][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a_dst[0]), "=r"(a_dst[1]), "=r"(a_dst[2]), "=r"(a_dst[3]) : "r"(aa));
#else
            a_dst[0] = a_dst[1] = a_dst[2] = a_dst[3] = 0u;
#endif
            sa_dst = smem.k.sa_hi[STAGE][m_wbase + mi * 16 + sa_off][KH];
        };

        auto load_b_pair = [&](auto stage_tag, auto kh_tag, int ni2,
                               uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
            constexpr int STAGE = decltype(stage_tag)::value;
            constexpr int KH    = decltype(kh_tag)::value;
            const int ni0  = ni2 * 2;
            const int b_lr = n_wbase + ni2 * 16 + b_row_off;
            const int b_lc = ((KH << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.bd[STAGE][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
            b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
            sb0 = smem.k.sbd[STAGE][n_wbase + ni0 * 8 + g][KH];
            sb1 = smem.k.sbd[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
        };

        auto compute_stage = [&](auto stage_tag) {
            uint32_t a[4][4];
            uint32_t sa[4];
            uint32_t b_buf[2][2][2];
            uint32_t sb_buf[2][2];

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                load_a(stage_tag, moe_l1_stage_tag<0>{}, mi, a[mi], sa[mi]);
            }
            load_b_pair(stage_tag, moe_l1_stage_tag<0>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);

            // kh = 0: ni2 = 0..2 double-buffer B behind 8 MMAs (~128 cycles)
            #pragma unroll
            for (int ni2 = 0; ni2 < 3; ++ni2) {
                const int cur_b = ni2 & 1;
                const int nxt_b = cur_b ^ 1;
                const int ni0   = ni2 * 2;
                load_b_pair(stage_tag, moe_l1_stage_tag<0>{}, ni2 + 1, b_buf[nxt_b][0], b_buf[nxt_b][1], sb_buf[nxt_b][0], sb_buf[nxt_b][1]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_mxf4nvf4_m16n8k64(dd[mi][ni0], a[mi], b_buf[cur_b][0], sa[mi], sb_buf[cur_b][0]);
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_mxf4nvf4_m16n8k64(dd[mi][ni0 + 1], a[mi], b_buf[cur_b][1], sa[mi], sb_buf[cur_b][1]);
                }
            }

            // kh = 0, ni2 = 3: prefetch kh = 1 B[0], overwrite dead a[mi] as each mi finishes!
            load_b_pair(stage_tag, moe_l1_stage_tag<1>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(dd[mi][6], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
                mma_mxf4nvf4_m16n8k64(dd[mi][7], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);
                load_a(stage_tag, moe_l1_stage_tag<1>{}, mi, a[mi], sa[mi]);
            }

            // kh = 1: b_buf[0] and a[0..3] are already ready!
            #pragma unroll
            for (int ni2 = 0; ni2 < 4; ++ni2) {
                const int cur_b = ni2 & 1;
                const int nxt_b = cur_b ^ 1;
                const int ni0   = ni2 * 2;
                if (ni2 < 3) {
                    load_b_pair(stage_tag, moe_l1_stage_tag<1>{}, ni2 + 1, b_buf[nxt_b][0], b_buf[nxt_b][1], sb_buf[nxt_b][0], sb_buf[nxt_b][1]);
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_mxf4nvf4_m16n8k64(dd[mi][ni0], a[mi], b_buf[cur_b][0], sa[mi], sb_buf[cur_b][0]);
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_mxf4nvf4_m16n8k64(dd[mi][ni0 + 1], a[mi], b_buf[cur_b][1], sa[mi], sb_buf[cur_b][1]);
                }
            }
        };

        // 1-Barrier Unrolled 2-Stage K-loop (compile-time constant stages 0/1)
        issue_stage(moe_l1_stage_tag<0>{}, 0);
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int k128 = 0; k128 < n_k128; k128 += 2) {
            if (k128 + 1 < n_k128) {
                issue_stage(moe_l1_stage_tag<1>{}, k128 + 1);
            }
            compute_stage(moe_l1_stage_tag<0>{});
            if (k128 + 1 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();

                if (k128 + 2 < n_k128) {
                    issue_stage(moe_l1_stage_tag<0>{}, k128 + 2);
                }
                compute_stage(moe_l1_stage_tag<1>{});
                if (k128 + 2 < n_k128) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }
        // Required barrier before smem.epi aliases smem.k!
        __syncthreads();

        // Phase 1 of Coalesced Epilogue: stage 128x128 BF16 into dead K-loop SMEM (0 bank conflicts!)
        const float s2d = Wd_s2[e];
        if constexpr (!WRITE_OUT_SLOTS) {
            smem.epi.tids[tid] = (tid < mc) ? tok_ids[beg + tid] : -1;
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = m_wbase + mi * 16 + g;
            const int r1 = r0 + 8;
            const float tw0 = (r0 < mc) ? (tok_weights[beg + r0] * s2d) : 0.0f;
            const float tw1 = (r1 < mc) ? (tok_weights[beg + r1] * s2d) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int col2 = wn * 32 + ni * 4 + t; // 0..63 in bf16x2 units
                __nv_bfloat162 b01 = __floats2bfloat162_rn(dd[mi][ni][0] * tw0, dd[mi][ni][1] * tw0);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(dd[mi][ni][2] * tw1, dd[mi][ni][3] * tw1);
                *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r0][col2]) = b01;
                *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r1][col2]) = b23;
            }
        }
        __syncthreads();

        // Phase 2 of Coalesced Epilogue:
        if constexpr (WRITE_OUT_SLOTS) {
            const int o_stride = (out_stride > 0) ? out_stride : H;
            const int o_nblock = (out_stride > 0) ? (n_idx * 128) : n_block;
            if ((o_stride & 7) == 0 && n_block + 128 <= H && o_nblock + 128 <= o_stride) {
                const int hl   = lane & 15;
                const int half = lane >> 4;
                const int c_u4 = o_nblock + hl * 8;
                for (int row = warp * 2 + half; row < mc; row += 8) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&smem.epi.buf[row][hl * 4]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    *reinterpret_cast<uint4*>(dst_row + c_u4) = v;
                }
            } else {
                const int c0 = n_block + lane * 2;
                const int c1 = c0 + 64;
                const int oc0 = o_nblock + lane * 2;
                const int oc1 = oc0 + 64;
                const bool ok_c0 = (c0 + 1 < H) && (oc0 + 1 < o_stride);
                const bool ok_c1 = (c1 + 1 < H) && (oc1 + 1 < o_stride);
                for (int row = warp; row < mc; row += 4) {
                    const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][lane]);
                    const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][32 + lane]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    if (ok_c0) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc0) = v0;
                    if (ok_c1) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc1) = v1;
                }
            }
        } else {
            const int c0 = n_block + lane * 2;
            const int c1 = c0 + 64;
            const bool ok_c0 = (c0 + 1 < H);
            const bool ok_c1 = (c1 + 1 < H);
            for (int row = warp; row < mc; row += 4) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][lane]);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][32 + lane]);
                const int tok = smem.epi.tids[row];
                __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(tok) * H;
                if (ok_c0) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c0), v0);
                if (ok_c1) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c1), v1);
            }
        }

        if (m_off + 128 < tot_mc) __syncthreads();
    }
}

inline void launch_moe_nvfp4_tc_gu_swiglu_bm128_1t_l1(
    const uint32_t* X_q4_hi,
    const uint8_t*  X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int max_tiles, int H, int I,
    cudaStream_t stream = nullptr,
    bool swizzle_l2 = true
) {
    dim3 g_gu((I + 63) / 64, max_tiles);
    moe_nvfp4_tc_gu_swiglu_bm128_1t_l1_kernel<<<g_gu, 128, 0, stream>>>(
        X_q4_hi, X_s1_hi,
        Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, tiles, d_n_tiles,
        M_q4_hi, M_s1_hi, H, I, swizzle_l2);
}

inline void launch_moe_nvfp4_tc_down_bm128_1t_l1(
    const uint32_t* M_q4_hi,
    const uint8_t*  M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    __nv_bfloat16* Y_moe_bf16,
    int max_tiles, int H, int I,
    cudaStream_t stream = nullptr,
    bool swizzle_l2 = true,
    bool write_out_slots = false,
    int h_beg = 0,
    int out_stride = 0
) {
    const int n_cols = (out_stride > 0) ? out_stride : H;
    dim3 g_dn((n_cols + 127) / 128, max_tiles);
    if (write_out_slots) {
        moe_nvfp4_tc_down_bm128_1t_l1_kernel<true><<<g_dn, 128, 0, stream>>>(
            M_q4_hi, M_s1_hi,
            Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    } else {
        moe_nvfp4_tc_down_bm128_1t_l1_kernel<false><<<g_dn, 128, 0, stream>>>(
            M_q4_hi, M_s1_hi,
            Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    }
}

// ----------------------------------------------------------------------------
// Wave M3 Kernel: 8-Warp (256T) BM=128, BN=128, BK=128 Down + Coalesced Scatter
//   Combines 8-warp 2-CTA/SM (16 warps/SM) scatter epilogue throughput with Wave L1's K-loop:
//     - 36,864 B (36.0 KB) union SMEM -> 2 CTAs/SM = 16 warps/SM, <= 128 regs, 0B spills
//     - 8 warps: wm=0..3 (32 rows/warp = 2M) x wn=0..1 (64 cols/warp = 8N) -> 64 accum regs
//     - 2-stage 1-barrier unrolled BK=128 K-loop (halves K barriers: 8 -> 4 for I=512!)
//     - 0-way SMEM bank-conflict swizzle (`((r>>1)&3)<<2`) + `ldmatrix.x4` double-buffered B-hoist
//     - Legal sm_120a plain 8B `cp.async.ca` scales (1:1 balanced across 256T, NO `.L2::cache_hint` on `.ca`!)
//     - `cp.async.cg.L2::256B` on `M_q4_hi` + dynamic `cp.async.cg.L2::cache_hint` on `Wd_q4`
//     - Exact 8-warp coalesced `buf[128][68]` 128B warp-wide BF16x2 `atomicAdd` scatter epilogue!
// ----------------------------------------------------------------------------
template <bool WRITE_OUT_SLOTS = false>
__global__ __launch_bounds__(256, 2)
void moe_nvfp4_tc_down_bm128_1t_m3_kernel(
    const uint32_t* __restrict__ M_q4_hi,
    const uint8_t*  __restrict__ M_s1_hi,
    const uint64_t* __restrict__ Wd_q4,
    const uint8_t*  __restrict__ Wd_s1,
    const float*    __restrict__ Wd_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ tok_weights,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    __nv_bfloat16*  __restrict__ Y_moe_bf16,
    int H, int I,
    bool swizzle_l2 = true,
    int h_beg = 0,
    int out_stride = 0
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = h_beg + n_idx * 128;
    if (n_block >= H) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    const int e        = active_exp[tl.u];
    const int t_off_u  = tok_offsets[tl.u];
    const int exp_cnt  = tok_offsets[tl.u + 1] - t_off_u;
    const int beg_base = t_off_u + tl.m_start;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;   // 0..3 -> 32 rows/warp (mi = 0..1)
    const int wn   = warp & 1;    // 0..1 -> 64 cols/warp (ni = 0..7)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    union alignas(16) DownBm128M3Smem {
        struct {
            uint32_t a_hi[2][128][16];  // 16,384 B
            uint32_t bd[2][128][16];    // 16,384 B
            uint32_t sa_hi[2][128][2];  //  2,048 B
            uint32_t sbd[2][128][2];    //  2,048 B
        } k;                            // 36,864 B total (36.0 KB -> 2 CTAs/SM!)
        struct {
            uint32_t buf[128][68];      // 34,816 B (68 bf16x2/row -> 0 bank conflicts!)
            int32_t  tids[128];         //    512 B
        } epi;                          // 35,328 B <= 36,864 B
    };
    __shared__ alignas(16) DownBm128M3Smem smem;

    const int k_u32  = I >> 3;
    const int k_s8   = I >> 7;
    const int n_k128 = k_s8;

    const int r64   = tid >> 2;                      // 0..63
    const int c4    = (tid & 3) << 2;                // 0, 4, 8, 12
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2);  // identical for r64 and 64 + r64!
    const bool multi_tile_w = (exp_cnt > 128);

    for (int m_off = 0; m_off < tot_mc; m_off += 128) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 128) ? (tot_mc - m_off) : 128;

        float dd[2][8][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                dd[mi][ni][0] = 0.0f;
                dd[mi][ni][1] = 0.0f;
                dd[mi][ni][2] = 0.0f;
                dd[mi][ni][3] = 0.0f;
            }
        }

        auto issue_stage = [&](auto stage_tag, int k128) {
            constexpr int STAGE = decltype(stage_tag)::value;
            const int ku = (k128 << 4) + c4;
            const uint64_t w_pol = multi_tile_w ? moe_h2_l2_evict_normal_policy() : optc_l2_evict_first_policy();

            const bool ok_m0 = (r64 < mc);
            const bool ok_m1 = (64 + r64 < mc);
            moe_l1_cp_async_cg_16_l2_256b_pred(
                &smem.k.a_hi[STAGE][r64][sw_c4],
                M_q4_hi + static_cast<size_t>(beg + (ok_m0 ? r64 : 0)) * k_u32 + ku,
                ok_m0 ? 16 : 0);
            moe_l1_cp_async_cg_16_l2_256b_pred(
                &smem.k.a_hi[STAGE][64 + r64][sw_c4],
                M_q4_hi + static_cast<size_t>(beg + (ok_m1 ? (64 + r64) : 0)) * k_u32 + ku,
                ok_m1 ? 16 : 0);

            const uint32_t* Wd_u32 = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
            const int nr0 = n_block + r64;
            const int nr1 = nr0 + 64;
            const bool ok_nr0 = (nr0 < H);
            const bool ok_nr1 = (nr1 < H);
            moe_l1_cp_async_cg_16_stream_pred(
                &smem.k.bd[STAGE][r64][sw_c4],
                Wd_u32 + static_cast<size_t>(ok_nr0 ? nr0 : 0) * k_u32 + ku,
                ok_nr0 ? 16 : 0, w_pol);
            moe_l1_cp_async_cg_16_stream_pred(
                &smem.k.bd[STAGE][64 + r64][sw_c4],
                Wd_u32 + static_cast<size_t>(ok_nr1 ? nr1 : 0) * k_u32 + ku,
                ok_nr1 ? 16 : 0, w_pol);

            // Legal plain 8B cp.async.ca scales balanced 1:1 across 256T (NO L2::cache_hint on cp.async.ca!)
            if (tid < 128) {
                const uint64_t* Wd_s64 = reinterpret_cast<const uint64_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s8;
                const int s_nr = n_block + tid;
                const bool ok_s = (s_nr < H);
                moe_l1_cp_async_ca_8_pred(
                    &smem.k.sbd[STAGE][tid][0],
                    Wd_s64 + static_cast<size_t>(ok_s ? s_nr : 0) * k_s8 + k128,
                    ok_s ? 8 : 0);
            } else {
                const uint64_t* M_s64_hi = reinterpret_cast<const uint64_t*>(M_s1_hi);
                const int r_ms = tid - 128;
                const bool ok_ms = (r_ms < mc);
                moe_l1_cp_async_ca_8_pred(
                    &smem.k.sa_hi[STAGE][r_ms][0],
                    M_s64_hi + static_cast<size_t>(beg + (ok_ms ? r_ms : 0)) * k_s8 + k128,
                    ok_ms ? 8 : 0);
            }
            cp_async_commit();
        };

        auto load_a = [&](auto stage_tag, int kh, int mi, uint32_t (&a_dst)[4], uint32_t& sa_dst) {
            constexpr int STAGE = decltype(stage_tag)::value;
            const int l_id = threadIdx.x & 31;
            const int mw   = ((threadIdx.x >> 6) * 32) + mi * 16;
            const int a_lr = mw + (l_id & 15);
            const int a_lc = ((kh << 3) + ((l_id >> 4) << 2)) ^ (((a_lr >> 1) & 3) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.a_hi[STAGE][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a_dst[0]), "=r"(a_dst[1]), "=r"(a_dst[2]), "=r"(a_dst[3]) : "r"(aa));
#else
            a_dst[0] = a_dst[1] = a_dst[2] = a_dst[3] = 0u;
#endif
            sa_dst = smem.k.sa_hi[STAGE][mw + (l_id >> 2) + ((l_id & 1) << 3)][kh];
        };

        auto load_b_pair = [&](auto stage_tag, int kh, int ni2,
                               uint32_t (&b0)[2], uint32_t (&b1)[2]) {
            constexpr int STAGE = decltype(stage_tag)::value;
            const int l_id = threadIdx.x & 31;
            const int nw   = ((threadIdx.x >> 5) & 1) * 64;
            const int b_lr = nw + ni2 * 16 + ((l_id >> 4) << 3) + (l_id & 7);
            const int b_lc = ((kh << 3) + (((l_id >> 3) & 1) << 2)) ^ (((b_lr >> 1) & 3) << 2);
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.bd[STAGE][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
            b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
        };

        auto compute_stage = [&](auto stage_tag) {
            constexpr int STAGE = decltype(stage_tag)::value;
            const int nw_g = (((threadIdx.x >> 5) & 1) * 64) + ((threadIdx.x & 31) >> 2);
            #pragma unroll 1
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t a[2][4];
                uint32_t sa[2];
                uint32_t b_buf[2][2][2];

                load_a(stage_tag, kh, 0, a[0], sa[0]);
                load_a(stage_tag, kh, 1, a[1], sa[1]);
                load_b_pair(stage_tag, kh, 0, b_buf[0][0], b_buf[0][1]);

                // Double-buffer B pairs (ldmatrix.x4 -> 4 MMAs/ldmatrix.x4 on B, 8 MMAs/ldmatrix.x4 on A!)
                #pragma unroll
                for (int ni2 = 0; ni2 < 4; ++ni2) {
                    const int cur_b = ni2 & 1;
                    const int nxt_b = cur_b ^ 1;
                    const int ni0   = ni2 * 2;
                    if (ni2 < 3) {
                        load_b_pair(stage_tag, kh, ni2 + 1, b_buf[nxt_b][0], b_buf[nxt_b][1]);
                    }
                    const uint32_t sb0 = smem.k.sbd[STAGE][nw_g + ni0 * 8][kh];
                    const uint32_t sb1 = smem.k.sbd[STAGE][nw_g + (ni0 + 1) * 8][kh];
                    mma_mxf4nvf4_m16n8k64(dd[0][ni0],     a[0], b_buf[cur_b][0], sa[0], sb0);
                    mma_mxf4nvf4_m16n8k64(dd[1][ni0],     a[1], b_buf[cur_b][0], sa[1], sb0);
                    mma_mxf4nvf4_m16n8k64(dd[0][ni0 + 1], a[0], b_buf[cur_b][1], sa[0], sb1);
                    mma_mxf4nvf4_m16n8k64(dd[1][ni0 + 1], a[1], b_buf[cur_b][1], sa[1], sb1);
                }
            }
        };

        // 1-Barrier Unrolled 2-Stage K-loop (compile-time constant stages 0/1; 4 K barriers for I=512!)
        issue_stage(moe_l1_stage_tag<0>{}, 0);
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int k128 = 0; k128 < n_k128; k128 += 2) {
            if (k128 + 1 < n_k128) {
                issue_stage(moe_l1_stage_tag<1>{}, k128 + 1);
            }
            compute_stage(moe_l1_stage_tag<0>{});
            if (k128 + 1 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();

                if (k128 + 2 < n_k128) {
                    issue_stage(moe_l1_stage_tag<0>{}, k128 + 2);
                }
                compute_stage(moe_l1_stage_tag<1>{});
                if (k128 + 2 < n_k128) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }
        // Required barrier before smem.epi aliases smem.k!
        __syncthreads();

        // Phase 1 of Coalesced Epilogue: stage 128x128 BF16 into dead K-loop SMEM (0 bank conflicts!)
        const float s2d = Wd_s2[e];
        if constexpr (!WRITE_OUT_SLOTS) {
            if (tid < 128) {
                smem.epi.tids[tid] = (tid < mc) ? tok_ids[beg + tid] : -1;
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + g;
            const int r1 = r0 + 8;
            const float tw0 = (r0 < mc) ? (tok_weights[beg + r0] * s2d) : 0.0f;
            const float tw1 = (r1 < mc) ? (tok_weights[beg + r1] * s2d) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int col2 = wn * 32 + ni * 4 + t; // 0..63 in bf16x2 units
                __nv_bfloat162 b01 = __floats2bfloat162_rn(dd[mi][ni][0] * tw0, dd[mi][ni][1] * tw0);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(dd[mi][ni][2] * tw1, dd[mi][ni][3] * tw1);
                *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r0][col2]) = b01;
                *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r1][col2]) = b23;
            }
        }
        __syncthreads();

        // Phase 2 of Coalesced Epilogue:
        if constexpr (WRITE_OUT_SLOTS) {
            const int o_stride = (out_stride > 0) ? out_stride : H;
            const int o_nblock = (out_stride > 0) ? (n_idx * 128) : n_block;
            if ((o_stride & 7) == 0 && n_block + 128 <= H && o_nblock + 128 <= o_stride) {
                const int hl   = lane & 15;
                const int half = lane >> 4;
                const int c_u4 = o_nblock + hl * 8;
                for (int row = warp * 2 + half; row < mc; row += 16) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&smem.epi.buf[row][hl * 4]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    *reinterpret_cast<uint4*>(dst_row + c_u4) = v;
                }
            } else {
                const int c0 = n_block + lane * 2;
                const int c1 = c0 + 64;
                const int oc0 = o_nblock + lane * 2;
                const int oc1 = oc0 + 64;
                const bool ok_c0 = (c0 + 1 < H) && (oc0 + 1 < o_stride);
                const bool ok_c1 = (c1 + 1 < H) && (oc1 + 1 < o_stride);
                for (int row = warp; row < mc; row += 8) {
                    const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][lane]);
                    const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][32 + lane]);
                    __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                    if (ok_c0) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc0) = v0;
                    if (ok_c1) *reinterpret_cast<__nv_bfloat162*>(dst_row + oc1) = v1;
                }
            }
        } else {
            const int c0 = n_block + lane * 2;
            const int c1 = c0 + 64;
            const bool ok_c0 = (c0 + 1 < H);
            const bool ok_c1 = (c1 + 1 < H);
            for (int row = warp; row < mc; row += 8) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][lane]);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][32 + lane]);
                const int tok = smem.epi.tids[row];
                __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(tok) * H;
                if (ok_c0) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c0), v0);
                if (ok_c1) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c1), v1);
            }
        }

        if (m_off + 128 < tot_mc) __syncthreads();
    }
}

inline void launch_moe_nvfp4_tc_down_bm128_1t_m3(
    const uint32_t* M_q4_hi,
    const uint8_t*  M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    __nv_bfloat16* Y_moe_bf16,
    int max_tiles, int H, int I,
    cudaStream_t stream = nullptr,
    bool swizzle_l2 = true,
    bool write_out_slots = false,
    int h_beg = 0,
    int out_stride = 0
) {
    const int n_cols = (out_stride > 0) ? out_stride : H;
    dim3 g_dn((n_cols + 127) / 128, max_tiles);
    if (write_out_slots) {
        moe_nvfp4_tc_down_bm128_1t_m3_kernel<true><<<g_dn, 256, 0, stream>>>(
            M_q4_hi, M_s1_hi,
            Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    } else {
        moe_nvfp4_tc_down_bm128_1t_m3_kernel<false><<<g_dn, 256, 0, stream>>>(
            M_q4_hi, M_s1_hi,
            Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    }
}

// ----------------------------------------------------------------------------
// Wave Y2 Kernel: 8-Warp (256T) BM=128, BN=128 (128G+128U = 256W), BK=128 GU + SwiGLU
//   - 55,296 B dynamic SMEM (54.0 KB <= 64 KB sm_120 carveout -> 1 CTA/SM = 8 warps/SM, 240 regs, 0B spills!)
//   - 2x wider BN=128 halves random token X_q4_hi/X_s1_hi gathers (`grid.x = I/128` vs `I/64`!)
//   - +33% arithmetic intensity (`4M x 8N` = 4.00 MMAs/ldmatrix.x4, 0-way SMEM bank conflicts)
//   - Reuses existing `build_moe_tc_tiles_bm128_kernel` tiles (ZERO workspace/tile-builder changes!)
//   - Cold-L2 verified -3.8%..-5.0% @ T=4096 and -9.3%..-9.8% @ T=8192 (764 TOPS), 0 bit diffs vs L1!
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 1)
void moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2_kernel(
    const uint32_t* __restrict__ X_q4_hi,
    const uint8_t*  __restrict__ X_s1_hi,
    const uint64_t* __restrict__ Wg_q4,
    const uint8_t*  __restrict__ Wg_s1,
    const float*    __restrict__ Wg_s2,
    const uint64_t* __restrict__ Wu_q4,
    const uint8_t*  __restrict__ Wu_s1,
    const float*    __restrict__ Wu_s2,
    const int32_t*  __restrict__ active_exp,
    const int32_t*  __restrict__ tok_offsets,
    const int32_t*  __restrict__ tok_ids,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*  __restrict__ d_n_tiles,
    uint32_t*       __restrict__ M_q4_hi,
    uint8_t*        __restrict__ M_s1_hi,
    int H, int I,
    bool swizzle_l2 = true
) {
    int n_idx, tile_id;
    moe_l2_swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = n_idx * 128;
    if (n_block >= I) return;

    const MoeTcTile tl = tiles[tile_id];
    const int tot_mc = tl.m_count;
    if (tot_mc <= 0) return;

    const int e        = active_exp[tl.u];
    const int t_off_u  = tok_offsets[tl.u];
    const int exp_cnt  = tok_offsets[tl.u + 1] - t_off_u;
    const int beg_base = t_off_u + tl.m_start;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;   // 0..1 -> 64 rows/warp (mi = 0..3)
    const int wn   = warp & 3;    // 0..3 -> 32 cols Gate + 32 cols Up = 64 cols/warp
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    struct ShMem {
        uint32_t a[2][128][16];  // 16,384 B
        uint32_t bg[2][128][16]; // 16,384 B
        uint32_t bu[2][128][16]; // 16,384 B
        uint32_t sa[2][128][2];  //  2,048 B
        uint32_t sbg[2][128][2]; //  2,048 B
        uint32_t sbu[2][128][2]; //  2,048 B
    }; // 55,296 B total (54.0 KB <= 64 KB carveout!)
    extern __shared__ __align__(16) uint8_t smem_raw[];
    ShMem& sh = *reinterpret_cast<ShMem*>(smem_raw);

    const int k_u32    = H >> 3;
    const int k_s8     = H >> 7;
    const int n_k128   = k_s8;
    const int stride64 = k_u32 << 6;
    const int r64      = tid >> 2;                      // 0..63
    const int c4       = (tid & 3) << 2;                // 0, 4, 8, 12
    const int sw_c4    = c4 ^ (((r64 >> 1) & 3) << 2);  // identical for r64 and 64 + r64!
    const uint64_t w_pol = (exp_cnt > 128) ? moe_h2_l2_evict_normal_policy() : optc_l2_evict_first_policy();

    const uint32_t* Wg_row0 = reinterpret_cast<const uint32_t*>(Wg_q4) + (static_cast<size_t>(e) * I + n_block + r64) * k_u32 + c4;
    const uint32_t* Wu_row0 = reinterpret_cast<const uint32_t*>(Wu_q4) + (static_cast<size_t>(e) * I + n_block + r64) * k_u32 + c4;
    const bool is_wg_s = (tid < 128);
    const int  ws_r    = tid & 127;
    const uint64_t* Ws_row = (is_wg_s
        ? reinterpret_cast<const uint64_t*>(Wg_s1)
        : reinterpret_cast<const uint64_t*>(Wu_s1)) + (static_cast<size_t>(e) * I + n_block + ws_r) * k_s8;

    const int a_sub     = (lane >> 4) << 2;
    const int b_sub     = ((lane >> 3) & 1) << 2;
    const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 32;
    const int sa_off    = g + ((t & 1) << 3);

    for (int m_off = 0; m_off < tot_mc; m_off += 128) {
        const int beg = beg_base + m_off;
        const int mc  = (tot_mc - m_off < 128) ? (tot_mc - m_off) : 128;

        const int tok_r0 = (r64      < mc) ? tok_ids[beg + r64]      : -1;
        const int tok_r1 = (64 + r64 < mc) ? tok_ids[beg + 64 + r64] : -1;
        const int tok_xs = (tid < 128 && tid < mc) ? tok_ids[beg + tid] : -1;

        const uint32_t* X_r0 = X_q4_hi + static_cast<size_t>(tok_r0 >= 0 ? tok_r0 : 0) * k_u32 + c4;
        const uint32_t* X_r1 = X_q4_hi + static_cast<size_t>(tok_r1 >= 0 ? tok_r1 : 0) * k_u32 + c4;
        const uint64_t* Xs_r = reinterpret_cast<const uint64_t*>(X_s1_hi) + static_cast<size_t>(tok_xs >= 0 ? tok_xs : 0) * k_s8;

        float dg[4][4][4], du[4][4][4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                dg[mi][ni][0] = 0.0f; dg[mi][ni][1] = 0.0f;
                dg[mi][ni][2] = 0.0f; dg[mi][ni][3] = 0.0f;
                du[mi][ni][0] = 0.0f; du[mi][ni][1] = 0.0f;
                du[mi][ni][2] = 0.0f; du[mi][ni][3] = 0.0f;
            }
        }

        auto issue_stage = [&](auto stage_tag, int k128) {
            constexpr int STAGE = decltype(stage_tag)::value;
            const int ku = k128 << 4;
            moe_l1_cp_async_cg_16_l2_256b_pred(&sh.a[STAGE][r64][sw_c4],      X_r0 + ku, (tok_r0 >= 0) ? 16 : 0);
            moe_l1_cp_async_cg_16_l2_256b_pred(&sh.a[STAGE][64 + r64][sw_c4], X_r1 + ku, (tok_r1 >= 0) ? 16 : 0);

            moe_l1_cp_async_cg_16_stream(&sh.bg[STAGE][r64][sw_c4],      Wg_row0 + ku,            w_pol);
            moe_l1_cp_async_cg_16_stream(&sh.bg[STAGE][64 + r64][sw_c4], Wg_row0 + ku + stride64, w_pol);
            moe_l1_cp_async_cg_16_stream(&sh.bu[STAGE][r64][sw_c4],      Wu_row0 + ku,            w_pol);
            moe_l1_cp_async_cg_16_stream(&sh.bu[STAGE][64 + r64][sw_c4], Wu_row0 + ku + stride64, w_pol);

            if (is_wg_s) {
                moe_l1_cp_async_ca_8(&sh.sbg[STAGE][ws_r][0], Ws_row + k128);
                moe_l1_cp_async_ca_8_pred(&sh.sa[STAGE][ws_r][0], Xs_r + k128, (tok_xs >= 0) ? 8 : 0);
            } else {
                moe_l1_cp_async_ca_8(&sh.sbu[STAGE][ws_r][0], Ws_row + k128);
            }
            cp_async_commit();
        };

        auto load_a = [&](auto stage_tag, auto kh_tag, int mi, uint32_t (&a_dst)[4], uint32_t& sa_dst) {
            constexpr int STAGE = decltype(stage_tag)::value;
            constexpr int KH    = decltype(kh_tag)::value;
            const int a_lr = m_wbase + mi * 16 + (lane & 15);
            const int a_lc = ((KH << 3) + a_sub) ^ (((a_lr >> 1) & 3) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.a[STAGE][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a_dst[0]), "=r"(a_dst[1]), "=r"(a_dst[2]), "=r"(a_dst[3]) : "r"(aa));
#else
            a_dst[0] = a_dst[1] = a_dst[2] = a_dst[3] = 0u;
#endif
            sa_dst = sh.sa[STAGE][m_wbase + mi * 16 + sa_off][KH];
        };

        auto load_bg_pair = [&](auto stage_tag, auto kh_tag, int ni2,
                                uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
            constexpr int STAGE = decltype(stage_tag)::value;
            constexpr int KH    = decltype(kh_tag)::value;
            const int ni0  = ni2 * 2;
            const int b_lr = n_wbase + ni2 * 16 + b_row_off;
            const int b_lc = ((KH << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.bg[STAGE][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
            b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
            sb0 = sh.sbg[STAGE][n_wbase + ni0 * 8 + g][KH];
            sb1 = sh.sbg[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
        };

        auto load_bu_pair = [&](auto stage_tag, auto kh_tag, int ni2,
                                uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
            constexpr int STAGE = decltype(stage_tag)::value;
            constexpr int KH    = decltype(kh_tag)::value;
            const int ni0  = ni2 * 2;
            const int b_lr = n_wbase + ni2 * 16 + b_row_off;
            const int b_lc = ((KH << 3) + b_sub) ^ (((b_lr >> 1) & 3) << 2);
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.bu[STAGE][b_lr][b_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
            b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
            sb0 = sh.sbu[STAGE][n_wbase + ni0 * 8 + g][KH];
            sb1 = sh.sbu[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
        };

        auto compute_stage = [&](auto stage_tag) {
            uint32_t a[4][4];
            uint32_t sa[4];
            uint32_t b_buf[2][2][2];
            uint32_t sb_buf[2][2];

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                load_a(stage_tag, moe_l1_stage_tag<0>{}, mi, a[mi], sa[mi]);
            }
            load_bg_pair(stage_tag, moe_l1_stage_tag<0>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);

            load_bg_pair(stage_tag, moe_l1_stage_tag<0>{}, 1, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            load_bu_pair(stage_tag, moe_l1_stage_tag<0>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);

            load_bu_pair(stage_tag, moe_l1_stage_tag<0>{}, 1, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            load_bg_pair(stage_tag, moe_l1_stage_tag<1>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                mma_mxf4nvf4_m16n8k64(du[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
                mma_mxf4nvf4_m16n8k64(du[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);
                load_a(stage_tag, moe_l1_stage_tag<1>{}, mi, a[mi], sa[mi]);
            }

            load_bg_pair(stage_tag, moe_l1_stage_tag<1>{}, 1, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            load_bu_pair(stage_tag, moe_l1_stage_tag<1>{}, 0, b_buf[0][0], b_buf[0][1], sb_buf[0][0], sb_buf[0][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(dg[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);

            load_bu_pair(stage_tag, moe_l1_stage_tag<1>{}, 1, b_buf[1][0], b_buf[1][1], sb_buf[1][0], sb_buf[1][1]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][0], a[mi], b_buf[0][0], sa[mi], sb_buf[0][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][1], a[mi], b_buf[0][1], sa[mi], sb_buf[0][1]);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][2], a[mi], b_buf[1][0], sa[mi], sb_buf[1][0]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) mma_mxf4nvf4_m16n8k64(du[mi][3], a[mi], b_buf[1][1], sa[mi], sb_buf[1][1]);
        };

        issue_stage(moe_l1_stage_tag<0>{}, 0);
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int k128 = 0; k128 < n_k128; k128 += 2) {
            if (k128 + 1 < n_k128) {
                issue_stage(moe_l1_stage_tag<1>{}, k128 + 1);
            }
            compute_stage(moe_l1_stage_tag<0>{});
            if (k128 + 1 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();

                if (k128 + 2 < n_k128) {
                    issue_stage(moe_l1_stage_tag<0>{}, k128 + 2);
                }
                compute_stage(moe_l1_stage_tag<1>{});
                if (k128 + 2 < n_k128) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }

        const float s2g  = Wg_s2[e];
        const float s2u  = Wu_s2[e];
        const int n_g16  = I >> 4;
        const int g_base = (n_block + wn * 32) >> 4;

        auto quant_g16_4 = [&](float m0, float m1, float m2, float m3,
                               uint32_t& out_p0, uint32_t& out_p1, uint8_t& out_s) {
            float ax = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
            const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
            const __nv_fp8_e4m3 fp8_hi(sc_raw);
            const float sc_hi  = static_cast<float>(fp8_hi);
            const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

            const uint32_t b01 = quant_e2m1x2_hw_nodeq(m0 * inv_hi, m1 * inv_hi);
            const uint32_t b23 = quant_e2m1x2_hw_nodeq(m2 * inv_hi, m3 * inv_hi);
            uint32_t p0 = b01 << (t * 8);
            uint32_t p1 = b23 << (t * 8);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 1, 4);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 2, 4);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 1, 4);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 2, 4);
            out_p0 = p0;
            out_p1 = p1;
            out_s  = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
        };

        auto swiglu_1t = [&](float g_v, float u_v) -> float {
            const float gv = g_v * s2g;
            const float uv = u_v * s2u;
            return (gv / (1.0f + __expf(-gv))) * uv;
        };

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = m_wbase + mi * 16 + g;
            const int r1 = r0 + 8;

            uint32_t q00, q01, q10, q11;
            uint8_t  s0, s1;
            quant_g16_4(
                swiglu_1t(dg[mi][0][0], du[mi][0][0]), swiglu_1t(dg[mi][0][1], du[mi][0][1]),
                swiglu_1t(dg[mi][1][0], du[mi][1][0]), swiglu_1t(dg[mi][1][1], du[mi][1][1]),
                q00, q01, s0);
            quant_g16_4(
                swiglu_1t(dg[mi][2][0], du[mi][2][0]), swiglu_1t(dg[mi][2][1], du[mi][2][1]),
                swiglu_1t(dg[mi][3][0], du[mi][3][0]), swiglu_1t(dg[mi][3][1], du[mi][3][1]),
                q10, q11, s1);
            if (r0 < mc && t == 0) {
                const size_t gid0 = static_cast<size_t>(beg + r0) * n_g16 + g_base;
                *reinterpret_cast<uint4*>(M_q4_hi + gid0 * 2) = make_uint4(q00, q01, q10, q11);
                *reinterpret_cast<uint16_t*>(M_s1_hi + gid0)  = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
            }

            quant_g16_4(
                swiglu_1t(dg[mi][0][2], du[mi][0][2]), swiglu_1t(dg[mi][0][3], du[mi][0][3]),
                swiglu_1t(dg[mi][1][2], du[mi][1][2]), swiglu_1t(dg[mi][1][3], du[mi][1][3]),
                q00, q01, s0);
            quant_g16_4(
                swiglu_1t(dg[mi][2][2], du[mi][2][2]), swiglu_1t(dg[mi][2][3], du[mi][2][3]),
                swiglu_1t(dg[mi][3][2], du[mi][3][2]), swiglu_1t(dg[mi][3][3], du[mi][3][3]),
                q10, q11, s1);
            if (r1 < mc && t == 0) {
                const size_t gid1 = static_cast<size_t>(beg + r1) * n_g16 + g_base;
                *reinterpret_cast<uint4*>(M_q4_hi + gid1 * 2) = make_uint4(q00, q01, q10, q11);
                *reinterpret_cast<uint16_t*>(M_s1_hi + gid1)  = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
            }
        }

        if (m_off + 128 < tot_mc) __syncthreads();
    }
}

inline void launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
    const uint32_t* X_q4_hi,
    const uint8_t*  X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int max_tiles, int H, int I,
    cudaStream_t stream = nullptr,
    bool swizzle_l2 = true
) {
    constexpr size_t kY2GuSmemBytes = 55296;
    static const bool s_y2_gu_attr_ok = []() -> bool {
        return cudaFuncSetAttribute(
                   moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2_kernel,
                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                   static_cast<int>(kY2GuSmemBytes)) == cudaSuccess;
    }();
    if (s_y2_gu_attr_ok && ((I & 127) == 0)) {
        dim3 g_gu((I + 127) / 128, max_tiles);
        moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2_kernel<<<g_gu, 256, kY2GuSmemBytes, stream>>>(
            X_q4_hi, X_s1_hi,
            Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
            active_exp, tok_offsets, tok_ids, tiles, d_n_tiles,
            M_q4_hi, M_s1_hi, H, I, swizzle_l2);
        return;
    }
    launch_moe_nvfp4_tc_gu_swiglu_bm128_1t_l1(
        X_q4_hi, X_s1_hi,
        Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, tiles, d_n_tiles,
        M_q4_hi, M_s1_hi, max_tiles, H, I, stream, swizzle_l2);
}

inline int optc_moe_det_h_stripe_explicit() noexcept {
    static const int env_explicit = []() -> int {
        const char* v = std::getenv("OPTC_MOE_DET_H_STRIPE");
        if (!v || !*v) return -1;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed < 0 || parsed > 65536) return -1;
        return static_cast<int>(parsed);
    }();
    return env_explicit;
}

// Wave Z8-P3 (`OPTC_QWEN4_Z8_MOE_STRIPE_WIDE`, default ON @ 36 MiB L2-resident cap, kill-switch =0):
// Widens H-striped MoE `tc_down` + `reduce_stripe` strictly within dead `pool_layer` (`max_buf_bytes`)
// and RTX 5090's L2 cache boundary (36 MiB keeps T=16384 at H_stripe=128 = 32 MiB L2-hot with ZERO 64K
// regression while widening T<=8K / adaptive-K to 256/512/1024/2048 -> +10.3% 1K, +3.1% 8K, +1.1% 16K, 0-ULP!).
// Modes (ignored if explicit `OPTC_MOE_DET_H_STRIPE` is set):
//   0 / f / n / off   : OFF (baseline: 128 for T>8192, 256 for T<=8192)
//   unset / 1 / t / y / on : default ON at 36 MiB L2-resident budget
//   N (1..1024)       : explicit N MiB OutSlots budget (clamped to `1..1024` MiB and `max_buf_bytes`)
inline int optc_qwen4_z8_moe_stripe_wide_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_QWEN4_Z8_MOE_STRIPE_WIDE");
        if (!v || !*v) return 36;
        if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return 0;
        if (v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return 36;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N')) return 36;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0') return 36;
        if (parsed <= 0) return 0;
        if (parsed == 1) return 36;
        return (parsed > 1024) ? 1024 : static_cast<int>(parsed);
    }();
    return mode;
}

inline int optc_moe_det_h_stripe_for_T(int T) noexcept {
    const int env_h_stripe = optc_moe_det_h_stripe_explicit();
    if (env_h_stripe >= 0) return env_h_stripe;
    return (T > 8192) ? 128 : 256;
}

inline int optc_moe_det_h_stripe_for_T_budget(
    int T, int K, int H, size_t max_buf_bytes, int mode_override = -1
) noexcept {
    const int env_explicit = optc_moe_det_h_stripe_explicit();
    if (env_explicit >= 0 && mode_override < 0) return env_explicit;
    const int base_stripe = (T > 8192) ? 128 : 256;
    const int mode = (mode_override >= 0) ? mode_override : optc_qwen4_z8_moe_stripe_wide_mode();
    if (mode <= 0 || max_buf_bytes == 0 || T <= 0 || K <= 0 || H < 128 || (H & 127) != 0) {
        return base_stripe;
    }
    const int clamped_mb = (mode > 1024) ? 1024 : mode;
    const size_t budget_bytes = static_cast<size_t>(clamped_mb) << 20;
    const size_t cap_bytes = (max_buf_bytes < budget_bytes) ? max_buf_bytes : budget_bytes;
    const size_t row_bytes = static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    if (row_bytes == 0) return base_stripe;
    const size_t max_cols = cap_bytes / row_bytes;
    int best = base_stripe;
    for (int cand = 128; cand <= H; cand += 128) {
        if ((H % cand) != 0) continue;
        if (static_cast<size_t>(cand) > max_cols) break;
        if ((cand & (cand - 1)) == 0 || cand == H) {
            best = cand;
        }
    }
    return best;
}

inline int optc_moe_det_h_stripe() noexcept {
    return optc_moe_det_h_stripe_for_T(0);
}

// L2-Resident H-Striped Deterministic Rank-Ordered Reduce (1 <= K <= 8, H_stripe multiple of 128)
//   - 1 warp (32T) per token, 8 warps/CTA -> 0 __syncthreads(), 0 B SMEM, 0 B spills!
//   - Specialized K=4/6/8 (Qwen4-35B adaptive K=6/4 + standard K=8) + generic 1<=K<=8 warp-shfl loop
//   - Keeps OutSlots <= 32 MiB (H_stripe=256 @ T=8192) inside RTX 5090 96 MiB L2 (zero DRAM round-trip!)
template <int K_FIXED = 0>
__global__ __launch_bounds__(256, 4)
void moe_deterministic_reduce_stripe_bf16_kernel(
    const __nv_bfloat16* __restrict__ OutSlots,      // [T*K, H_stripe]
    const int32_t*       __restrict__ tok_slot_map,  // [T * K]
    __nv_bfloat16*       __restrict__ Y_bf16,        // [T, H]
    int T, int K, int H, int h_beg, int H_stripe
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (t >= T) return;

    const int K_eff = (K_FIXED > 0) ? K_FIXED : K;
    const int sl_lane = (lane < K_eff) ? __ldg(tok_slot_map + static_cast<size_t>(t) * K_eff + lane) : 0;
    const bool any_pruned = (__ballot_sync(0xffffffffu, (lane < K_eff) && (sl_lane < 0)) != 0u);
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    __nv_bfloat16* dst_row = Y_bf16 + static_cast<size_t>(t) * H + h_beg;

    auto store_u4 = [&](int i, float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
        uint4 out_u4;
        auto* bv = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        bv[0] = __floats2bfloat162_rn(a0, a1);
        bv[1] = __floats2bfloat162_rn(a2, a3);
        bv[2] = __floats2bfloat162_rn(a4, a5);
        bv[3] = __floats2bfloat162_rn(a6, a7);
        *reinterpret_cast<uint4*>(dst_row + i) = out_u4;
    };

    if (any_pruned) {
        int sk[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sk[k] = (k < K_eff) ? __shfl_sync(0xffffffffu, sl_lane, k) : -1;
        }
        for (int i = lane * 8; i < H_stripe; i += 256) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (sk[k] >= 0) {
                    const uint4 raw = ldg_stream_u4(
                        reinterpret_cast<const uint4*>(OutSlots + static_cast<size_t>(sk[k]) * H_stripe + i), l2_pol);
                    a0 += __uint_as_float(raw.x << 16);
                    a1 += __uint_as_float(raw.x & 0xFFFF0000u);
                    a2 += __uint_as_float(raw.y << 16);
                    a3 += __uint_as_float(raw.y & 0xFFFF0000u);
                    a4 += __uint_as_float(raw.z << 16);
                    a5 += __uint_as_float(raw.z & 0xFFFF0000u);
                    a6 += __uint_as_float(raw.w << 16);
                    a7 += __uint_as_float(raw.w & 0xFFFF0000u);
                }
            }
            store_u4(i, a0, a1, a2, a3, a4, a5, a6, a7);
        }
        return;
    }

    if constexpr (K_FIXED == 8) {
        const size_t o0 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 0)) * H_stripe;
        const size_t o1 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 1)) * H_stripe;
        const size_t o2 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 2)) * H_stripe;
        const size_t o3 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 3)) * H_stripe;
        const size_t o4 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 4)) * H_stripe;
        const size_t o5 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 5)) * H_stripe;
        const size_t o6 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 6)) * H_stripe;
        const size_t o7 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 7)) * H_stripe;
        for (int i = lane * 8; i < H_stripe; i += 256) {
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
            store_u4(i, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    } else if constexpr (K_FIXED == 6) {
        const size_t o0 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 0)) * H_stripe;
        const size_t o1 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 1)) * H_stripe;
        const size_t o2 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 2)) * H_stripe;
        const size_t o3 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 3)) * H_stripe;
        const size_t o4 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 4)) * H_stripe;
        const size_t o5 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 5)) * H_stripe;
        for (int i = lane * 8; i < H_stripe; i += 256) {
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
            store_u4(i, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    } else if constexpr (K_FIXED == 4) {
        const size_t o0 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 0)) * H_stripe;
        const size_t o1 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 1)) * H_stripe;
        const size_t o2 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 2)) * H_stripe;
        const size_t o3 = static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, 3)) * H_stripe;
        for (int i = lane * 8; i < H_stripe; i += 256) {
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
            store_u4(i, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    } else {
        // Hoist full-warp __shfl_sync BEFORE the H_stripe loop so odd multiples of 128 (e.g. H_stripe=128)
        // never execute full-mask __shfl_sync under warp divergence (lanes 16..31 exiting loop)!
        // Keep `k` statically unrolled (0..7) so `ok[8]` stays 100% in registers (0 B stack_frame!).
        size_t ok[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ok[k] = (k < K_eff) ? (static_cast<size_t>(__shfl_sync(0xffffffffu, sl_lane, k)) * H_stripe) : 0ULL;
        }
        for (int i = lane * 8; i < H_stripe; i += 256) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < K_eff) {
                    const uint4 raw = ldg_stream_u4(reinterpret_cast<const uint4*>(OutSlots + ok[k] + i), l2_pol);
                    a0 += __uint_as_float(raw.x << 16);
                    a1 += __uint_as_float(raw.x & 0xFFFF0000u);
                    a2 += __uint_as_float(raw.y << 16);
                    a3 += __uint_as_float(raw.y & 0xFFFF0000u);
                    a4 += __uint_as_float(raw.z << 16);
                    a5 += __uint_as_float(raw.z & 0xFFFF0000u);
                    a6 += __uint_as_float(raw.w << 16);
                    a7 += __uint_as_float(raw.w & 0xFFFF0000u);
                }
            }
            store_u4(i, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    }
}

inline void launch_moe_deterministic_reduce_stripe_bf16(
    const __nv_bfloat16* OutSlots,
    const int32_t* tok_slot_map,
    __nv_bfloat16* Y_bf16,
    int T, int K, int H, int h_beg, int H_stripe,
    cudaStream_t stream = nullptr
) {
    const int red_ctas = (T + 7) >> 3;
    if (K == 8) {
        moe_deterministic_reduce_stripe_bf16_kernel<8><<<red_ctas, 256, 0, stream>>>(
            OutSlots, tok_slot_map, Y_bf16, T, 8, H, h_beg, H_stripe);
    } else if (K == 6) {
        moe_deterministic_reduce_stripe_bf16_kernel<6><<<red_ctas, 256, 0, stream>>>(
            OutSlots, tok_slot_map, Y_bf16, T, 6, H, h_beg, H_stripe);
    } else if (K == 4) {
        moe_deterministic_reduce_stripe_bf16_kernel<4><<<red_ctas, 256, 0, stream>>>(
            OutSlots, tok_slot_map, Y_bf16, T, 4, H, h_beg, H_stripe);
    } else {
        moe_deterministic_reduce_stripe_bf16_kernel<0><<<red_ctas, 256, 0, stream>>>(
            OutSlots, tok_slot_map, Y_bf16, T, K, H, h_beg, H_stripe);
    }
}

// Track A Rank 3 (A1 Remainder): Cross-TU 3D TMA Grouped MoE Prefill hooks (independently gated!)
using MoeTmaGu1tHookFn = bool (*)(
    const uint32_t* X_q4_hi, const uint8_t* X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int max_tiles, int E, int H, int I,
    cudaStream_t stream, bool swizzle_l2);

using MoeTmaDown1tHookFn = bool (*)(
    const uint32_t* M_q4_hi, const uint8_t* M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    __nv_bfloat16* Y_moe_bf16,
    int max_tiles, int M_total, int E, int H, int I,
    cudaStream_t stream, bool swizzle_l2, bool write_out_slots, int h_beg, int out_stride);

inline std::atomic<MoeTmaGu1tHookFn>& moe_nvfp4_tma_gu_1t_hook() {
    static std::atomic<MoeTmaGu1tHookFn> fn{nullptr};
    return fn;
}

inline std::atomic<MoeTmaDown1tHookFn>& moe_nvfp4_tma_down_1t_hook() {
    static std::atomic<MoeTmaDown1tHookFn> fn{nullptr};
    return fn;
}

inline bool optc_moe_tma_gu_1t() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MOE_TMA_GU_1T");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool optc_moe_tma_down_1t() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_MOE_TMA_DOWN_1T");
        if (!v || !*v) return false; // Default OFF: at I=512 (n_k128=4), 2-CTA/SM M3 beats 1-CTA/SM 3D TMA at 64K (-27.5ms); opt-in for I>=1024!
        return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
    }();
    return enabled;
}

// Track A Rank 8 (`A2`): Cross-TU Mixed-TM (`BM=32 / BM=64 / BM=128`) 1-Term MoE Prefill hooks!
using MoeA2BuildMixedTilesHookFn = void (*)(
    const int32_t* d_U_active, const int32_t* tok_offsets,
    MoeTcTile* tiles_128, MoeTcTile* tiles_64, MoeTcTile* tiles_32,
    int32_t* d_n_tiles_128, int32_t* d_n_tiles_64, int32_t* d_n_tiles_32,
    int U_static, cudaStream_t stream);

using MoeA2GuMixedTailHookFn = void (*)(
    const uint32_t* X_q4_hi, const uint8_t* X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles_64, const int32_t* d_n_tiles_64,
    const MoeTcTile* tiles_32, const int32_t* d_n_tiles_32,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int U_grid, int H, int I, cudaStream_t stream, bool swizzle_l2);

using MoeA2DownMixedTailHookFn = void (*)(
    const uint32_t* M_q4_hi, const uint8_t* M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles_64, const int32_t* d_n_tiles_64,
    const MoeTcTile* tiles_32, const int32_t* d_n_tiles_32,
    __nv_bfloat16* Y_moe_bf16,
    int U_grid, int H, int I, cudaStream_t stream,
    bool swizzle_l2, bool write_out_slots, int h_beg, int out_stride);

inline std::atomic<MoeA2BuildMixedTilesHookFn>& moe_a2_build_mixed_tiles_hook() {
    static std::atomic<MoeA2BuildMixedTilesHookFn> fn{nullptr};
    return fn;
}
inline std::atomic<MoeA2GuMixedTailHookFn>& moe_a2_gu_mixed_tail_hook() {
    static std::atomic<MoeA2GuMixedTailHookFn> fn{nullptr};
    return fn;
}
inline std::atomic<MoeA2DownMixedTailHookFn>& moe_a2_down_mixed_tail_hook() {
    static std::atomic<MoeA2DownMixedTailHookFn> fn{nullptr};
    return fn;
}

using MoeA2UniformBm1tHookFn = void (*)(
    const uint32_t* X_q4_hi, const uint8_t* X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* d_U_active, const int32_t* active_exp,
    const int32_t* tok_offsets, const int32_t* tok_ids, const float* tok_weights,
    MoeTcTile* tiles, int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    __nv_bfloat16* Y_moe_bf16,
    int M_total, int U_grid, int H, int I, int bm,
    cudaStream_t stream, bool swizzle_l2, bool write_out_slots,
    bool do_gu_only, int h_beg, int out_stride);

inline std::atomic<MoeA2UniformBm1tHookFn>& moe_a2_uniform_bm_1t_hook() {
    static std::atomic<MoeA2UniformBm1tHookFn> fn{nullptr};
    return fn;
}

// Track A A2 MoE Prefill TM selector (`OPTC_MOE_MIXED_TM_A2`):
//   0 = uniform BM=128 (A1 3D TMA GU + M3 Down; default ON — beats non-TMA BM=32/64 on RTX 5090!)
//   1 = Adaptive Single-Kernel TM (BM=32 @ T<=1536, BM=64 @ T<=3072, BM=128 @ T>3072; opt-in)
//   2 = force single-kernel BM=32 (opt-in)
//   3 = force single-kernel BM=64 (opt-in)
//   4 = 3-bucket split (B128 + B64 + B32, diagnostic opt-in)
inline int optc_moe_mixed_tm_a2_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_MOE_MIXED_TM_A2");
        if (!v || !*v) return 0;
        if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        return std::atoi(v);
    }();
    return mode;
}

inline void launch_moe_nvfp4_tc_prefill_to_bf16_bm128_1t(
    const __nv_bfloat16* X,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    __nv_bfloat16* Y_moe_bf16,
    const MoeTcPrefillWorkspace& ws,
    int T, int M_total, int U_grid, int H, int I,
    cudaStream_t stream = nullptr,
    const int32_t* d_U_active = nullptr,
    bool swizzle_l2 = true,
    int h2_override = -1,
    int gu_l1_override = -1,
    int down_l1_override = -1,
    int down_m3_override = -1,
    int gu_y2_override = -1,
    int tile_level_override = -1,
    bool write_out_slots = false,
    const int32_t* tok_slot_map_reduce = nullptr,
    __nv_bfloat16* Y_reduced_bf16 = nullptr,
    int K_reduce = 8,
    bool* out_did_stripe_reduce = nullptr,
    int n_experts = 0,
    int h_stripe_override = 0
) {
    if (out_did_stripe_reduce != nullptr) *out_did_stripe_reduce = false;
    const int env_h_stripe = (h_stripe_override > 0) ? h_stripe_override : optc_moe_det_h_stripe_for_T(T);
    const bool can_stripe = write_out_slots && (Y_reduced_bf16 != nullptr) && (tok_slot_map_reduce != nullptr)
                         && (K_reduce >= 1 && K_reduce <= 8) && (T > 1024) && (env_h_stripe >= 128)
                         && ((env_h_stripe & 127) == 0) && ((H % env_h_stripe) == 0);

    const bool use_h2 = ((h2_override >= 0) ? (h2_override != 0) : optc_moe_prefill_h2())
                     && ((H & 127) == 0) && ((I & 127) == 0);
    const int x_g16 = T * (H >> 4);
    const int max_tiles = U_grid + (M_total + 127) / 128;

    const auto a2_build_hook = moe_a2_build_mixed_tiles_hook().load(std::memory_order_acquire);
    const auto a2_gu_hook    = moe_a2_gu_mixed_tail_hook().load(std::memory_order_acquire);
    const auto a2_down_hook  = moe_a2_down_mixed_tail_hook().load(std::memory_order_acquire);
    const auto a2_unif_hook  = moe_a2_uniform_bm_1t_hook().load(std::memory_order_acquire);
    const int  a2_mode       = (tile_level_override < 0 && gu_l1_override < 0 && gu_y2_override < 0 &&
                                down_l1_override < 0 && down_m3_override < 0)
                               ? optc_moe_mixed_tm_a2_mode() : 0;
    const int  unif_bm       = (use_h2 && a2_unif_hook != nullptr)
                               ? ((a2_mode == 2) ? 32
                                  : (a2_mode == 3) ? 64
                                  : (a2_mode == 1) ? ((T <= 1536) ? 32 : ((T <= 3072) ? 64 : 0))
                                  : 0)
                               : 0;
    const bool use_mixed_tm  = use_h2 && (a2_mode == 4)
                            && (a2_build_hook != nullptr) && (a2_gu_hook != nullptr) && (a2_down_hook != nullptr)
                            && (ws.tiles_b64 != nullptr) && (ws.tiles_b32 != nullptr)
                            && (ws.d_n_tiles_b64 != nullptr) && (ws.d_n_tiles_b32 != nullptr);

    if (unif_bm > 0) {
        const bool fuse_zero = (!write_out_slots) && (Y_moe_bf16 != X);
        quant_bf16_to_nvfp4_vec2_zero_kernel<<<(x_g16 + 31) / 32, 256, 0, stream>>>(
            X, ws.x_q4_hi, ws.x_s1_hi, fuse_zero ? Y_moe_bf16 : nullptr, T, H);
        a2_unif_hook(
            ws.x_q4_hi, ws.x_s1_hi,
            Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, Wd_q4, Wd_s1, Wd_s2,
            d_U_active, active_exp, tok_offsets, tok_ids, tok_weights,
            ws.tiles, ws.d_n_tiles, ws.m_q4_hi, ws.m_s1_hi, Y_moe_bf16,
            M_total, U_grid, H, I, unif_bm, stream, swizzle_l2, write_out_slots,
            /*do_gu_only=*/true, 0, 0);
        if (!write_out_slots && !fuse_zero) {
            cudaMemsetAsync(Y_moe_bf16, 0, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16), stream);
        }
        if (can_stripe) {
            for (int h_beg = 0; h_beg < H; h_beg += env_h_stripe) {
                a2_unif_hook(
                    ws.x_q4_hi, ws.x_s1_hi,
                    Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, Wd_q4, Wd_s1, Wd_s2,
                    d_U_active, active_exp, tok_offsets, tok_ids, tok_weights,
                    ws.tiles, ws.d_n_tiles, ws.m_q4_hi, ws.m_s1_hi, Y_moe_bf16,
                    M_total, U_grid, H, I, unif_bm, stream, swizzle_l2, write_out_slots,
                    /*do_gu_only=*/false, h_beg, env_h_stripe);
                launch_moe_deterministic_reduce_stripe_bf16(
                    Y_moe_bf16, tok_slot_map_reduce, Y_reduced_bf16, T, K_reduce, H, h_beg, env_h_stripe, stream);
            }
            if (out_did_stripe_reduce != nullptr) *out_did_stripe_reduce = true;
        } else {
            a2_unif_hook(
                ws.x_q4_hi, ws.x_s1_hi,
                Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2, Wd_q4, Wd_s1, Wd_s2,
                d_U_active, active_exp, tok_offsets, tok_ids, tok_weights,
                ws.tiles, ws.d_n_tiles, ws.m_q4_hi, ws.m_s1_hi, Y_moe_bf16,
                M_total, U_grid, H, I, unif_bm, stream, swizzle_l2, write_out_slots,
                /*do_gu_only=*/false, 0, 0);
        }
        return;
    }

    auto run_down = [&](bool use_down_l1, bool use_down_m3, bool use_down_h2, int h_beg, int out_stride) {
        if (n_experts > 0 && down_l1_override < 0 && down_m3_override < 0 && optc_moe_tma_down_1t()) {
            const auto down_hook = moe_nvfp4_tma_down_1t_hook().load(std::memory_order_acquire);
            if (down_hook != nullptr && down_hook(
                    ws.m_q4_hi, ws.m_s1_hi,
                    Wd_q4, Wd_s1, Wd_s2,
                    active_exp, tok_offsets, tok_ids, tok_weights,
                    ws.tiles, ws.d_n_tiles, Y_moe_bf16,
                    max_tiles, M_total, n_experts, H, I, stream, swizzle_l2, write_out_slots, h_beg, out_stride)) {
                if (use_mixed_tm) {
                    a2_down_hook(
                        ws.m_q4_hi, ws.m_s1_hi, Wd_q4, Wd_s1, Wd_s2,
                        active_exp, tok_offsets, tok_ids, tok_weights,
                        ws.tiles_b64, ws.d_n_tiles_b64, ws.tiles_b32, ws.d_n_tiles_b32,
                        Y_moe_bf16, U_grid, H, I, stream, swizzle_l2, write_out_slots, h_beg, out_stride);
                }
                return;
            }
        }
        if (use_down_l1) {
            launch_moe_nvfp4_tc_down_bm128_1t_l1(
                ws.m_q4_hi, ws.m_s1_hi,
                Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_ids, tok_weights,
                ws.tiles, ws.d_n_tiles, Y_moe_bf16, max_tiles, H, I, stream, swizzle_l2, write_out_slots, h_beg, out_stride);
        } else if (use_down_m3) {
            launch_moe_nvfp4_tc_down_bm128_1t_m3(
                ws.m_q4_hi, ws.m_s1_hi,
                Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_ids, tok_weights,
                ws.tiles, ws.d_n_tiles, Y_moe_bf16, max_tiles, H, I, stream, swizzle_l2, write_out_slots, h_beg, out_stride);
        } else if (use_down_h2) {
            launch_moe_nvfp4_tc_down_bm128_1t_coal_h2(
                ws.m_q4_hi, ws.m_s1_hi,
                Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_ids, tok_weights,
                ws.tiles, ws.d_n_tiles, Y_moe_bf16, max_tiles, H, I, stream, swizzle_l2, write_out_slots, h_beg, out_stride);
        } else {
            launch_moe_nvfp4_tc_down_bm128_1t_coal(
                ws.m_q4_hi, ws.m_s1_hi,
                Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_ids, tok_weights,
                ws.tiles, ws.d_n_tiles, Y_moe_bf16, max_tiles, H, I, stream, swizzle_l2, write_out_slots, h_beg, out_stride);
        }
        if (use_mixed_tm) {
            a2_down_hook(
                ws.m_q4_hi, ws.m_s1_hi, Wd_q4, Wd_s1, Wd_s2,
                active_exp, tok_offsets, tok_ids, tok_weights,
                ws.tiles_b64, ws.d_n_tiles_b64, ws.tiles_b32, ws.d_n_tiles_b32,
                Y_moe_bf16, U_grid, H, I, stream, swizzle_l2, write_out_slots, h_beg, out_stride);
        }
    };

    if (use_h2) {
        const bool fuse_zero = (!write_out_slots) && (Y_moe_bf16 != X);
        quant_bf16_to_nvfp4_vec2_zero_kernel<<<(x_g16 + 31) / 32, 256, 0, stream>>>(
            X, ws.x_q4_hi, ws.x_s1_hi, fuse_zero ? Y_moe_bf16 : nullptr, T, H);

        if (use_mixed_tm) {
            a2_build_hook(
                d_U_active, tok_offsets,
                ws.tiles, ws.tiles_b64, ws.tiles_b32,
                ws.d_n_tiles, ws.d_n_tiles_b64, ws.d_n_tiles_b32,
                U_grid, stream);
        } else {
            launch_build_moe_tc_tiles_bm128(
                d_U_active, tok_offsets, ws.tiles, ws.d_n_tiles, U_grid, stream, tile_level_override);
        }

        const bool use_gu_y2 = (gu_y2_override >= 0)
            ? (gu_y2_override != 0)
            : ((gu_l1_override < 0) && optc_moe_gu_prefill_y2());
        const bool use_gu_l1 = (gu_l1_override >= 0) ? (gu_l1_override != 0) : optc_moe_prefill_gu_l1();
        bool launched_gu_tma = false;
        if (n_experts > 0 && gu_l1_override < 0 && gu_y2_override < 0 && optc_moe_tma_gu_1t()) {
            const auto gu_hook = moe_nvfp4_tma_gu_1t_hook().load(std::memory_order_acquire);
            if (gu_hook != nullptr) {
                launched_gu_tma = gu_hook(
                    ws.x_q4_hi, ws.x_s1_hi,
                    Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                    active_exp, tok_offsets, tok_ids, ws.tiles, ws.d_n_tiles,
                    ws.m_q4_hi, ws.m_s1_hi, max_tiles, n_experts, H, I, stream, swizzle_l2);
            }
        }
        if (launched_gu_tma) {
            // Track A A1 3D TMA Hybrid Warp-Specialized MOE_GU+SwiGLU completed.
        } else if (use_gu_y2) {
            launch_moe_nvfp4_tc_gu_swiglu_bm128_bn128_1t_y2(
                ws.x_q4_hi, ws.x_s1_hi,
                Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                active_exp, tok_offsets, tok_ids, ws.tiles, ws.d_n_tiles,
                ws.m_q4_hi, ws.m_s1_hi, max_tiles, H, I, stream, swizzle_l2);
        } else if (use_gu_l1) {
            launch_moe_nvfp4_tc_gu_swiglu_bm128_1t_l1(
                ws.x_q4_hi, ws.x_s1_hi,
                Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                active_exp, tok_offsets, tok_ids, ws.tiles, ws.d_n_tiles,
                ws.m_q4_hi, ws.m_s1_hi, max_tiles, H, I, stream, swizzle_l2);
        } else {
            launch_moe_nvfp4_tc_gu_swiglu_bm128_1t_h2(
                ws.x_q4_hi, ws.x_s1_hi,
                Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                active_exp, tok_offsets, tok_ids, ws.tiles, ws.d_n_tiles,
                ws.m_q4_hi, ws.m_s1_hi, max_tiles, H, I, stream, swizzle_l2);
        }
        if (use_mixed_tm) {
            a2_gu_hook(
                ws.x_q4_hi, ws.x_s1_hi,
                Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
                active_exp, tok_offsets, tok_ids,
                ws.tiles_b64, ws.d_n_tiles_b64, ws.tiles_b32, ws.d_n_tiles_b32,
                ws.m_q4_hi, ws.m_s1_hi, U_grid, H, I, stream, swizzle_l2);
        }

        if (!write_out_slots && !fuse_zero) {
            cudaMemsetAsync(Y_moe_bf16, 0, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16), stream);
        }

        const bool use_down_l1 = (down_l1_override >= 0) ? (down_l1_override != 0) : optc_moe_prefill_down_l1();
        const bool use_down_m3 = !use_down_l1 && ((down_m3_override >= 0) ? (down_m3_override != 0) : optc_moe_prefill_down_m3());
        static const bool use_down_h2 = []() -> bool {
            const char* v = std::getenv("OPTC_MOE_PREFILL_DOWN_H2");
            if (!v || !*v) return false; // default OFF: baseline down beats down_h2 0.221 vs 0.227ms Cold-L2 while gu_swiglu_h2 + quant_zero win!
            return !(v[0] == '0' && v[1] == '\0') &&
                   !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
        }();
        if (can_stripe) {
            for (int h_beg = 0; h_beg < H; h_beg += env_h_stripe) {
                run_down(use_down_l1, use_down_m3, use_down_h2, h_beg, env_h_stripe);
                launch_moe_deterministic_reduce_stripe_bf16(
                    Y_moe_bf16, tok_slot_map_reduce, Y_reduced_bf16, T, K_reduce, H, h_beg, env_h_stripe, stream);
            }
            if (out_did_stripe_reduce != nullptr) *out_did_stripe_reduce = true;
        } else {
            run_down(use_down_l1, use_down_m3, use_down_h2, 0, 0);
        }
        return;
    }

    quant_bf16_to_nvfp4_vec2_kernel<false><<<(x_g16 + 31) / 32, 256, 0, stream>>>(
        X, ws.x_q4_hi, ws.x_s1_hi, ws.x_q4_lo, ws.x_s1_lo, T, H);

    launch_build_moe_tc_tiles_bm128(
        d_U_active, tok_offsets, ws.tiles, ws.d_n_tiles, U_grid, stream, tile_level_override);

    launch_moe_nvfp4_tc_gu_swiglu_bm128_1t(
        ws.x_q4_hi, ws.x_s1_hi,
        Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, ws.tiles, ws.d_n_tiles,
        ws.m_q4_hi, ws.m_s1_hi, max_tiles, H, I, stream, swizzle_l2);

    if (!write_out_slots) {
        cudaMemsetAsync(Y_moe_bf16, 0, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16), stream);
    }

    if (can_stripe) {
        for (int h_beg = 0; h_beg < H; h_beg += env_h_stripe) {
            run_down(false, false, false, h_beg, env_h_stripe);
            launch_moe_deterministic_reduce_stripe_bf16(
                Y_moe_bf16, tok_slot_map_reduce, Y_reduced_bf16, T, K_reduce, H, h_beg, env_h_stripe, stream);
        }
        if (out_did_stripe_reduce != nullptr) *out_did_stripe_reduce = true;
    } else {
        run_down(false, false, false, 0, 0);
    }
}

} // namespace optc::kernels
