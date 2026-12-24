#pragma once
// Track A Rank 8 (`A2`): Blackwell `sm_120a` Mixed-TM (`BM=32 / BM=64 / BM=128`) 1-Term NVFP4 MoE Prefill
// (`kernels/moe_nvfp4_mixed_tm_prefill.cuh`)
//
// 100% self-contained header (zero `moe_nvfp4_tc_prefill.cuh` include -> zero LNK2005 ODR conflicts
// across isolated runner TUs, zero PTXAS golden register delta on `qwen4_backend.cu`!).
//
// Why Mixed-TM on Blackwell NVFP4 (`1,676 TFLOPS` 1-Term `mxf4nvf4.m16n8k64`):
//   - Qwen4-35B-A3B (E=256, K=6/4, strong Zipf skew) routes 50-100% of cold & tail expert tiles
//     with `1 <= mc <= 64` tokens at T=1K..16K. Uniform `BM=128` pads 50-87.5% dead MMA rows AND
//     runs at `1 CTA/SM` (`93.3 KB` SMEM) in A1 3D TMA `MOE_GU`.
//   - Single-pass 3-bucket tile builder routes every active expert tile with ZERO split overhead:
//       * Bucket 128 (`mc > 64`):       dispatched to existing A1 3D TMA `MOE_GU` + `M3` `MOE_DOWN`
//       * Bucket 64  (`33 <= mc <= 64`): `BM=64xBN=64`  GU (`27.0 KiB`, 2 CTAs/SM) + Down (`27.0 KiB`, 2 CTAs/SM)
//       * Bucket 32  (`1 <= mc <= 32`):  `BM=32xBN=64`  GU (`22.5 KiB`, 4 CTAs/SM) + Down (`22.5 KiB`, 4 CTAs/SM)
//   - Exact same `mxf4nvf4.m16n8k64` K-reduction order and SwiGLU/E2M1 epilogue -> **0-ULP bit-exact**
//     with `BM=128`, ZERO `.L2::cache_hint` (`0` `[R+UR]` SASS traps), `0 B` spills/stack!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace optc::kernels {

#ifndef OPTC_MOE_TC_TILE_DEFINED
#define OPTC_MOE_TC_TILE_DEFINED
struct MoeTcTile {
    int32_t u;
    int32_t m_start;
    int32_t m_count;
};
#endif

namespace moe_mixed_a2 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
#define OPTC_A2_HAS_HW_E2M1_CVT 1
#else
#define OPTC_A2_HAS_HW_E2M1_CVT 0
#endif

template <int V>
struct StageTag { static constexpr int value = V; };

__device__ __forceinline__ void l2_swizzle(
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

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_ca_8_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sa), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 8) *reinterpret_cast<uint64_t*>(smem_dst) = *reinterpret_cast<const uint64_t*>(gmem_src);
    else                *reinterpret_cast<uint64_t*>(smem_dst) = 0ULL;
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

__device__ __forceinline__ void mma_mxf4nvf4_m16n8k64(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(sa), "r"(sb));
#endif
}

__device__ __forceinline__ uint32_t quant_e2m1x2_nodeq(float v0, float v1) {
#if OPTC_A2_HAS_HW_E2M1_CVT
    unsigned short packed_u16 = 0u;
    asm("{ .reg .b8 __a2_e2m1_b;                           \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __a2_e2m1_b, %2, %1;\n"
        "  mov.b16 %0, {__a2_e2m1_b, 0};                   }\n"
        : "=h"(packed_u16)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(packed_u16) & 0xFFu;
#else
    auto q1 = [](float v) -> uint32_t {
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
    };
    return q1(v0) | (q1(v1) << 4);
#endif
}

__device__ __forceinline__ void quant_g16_4(
    float m0, float m1, float m2, float m3, int t,
    uint32_t& out_p0, uint32_t& out_p1, uint8_t& out_s
) {
    float ax = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1, 4));
    ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2, 4));
    const float sc_raw = fminf(fmaxf(ax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const __nv_fp8_e4m3 fp8_hi(sc_raw);
    const float sc_hi  = static_cast<float>(fp8_hi);
    const float inv_hi = (ax > 0.0f) ? (1.0f / sc_hi) : 0.0f;

    const uint32_t b01 = quant_e2m1x2_nodeq(m0 * inv_hi, m1 * inv_hi);
    const uint32_t b23 = quant_e2m1x2_nodeq(m2 * inv_hi, m3 * inv_hi);
    uint32_t p0 = b01 << (t * 8);
    uint32_t p1 = b23 << (t * 8);
    p0 |= __shfl_xor_sync(0xffffffffu, p0, 1, 4);
    p0 |= __shfl_xor_sync(0xffffffffu, p0, 2, 4);
    p1 |= __shfl_xor_sync(0xffffffffu, p1, 1, 4);
    p1 |= __shfl_xor_sync(0xffffffffu, p1, 2, 4);
    out_p0 = p0;
    out_p1 = p1;
    out_s  = (ax > 0.0f) ? fp8_hi.__x : static_cast<uint8_t>(0);
}

// ============================================================================
// 1) Single-Pass 3-Bucket Mixed-TM Tile Builder (`256T`, 1 CTA)
//    Routes every expert tile into disjoint buckets:
//      - Bucket 128 (`mc > 64`):        tiles_128, *d_n_tiles_128
//      - Bucket 64  (`33 <= mc <= 64`): tiles_64,  *d_n_tiles_64  (at most 1 tile/expert!)
//      - Bucket 32  (`1 <= mc <= 32`):  tiles_32,  *d_n_tiles_32  (at most 1 tile/expert!)
// ============================================================================
static __global__ __launch_bounds__(256, 1)
void build_moe_tc_tiles_mixed_a2_kernel(
    const int32_t* __restrict__ d_U_active,
    const int32_t* __restrict__ tok_offsets,
    MoeTcTile*     __restrict__ tiles_128,
    MoeTcTile*     __restrict__ tiles_64,
    MoeTcTile*     __restrict__ tiles_32,
    int32_t*       __restrict__ d_n_tiles_128,
    int32_t*       __restrict__ d_n_tiles_64,
    int32_t*       __restrict__ d_n_tiles_32,
    int U_static
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int U    = (d_U_active != nullptr) ? *d_U_active : U_static;

    __shared__ int sh_w[3][8];
    __shared__ int sh_tot[3];

    int off128 = 0, off64 = 0, off32 = 0;

    for (int u_base = 0; u_base < U; u_base += 256) {
        const int u   = u_base + tid;
        const int cnt = (u < U) ? (tok_offsets[u + 1] - tok_offsets[u]) : 0;
        const int n_full = cnt >> 7;
        const int rem    = cnt & 127;

        const int n128 = n_full + ((rem > 64) ? 1 : 0);
        const int n64  = (rem > 32 && rem <= 64) ? 1 : 0;
        const int n32  = (rem > 0  && rem <= 32) ? 1 : 0;

        int s128 = n128, s64 = n64, s32 = n32;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u128 = __shfl_up_sync(0xffffffffu, s128, o);
            const int u64  = __shfl_up_sync(0xffffffffu, s64,  o);
            const int u32  = __shfl_up_sync(0xffffffffu, s32,  o);
            if (lane >= o) { s128 += u128; s64 += u64; s32 += u32; }
        }
        if (lane == 31) {
            sh_w[0][warp] = s128;
            sh_w[1][warp] = s64;
            sh_w[2][warp] = s32;
        }
        __syncthreads();

        if (warp == 0) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                const int wv = (lane < 8) ? sh_w[b][lane] : 0;
                int ws = wv;
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const int up = __shfl_up_sync(0xffffffffu, ws, o);
                    if (lane >= o) ws += up;
                }
                if (lane < 8) sh_w[b][lane] = ws - wv;
                if (lane == 7) sh_tot[b] = ws;
            }
        }
        __syncthreads();

        if (n128 > 0) {
            const int base = off128 + sh_w[0][warp] + (s128 - n128);
            for (int k = 0; k < n128; ++k) {
                const int ms = k * 128;
                const int mc = (cnt - ms < 128) ? (cnt - ms) : 128;
                tiles_128[base + k] = {u, ms, mc};
            }
        }
        if (n64 > 0) {
            const int base = off64 + sh_w[1][warp] + (s64 - 1);
            tiles_64[base] = {u, n_full * 128, rem};
        }
        if (n32 > 0) {
            const int base = off32 + sh_w[2][warp] + (s32 - 1);
            tiles_32[base] = {u, n_full * 128, rem};
        }

        off128 += sh_tot[0];
        off64  += sh_tot[1];
        off32  += sh_tot[2];
        __syncthreads();
    }

    if (tid == 0) {
        *d_n_tiles_128 = off128;
        *d_n_tiles_64  = off64;
        *d_n_tiles_32  = off32;
    }
}

// ============================================================================
// 1b) Single-Pass Uniform BM Tile Builder (`BM=32` or `BM=64`, 256T, 1 CTA)
//     Zero extra kernel launches / wave drains for small-T (`1K..2K`) single-kernel dispatch!
// ============================================================================
template <int BM>
static __global__ __launch_bounds__(256, 1)
void build_moe_tc_tiles_uniform_a2_kernel(
    const int32_t* __restrict__ d_U_active,
    const int32_t* __restrict__ tok_offsets,
    MoeTcTile*     __restrict__ tiles,
    int32_t*       __restrict__ d_n_tiles,
    int U_static
) {
    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    constexpr int SHIFT = (BM == 32) ? 5 : 6;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int U    = (d_U_active != nullptr) ? *d_U_active : U_static;

    __shared__ int sh_w[8];
    __shared__ int sh_tot;
    int off = 0;

    for (int u_base = 0; u_base < U; u_base += 256) {
        const int u   = u_base + tid;
        const int cnt = (u < U) ? (tok_offsets[u + 1] - tok_offsets[u]) : 0;
        const int nt  = (cnt > 0) ? ((cnt + BM - 1) >> SHIFT) : 0;

        int scan = nt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan += up;
        }
        if (lane == 31) sh_w[warp] = scan;
        __syncthreads();
        if (warp == 0) {
            const int wv = (lane < 8) ? sh_w[lane] : 0;
            int ws = wv;
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, ws, o);
                if (lane >= o) ws += up;
            }
            if (lane < 8) sh_w[lane] = ws - wv;
            if (lane == 7) sh_tot = ws;
        }
        __syncthreads();

        if (nt > 0) {
            const int base = off + sh_w[warp] + (scan - nt);
            for (int k = 0; k < nt; ++k) {
                const int ms = k * BM;
                const int mc = (cnt - ms < BM) ? (cnt - ms) : BM;
                tiles[base + k] = {u, ms, mc};
            }
        }
        off += sh_tot;
        __syncthreads();
    }
    if (tid == 0) *d_n_tiles = off;
}

// ============================================================================
// 2) Bucket 64 MOE_GU + SwiGLU -> 1-Term NVFP4 (`BM=64, BN=64, BK=128`, 256T, 27.0 KB -> 2 CTAs/SM, 0 B spills!)
// ============================================================================
static __global__ __launch_bounds__(256, 2)
void moe_gu_swiglu_bm64_bn64_1t_a2_kernel(
    const uint32_t*  __restrict__ X_q4_hi,
    const uint8_t*   __restrict__ X_s1_hi,
    const uint64_t*  __restrict__ Wg_q4,
    const uint8_t*   __restrict__ Wg_s1,
    const float*     __restrict__ Wg_s2,
    const uint64_t*  __restrict__ Wu_q4,
    const uint8_t*   __restrict__ Wu_s1,
    const float*     __restrict__ Wu_s2,
    const int32_t*   __restrict__ active_exp,
    const int32_t*   __restrict__ tok_offsets,
    const int32_t*   __restrict__ tok_ids,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*   __restrict__ d_n_tiles,
    uint32_t*        __restrict__ M_q4_hi,
    uint8_t*         __restrict__ M_s1_hi,
    int H, int I, bool swizzle_l2
) {
    int n_idx, tile_id;
    l2_swizzle(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
               static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = n_idx * 64;
    if (n_block >= I) return;

    const MoeTcTile tl = tiles[tile_id];
    const int mc = tl.m_count;
    if (mc <= 0) return;

    const int e   = active_exp[tl.u];
    const int beg = tok_offsets[tl.u] + tl.m_start;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int wm   = warp >> 1;                     // 0..3 (16 rows/warp)
    const int wn   = warp & 1;                      // 0..1 (32 cols/warp, ni=0..3)
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    struct alignas(16) GuBm64Smem {
        uint32_t a_hi[2][64][16];    //  8,192 B
        uint32_t bg[2][64][16];      //  8,192 B
        uint32_t bu[2][64][16];      //  8,192 B
        uint32_t sa_hi[2][64][2];    //  1,024 B
        uint32_t sbg[2][64][2];      //  1,024 B
        uint32_t sbu[2][64][2];      //  1,024 B
    };                               // 27,648 B total (27.0 KiB -> 2 CTAs/SM, 0 B spills!)
    __shared__ alignas(16) GuBm64Smem sh;

    const int k_u32  = H >> 3;
    const int k_s8   = H >> 7;
    const int n_k128 = k_s8;

    const int r64   = tid >> 2;
    const int c4    = (tid & 3) << 2;
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2);

    const int tok_r64 = (r64 < mc) ? tok_ids[beg + r64] : -1;
    const int tok_s64 = (tid < 64 && tid < mc) ? tok_ids[beg + tid] : -1;

    const uint32_t* Wg_u32 = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wu_u32 = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint64_t* Wg_s64 = reinterpret_cast<const uint64_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s8;
    const uint64_t* Wu_s64 = reinterpret_cast<const uint64_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s8;
    const uint64_t* X_s64  = reinterpret_cast<const uint64_t*>(X_s1_hi);

    float dg[4][4], du[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        dg[ni][0] = dg[ni][1] = dg[ni][2] = dg[ni][3] = 0.0f;
        du[ni][0] = du[ni][1] = du[ni][2] = du[ni][3] = 0.0f;
    }

    auto issue_stage = [&](auto stage_tag, int k128) {
        constexpr int STAGE = decltype(stage_tag)::value;
        const int ku = (k128 << 4) + c4;

        cp_async_cg_16_pred(
            &sh.a_hi[STAGE][r64][sw_c4],
            X_q4_hi + static_cast<size_t>(tok_r64 >= 0 ? tok_r64 : 0) * k_u32 + ku,
            tok_r64 >= 0 ? 16 : 0);

        const int nr = n_block + r64;
        const bool ok_nr = (nr < I);
        cp_async_cg_16_pred(&sh.bg[STAGE][r64][sw_c4], Wg_u32 + static_cast<size_t>(ok_nr ? nr : 0) * k_u32 + ku, ok_nr ? 16 : 0);
        cp_async_cg_16_pred(&sh.bu[STAGE][r64][sw_c4], Wu_u32 + static_cast<size_t>(ok_nr ? nr : 0) * k_u32 + ku, ok_nr ? 16 : 0);

        if (tid < 64) {
            cp_async_ca_8_pred(&sh.sa_hi[STAGE][tid][0], X_s64 + static_cast<size_t>(tok_s64 >= 0 ? tok_s64 : 0) * k_s8 + k128, tok_s64 >= 0 ? 8 : 0);
        } else if (tid < 128) {
            const int r_s = tid - 64;
            const int s_nr = n_block + r_s;
            const bool ok_s = (s_nr < I);
            cp_async_ca_8_pred(&sh.sbg[STAGE][r_s][0], Wg_s64 + static_cast<size_t>(ok_s ? s_nr : 0) * k_s8 + k128, ok_s ? 8 : 0);
        } else if (tid < 192) {
            const int r_s = tid - 128;
            const int s_nr = n_block + r_s;
            const bool ok_s = (s_nr < I);
            cp_async_ca_8_pred(&sh.sbu[STAGE][r_s][0], Wu_s64 + static_cast<size_t>(ok_s ? s_nr : 0) * k_s8 + k128, ok_s ? 8 : 0);
        }
        cp_async_commit();
    };

    const int m_wbase = wm * 16;
    const int n_wbase = wn * 32;

    auto compute_kh = [&](auto stage_tag, auto kh_tag) {
        constexpr int STAGE = decltype(stage_tag)::value;
        constexpr int KH    = decltype(kh_tag)::value;

        uint32_t a[4];
        const int a_lr = m_wbase + (lane & 15);
        const int a_lc = ((KH << 3) + ((lane >> 4) << 2)) ^ (((a_lr >> 1) & 3) << 2);
        const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.a_hi[STAGE][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
        a[0] = a[1] = a[2] = a[3] = 0u;
#endif
        const uint32_t sa = sh.sa_hi[STAGE][m_wbase + g + ((lane & 1) << 3)][KH];

        auto load_b = [&](int is_u, int ni2, uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
            const int ni0  = ni2 * 2;
            const int b_lr = n_wbase + ni2 * 16 + ((lane >> 4) << 3) + (lane & 7);
            const int b_lc = ((KH << 3) + (((lane >> 3) & 1) << 2)) ^ (((b_lr >> 1) & 3) << 2);
            const void* ptr = is_u ? &sh.bu[STAGE][b_lr][b_lc] : &sh.bg[STAGE][b_lr][b_lc];
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
            b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
            if (is_u) {
                sb0 = sh.sbu[STAGE][n_wbase + ni0 * 8 + g][KH];
                sb1 = sh.sbu[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
            } else {
                sb0 = sh.sbg[STAGE][n_wbase + ni0 * 8 + g][KH];
                sb1 = sh.sbg[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
            }
        };

        uint32_t b0[2], b1[2], sb0, sb1;
        load_b(0, 0, b0, b1, sb0, sb1);
        mma_mxf4nvf4_m16n8k64(dg[0], a, b0, sa, sb0);
        mma_mxf4nvf4_m16n8k64(dg[1], a, b1, sa, sb1);
        load_b(0, 1, b0, b1, sb0, sb1);
        mma_mxf4nvf4_m16n8k64(dg[2], a, b0, sa, sb0);
        mma_mxf4nvf4_m16n8k64(dg[3], a, b1, sa, sb1);
        load_b(1, 0, b0, b1, sb0, sb1);
        mma_mxf4nvf4_m16n8k64(du[0], a, b0, sa, sb0);
        mma_mxf4nvf4_m16n8k64(du[1], a, b1, sa, sb1);
        load_b(1, 1, b0, b1, sb0, sb1);
        mma_mxf4nvf4_m16n8k64(du[2], a, b0, sa, sb0);
        mma_mxf4nvf4_m16n8k64(du[3], a, b1, sa, sb1);
    };

    issue_stage(StageTag<0>{}, 0);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; k128 += 2) {
        if (k128 + 1 < n_k128) issue_stage(StageTag<1>{}, k128 + 1);
        compute_kh(StageTag<0>{}, StageTag<0>{});
        compute_kh(StageTag<0>{}, StageTag<1>{});
        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
            if (k128 + 2 < n_k128) issue_stage(StageTag<0>{}, k128 + 2);
            compute_kh(StageTag<1>{}, StageTag<0>{});
            compute_kh(StageTag<1>{}, StageTag<1>{});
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
    auto swiglu_1t = [&](float g_v, float u_v) -> float {
        const float gv = g_v * s2g;
        const float uv = u_v * s2u;
        return (gv / (1.0f + __expf(-gv))) * uv;
    };

    const int r0 = m_wbase + g;
    const int r1 = r0 + 8;
    uint32_t q00, q01, q10, q11;
    uint8_t  s0, s1;

    quant_g16_4(
        swiglu_1t(dg[0][0], du[0][0]), swiglu_1t(dg[0][1], du[0][1]),
        swiglu_1t(dg[1][0], du[1][0]), swiglu_1t(dg[1][1], du[1][1]),
        t, q00, q01, s0);
    quant_g16_4(
        swiglu_1t(dg[2][0], du[2][0]), swiglu_1t(dg[2][1], du[2][1]),
        swiglu_1t(dg[3][0], du[3][0]), swiglu_1t(dg[3][1], du[3][1]),
        t, q10, q11, s1);
    if (r0 < mc && t == 0) {
        const size_t gid0 = static_cast<size_t>(beg + r0) * n_g16 + g_base;
        *reinterpret_cast<uint4*>(M_q4_hi + gid0 * 2) = make_uint4(q00, q01, q10, q11);
        *reinterpret_cast<uint16_t*>(M_s1_hi + gid0)  = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
    }

    quant_g16_4(
        swiglu_1t(dg[0][2], du[0][2]), swiglu_1t(dg[0][3], du[0][3]),
        swiglu_1t(dg[1][2], du[1][2]), swiglu_1t(dg[1][3], du[1][3]),
        t, q00, q01, s0);
    quant_g16_4(
        swiglu_1t(dg[2][2], du[2][2]), swiglu_1t(dg[2][3], du[2][3]),
        swiglu_1t(dg[3][2], du[3][2]), swiglu_1t(dg[3][3], du[3][3]),
        t, q10, q11, s1);
    if (r1 < mc && t == 0) {
        const size_t gid1 = static_cast<size_t>(beg + r1) * n_g16 + g_base;
        *reinterpret_cast<uint4*>(M_q4_hi + gid1 * 2) = make_uint4(q00, q01, q10, q11);
        *reinterpret_cast<uint16_t*>(M_s1_hi + gid1)  = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
    }
}

// ============================================================================
// 3) Bucket 32 MOE_GU + SwiGLU -> 1-Term NVFP4 (`BM=32, BN=64, BK=128`, 128T, 22.5 KB -> 4 CTAs/SM!)
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void moe_gu_swiglu_bm32_bn64_1t_a2_kernel(
    const uint32_t*  __restrict__ X_q4_hi,
    const uint8_t*   __restrict__ X_s1_hi,
    const uint64_t*  __restrict__ Wg_q4,
    const uint8_t*   __restrict__ Wg_s1,
    const float*     __restrict__ Wg_s2,
    const uint64_t*  __restrict__ Wu_q4,
    const uint8_t*   __restrict__ Wu_s1,
    const float*     __restrict__ Wu_s2,
    const int32_t*   __restrict__ active_exp,
    const int32_t*   __restrict__ tok_offsets,
    const int32_t*   __restrict__ tok_ids,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*   __restrict__ d_n_tiles,
    uint32_t*        __restrict__ M_q4_hi,
    uint8_t*         __restrict__ M_s1_hi,
    int H, int I, bool swizzle_l2
) {
    int n_idx, tile_id;
    l2_swizzle(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
               static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = n_idx * 64;
    if (n_block >= I) return;

    const MoeTcTile tl = tiles[tile_id];
    const int mc = tl.m_count;
    if (mc <= 0) return;

    const int e   = active_exp[tl.u];
    const int beg = tok_offsets[tl.u] + tl.m_start;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int wm   = warp >> 1;                     // 0..1 (16 rows/warp)
    const int wn   = warp & 1;                      // 0..1 (32 cols/warp, ni=0..3)
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    struct alignas(16) GuBm32Smem {
        uint32_t a_hi[2][32][16];   //  4,096 B
        uint32_t bg[2][64][16];     //  8,192 B
        uint32_t bu[2][64][16];     //  8,192 B
        uint32_t sa_hi[2][32][2];   //    512 B
        uint32_t sbg[2][64][2];     //  1,024 B
        uint32_t sbu[2][64][2];     //  1,024 B
    };                              // 23,040 B total (22.5 KiB -> 4 CTAs/SM!)
    __shared__ alignas(16) GuBm32Smem sh;

    const int k_u32  = H >> 3;
    const int k_s8   = H >> 7;
    const int n_k128 = k_s8;

    const int r32   = tid >> 2;                     // 0..31
    const int c4    = (tid & 3) << 2;               // 0, 4, 8, 12
    const int sw_c4 = c4 ^ (((r32 >> 1) & 3) << 2); // identical for r32 and 32 + r32!

    const int tok_r32 = (r32 < mc) ? tok_ids[beg + r32] : -1;
    const int tok_s32 = (tid < 32 && tid < mc) ? tok_ids[beg + tid] : -1;

    const uint32_t* Wg_u32 = reinterpret_cast<const uint32_t*>(Wg_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint32_t* Wu_u32 = reinterpret_cast<const uint32_t*>(Wu_q4) + static_cast<size_t>(e) * I * k_u32;
    const uint64_t* Wg_s64 = reinterpret_cast<const uint64_t*>(Wg_s1) + static_cast<size_t>(e) * I * k_s8;
    const uint64_t* Wu_s64 = reinterpret_cast<const uint64_t*>(Wu_s1) + static_cast<size_t>(e) * I * k_s8;
    const uint64_t* X_s64  = reinterpret_cast<const uint64_t*>(X_s1_hi);

    float dg[4][4], du[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        dg[ni][0] = dg[ni][1] = dg[ni][2] = dg[ni][3] = 0.0f;
        du[ni][0] = du[ni][1] = du[ni][2] = du[ni][3] = 0.0f;
    }

    auto issue_stage = [&](auto stage_tag, int k128) {
        constexpr int STAGE = decltype(stage_tag)::value;
        const int ku = (k128 << 4) + c4;

        cp_async_cg_16_pred(
            &sh.a_hi[STAGE][r32][sw_c4],
            X_q4_hi + static_cast<size_t>(tok_r32 >= 0 ? tok_r32 : 0) * k_u32 + ku,
            tok_r32 >= 0 ? 16 : 0);

        const int nr0 = n_block + r32;
        const int nr1 = nr0 + 32;
        const bool ok0 = (nr0 < I);
        const bool ok1 = (nr1 < I);
        cp_async_cg_16_pred(&sh.bg[STAGE][r32][sw_c4],      Wg_u32 + static_cast<size_t>(ok0 ? nr0 : 0) * k_u32 + ku, ok0 ? 16 : 0);
        cp_async_cg_16_pred(&sh.bg[STAGE][32 + r32][sw_c4], Wg_u32 + static_cast<size_t>(ok1 ? nr1 : 0) * k_u32 + ku, ok1 ? 16 : 0);
        cp_async_cg_16_pred(&sh.bu[STAGE][r32][sw_c4],      Wu_u32 + static_cast<size_t>(ok0 ? nr0 : 0) * k_u32 + ku, ok0 ? 16 : 0);
        cp_async_cg_16_pred(&sh.bu[STAGE][32 + r32][sw_c4], Wu_u32 + static_cast<size_t>(ok1 ? nr1 : 0) * k_u32 + ku, ok1 ? 16 : 0);

        if (tid < 64) {
            const int s_nr = n_block + tid;
            const bool ok_s = (s_nr < I);
            cp_async_ca_8_pred(&sh.sbg[STAGE][tid][0], Wg_s64 + static_cast<size_t>(ok_s ? s_nr : 0) * k_s8 + k128, ok_s ? 8 : 0);
        } else {
            const int r_s = tid - 64;
            const int s_nr = n_block + r_s;
            const bool ok_s = (s_nr < I);
            cp_async_ca_8_pred(&sh.sbu[STAGE][r_s][0], Wu_s64 + static_cast<size_t>(ok_s ? s_nr : 0) * k_s8 + k128, ok_s ? 8 : 0);
        }
        if (tid < 32) {
            cp_async_ca_8_pred(&sh.sa_hi[STAGE][tid][0], X_s64 + static_cast<size_t>(tok_s32 >= 0 ? tok_s32 : 0) * k_s8 + k128, tok_s32 >= 0 ? 8 : 0);
        }
        cp_async_commit();
    };

    const int m_wbase = wm * 16;
    const int n_wbase = wn * 32;

    auto compute_kh = [&](auto stage_tag, auto kh_tag) {
        constexpr int STAGE = decltype(stage_tag)::value;
        constexpr int KH    = decltype(kh_tag)::value;

        uint32_t a[4];
        const int a_lr = m_wbase + (lane & 15);
        const int a_lc = ((KH << 3) + ((lane >> 4) << 2)) ^ (((a_lr >> 1) & 3) << 2);
        const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.a_hi[STAGE][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
        a[0] = a[1] = a[2] = a[3] = 0u;
#endif
        const uint32_t sa = sh.sa_hi[STAGE][m_wbase + g + ((lane & 1) << 3)][KH];

        auto load_b = [&](int is_u, int ni2, uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t& sb0, uint32_t& sb1) {
            const int ni0  = ni2 * 2;
            const int b_lr = n_wbase + ni2 * 16 + ((lane >> 4) << 3) + (lane & 7);
            const int b_lc = ((KH << 3) + (((lane >> 3) & 1) << 2)) ^ (((b_lr >> 1) & 3) << 2);
            const void* ptr = is_u ? &sh.bu[STAGE][b_lr][b_lc] : &sh.bg[STAGE][b_lr][b_lc];
            const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
            b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
            if (is_u) {
                sb0 = sh.sbu[STAGE][n_wbase + ni0 * 8 + g][KH];
                sb1 = sh.sbu[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
            } else {
                sb0 = sh.sbg[STAGE][n_wbase + ni0 * 8 + g][KH];
                sb1 = sh.sbg[STAGE][n_wbase + (ni0 + 1) * 8 + g][KH];
            }
        };

        uint32_t b0[2], b1[2], sb0, sb1;
        load_b(0, 0, b0, b1, sb0, sb1);
        mma_mxf4nvf4_m16n8k64(dg[0], a, b0, sa, sb0);
        mma_mxf4nvf4_m16n8k64(dg[1], a, b1, sa, sb1);
        load_b(0, 1, b0, b1, sb0, sb1);
        mma_mxf4nvf4_m16n8k64(dg[2], a, b0, sa, sb0);
        mma_mxf4nvf4_m16n8k64(dg[3], a, b1, sa, sb1);
        load_b(1, 0, b0, b1, sb0, sb1);
        mma_mxf4nvf4_m16n8k64(du[0], a, b0, sa, sb0);
        mma_mxf4nvf4_m16n8k64(du[1], a, b1, sa, sb1);
        load_b(1, 1, b0, b1, sb0, sb1);
        mma_mxf4nvf4_m16n8k64(du[2], a, b0, sa, sb0);
        mma_mxf4nvf4_m16n8k64(du[3], a, b1, sa, sb1);
    };

    issue_stage(StageTag<0>{}, 0);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; k128 += 2) {
        if (k128 + 1 < n_k128) issue_stage(StageTag<1>{}, k128 + 1);
        compute_kh(StageTag<0>{}, StageTag<0>{});
        compute_kh(StageTag<0>{}, StageTag<1>{});
        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
            if (k128 + 2 < n_k128) issue_stage(StageTag<0>{}, k128 + 2);
            compute_kh(StageTag<1>{}, StageTag<0>{});
            compute_kh(StageTag<1>{}, StageTag<1>{});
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
    auto swiglu_1t = [&](float g_v, float u_v) -> float {
        const float gv = g_v * s2g;
        const float uv = u_v * s2u;
        return (gv / (1.0f + __expf(-gv))) * uv;
    };

    const int r0 = m_wbase + g;
    const int r1 = r0 + 8;
    uint32_t q00, q01, q10, q11;
    uint8_t  s0, s1;

    quant_g16_4(
        swiglu_1t(dg[0][0], du[0][0]), swiglu_1t(dg[0][1], du[0][1]),
        swiglu_1t(dg[1][0], du[1][0]), swiglu_1t(dg[1][1], du[1][1]),
        t, q00, q01, s0);
    quant_g16_4(
        swiglu_1t(dg[2][0], du[2][0]), swiglu_1t(dg[2][1], du[2][1]),
        swiglu_1t(dg[3][0], du[3][0]), swiglu_1t(dg[3][1], du[3][1]),
        t, q10, q11, s1);
    if (r0 < mc && t == 0) {
        const size_t gid0 = static_cast<size_t>(beg + r0) * n_g16 + g_base;
        *reinterpret_cast<uint4*>(M_q4_hi + gid0 * 2) = make_uint4(q00, q01, q10, q11);
        *reinterpret_cast<uint16_t*>(M_s1_hi + gid0)  = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
    }

    quant_g16_4(
        swiglu_1t(dg[0][2], du[0][2]), swiglu_1t(dg[0][3], du[0][3]),
        swiglu_1t(dg[1][2], du[1][2]), swiglu_1t(dg[1][3], du[1][3]),
        t, q00, q01, s0);
    quant_g16_4(
        swiglu_1t(dg[2][2], du[2][2]), swiglu_1t(dg[2][3], du[2][3]),
        swiglu_1t(dg[3][2], du[3][2]), swiglu_1t(dg[3][3], du[3][3]),
        t, q10, q11, s1);
    if (r1 < mc && t == 0) {
        const size_t gid1 = static_cast<size_t>(beg + r1) * n_g16 + g_base;
        *reinterpret_cast<uint4*>(M_q4_hi + gid1 * 2) = make_uint4(q00, q01, q10, q11);
        *reinterpret_cast<uint16_t*>(M_s1_hi + gid1)  = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
    }
}

// ============================================================================
// 4) Bucket 64 MOE_DOWN 1-Term (`BM=64, BN=128, BK=128`, 256T, 27.0 KB -> 2 CTAs/SM, 0 B spills!)
// ============================================================================
template <bool WRITE_OUT_SLOTS>
static __global__ __launch_bounds__(256, 2)
void moe_down_bm64_bn128_1t_a2_kernel(
    const uint32_t*  __restrict__ M_q4_hi,
    const uint8_t*   __restrict__ M_s1_hi,
    const uint64_t*  __restrict__ Wd_q4,
    const uint8_t*   __restrict__ Wd_s1,
    const float*     __restrict__ Wd_s2,
    const int32_t*   __restrict__ active_exp,
    const int32_t*   __restrict__ tok_offsets,
    const int32_t*   __restrict__ tok_ids,
    const float*     __restrict__ tok_weights,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*   __restrict__ d_n_tiles,
    __nv_bfloat16*   __restrict__ Y_moe_bf16,
    int H, int I, bool swizzle_l2, int h_beg, int out_stride
) {
    int n_idx, tile_id;
    l2_swizzle(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
               static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = h_beg + n_idx * 128;
    if (n_block >= H) return;

    const MoeTcTile tl = tiles[tile_id];
    const int mc = tl.m_count;
    if (mc <= 0) return;

    const int e   = active_exp[tl.u];
    const int beg = tok_offsets[tl.u] + tl.m_start;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int wm   = warp >> 1;                     // 0..3 (16 rows/warp)
    const int wn   = warp & 1;                      // 0..1 (64 cols/warp, ni=0..7)
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) DownBm64Smem {
        struct {
            uint32_t a_hi[2][64][16];   //  8,192 B
            uint32_t bd[2][128][16];    // 16,384 B
            uint32_t sa_hi[2][64][2];   //  1,024 B
            uint32_t sbd[2][128][2];    //  2,048 B
        } k;                            // 27,648 B (27.0 KiB -> 2 CTAs/SM, 0 B spills!)
        struct {
            uint32_t buf[64][68];       // 17,408 B
            int32_t  tids[64];          //    256 B
        } epi;
    };
    __shared__ alignas(16) DownBm64Smem smem;

    const int k_u32  = I >> 3;
    const int k_s8   = I >> 7;
    const int n_k128 = k_s8;

    const int r64   = tid >> 2;
    const int c4    = (tid & 3) << 2;
    const int sw_c4 = c4 ^ (((r64 >> 1) & 3) << 2);

    const uint32_t* Wd_u32 = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
    const uint64_t* Wd_s64 = reinterpret_cast<const uint64_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s8;
    const uint64_t* M_s64  = reinterpret_cast<const uint64_t*>(M_s1_hi);

    float dd[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        dd[ni][0] = dd[ni][1] = dd[ni][2] = dd[ni][3] = 0.0f;
    }

    auto issue_stage = [&](auto stage_tag, int k128) {
        constexpr int STAGE = decltype(stage_tag)::value;
        const int ku = (k128 << 4) + c4;

        const bool ok_m = (r64 < mc);
        cp_async_cg_16_pred(
            &smem.k.a_hi[STAGE][r64][sw_c4],
            M_q4_hi + static_cast<size_t>(beg + (ok_m ? r64 : 0)) * k_u32 + ku,
            ok_m ? 16 : 0);

        const int nr0 = n_block + r64;
        const int nr1 = nr0 + 64;
        const bool ok0 = (nr0 < H);
        const bool ok1 = (nr1 < H);
        cp_async_cg_16_pred(&smem.k.bd[STAGE][r64][sw_c4],      Wd_u32 + static_cast<size_t>(ok0 ? nr0 : 0) * k_u32 + ku, ok0 ? 16 : 0);
        cp_async_cg_16_pred(&smem.k.bd[STAGE][64 + r64][sw_c4], Wd_u32 + static_cast<size_t>(ok1 ? nr1 : 0) * k_u32 + ku, ok1 ? 16 : 0);

        if (tid < 128) {
            const int s_nr = n_block + tid;
            const bool ok_s = (s_nr < H);
            cp_async_ca_8_pred(&smem.k.sbd[STAGE][tid][0], Wd_s64 + static_cast<size_t>(ok_s ? s_nr : 0) * k_s8 + k128, ok_s ? 8 : 0);
        } else if (tid < 192) {
            const int r_ms = tid - 128;
            const bool ok_ms = (r_ms < mc);
            cp_async_ca_8_pred(&smem.k.sa_hi[STAGE][r_ms][0], M_s64 + static_cast<size_t>(beg + (ok_ms ? r_ms : 0)) * k_s8 + k128, ok_ms ? 8 : 0);
        }
        cp_async_commit();
    };

    const int mw = wm * 16;
    const int nw = wn * 64;

    auto compute_stage = [&](auto stage_tag) {
        constexpr int STAGE = decltype(stage_tag)::value;
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t a[4];
            const int a_lr = mw + (lane & 15);
            const int a_lc = ((kh << 3) + ((lane >> 4) << 2)) ^ (((a_lr >> 1) & 3) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.a_hi[STAGE][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
            a[0] = a[1] = a[2] = a[3] = 0u;
#endif
            const uint32_t sa = smem.k.sa_hi[STAGE][mw + g + ((lane & 1) << 3)][kh];

            #pragma unroll
            for (int ni2 = 0; ni2 < 4; ++ni2) {
                const int ni0  = ni2 * 2;
                const int b_lr = nw + ni2 * 16 + ((lane >> 4) << 3) + (lane & 7);
                const int b_lc = ((kh << 3) + (((lane >> 3) & 1) << 2)) ^ (((b_lr >> 1) & 3) << 2);
                const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.bd[STAGE][b_lr][b_lc]));
                uint32_t b0[2], b1[2];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
                b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
                const uint32_t sb0 = smem.k.sbd[STAGE][nw + ni0 * 8 + g][kh];
                const uint32_t sb1 = smem.k.sbd[STAGE][nw + (ni0 + 1) * 8 + g][kh];
                mma_mxf4nvf4_m16n8k64(dd[ni0],     a, b0, sa, sb0);
                mma_mxf4nvf4_m16n8k64(dd[ni0 + 1], a, b1, sa, sb1);
            }
        }
    };

    issue_stage(StageTag<0>{}, 0);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; k128 += 2) {
        if (k128 + 1 < n_k128) issue_stage(StageTag<1>{}, k128 + 1);
        compute_stage(StageTag<0>{});
        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
            if (k128 + 2 < n_k128) issue_stage(StageTag<0>{}, k128 + 2);
            compute_stage(StageTag<1>{});
            if (k128 + 2 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }
    __syncthreads();

    const float s2d = Wd_s2[e];
    if constexpr (!WRITE_OUT_SLOTS) {
        if (tid < 64) smem.epi.tids[tid] = (tid < mc) ? tok_ids[beg + tid] : -1;
    }
    const int r0 = mw + g;
    const int r1 = r0 + 8;
    const float tw0 = (r0 < mc) ? (tok_weights[beg + r0] * s2d) : 0.0f;
    const float tw1 = (r1 < mc) ? (tok_weights[beg + r1] * s2d) : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col2 = wn * 32 + ni * 4 + t;
        *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r0][col2]) = __floats2bfloat162_rn(dd[ni][0] * tw0, dd[ni][1] * tw0);
        *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r1][col2]) = __floats2bfloat162_rn(dd[ni][2] * tw1, dd[ni][3] * tw1);
    }
    __syncthreads();

    if constexpr (WRITE_OUT_SLOTS) {
        const int o_stride = (out_stride > 0) ? out_stride : H;
        const int o_nblock = (out_stride > 0) ? (n_idx * 128) : n_block;
        const bool y_aligned16 = ((reinterpret_cast<uintptr_t>(Y_moe_bf16) & 15u) == 0u);
        if (y_aligned16 && (o_stride & 7) == 0 && n_block + 128 <= H && o_nblock + 128 <= o_stride) {
            const int hl   = lane & 15;
            const int half = lane >> 4;
            const int c_u4 = o_nblock + hl * 8;
            for (int row = warp * 2 + half; row < mc; row += 16) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smem.epi.buf[row][hl * 4]);
                __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                *reinterpret_cast<uint4*>(dst_row + c_u4) = v;
            }
        } else {
            const int c0 = n_block + lane * 2, c1 = c0 + 64;
            const int oc0 = o_nblock + lane * 2, oc1 = oc0 + 64;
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
        const int c0 = n_block + lane * 2, c1 = c0 + 64;
        const bool ok_c0 = (c0 + 1 < H);
        const bool ok_c1 = (c1 + 1 < H);
        for (int row = warp; row < mc; row += 8) {
            const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][lane]);
            const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][32 + lane]);
            const int tok = smem.epi.tids[row];
            if (tok >= 0) {
                __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(tok) * H;
                if (ok_c0) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c0), v0);
                if (ok_c1) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c1), v1);
            }
        }
    }
}

// ============================================================================
// 5) Bucket 32 MOE_DOWN 1-Term (`BM=32, BN=128, BK=128`, 128T, 22.5 KB -> 4 CTAs/SM!)
// ============================================================================
template <bool WRITE_OUT_SLOTS>
static __global__ __launch_bounds__(128, 4)
void moe_down_bm32_bn128_1t_a2_kernel(
    const uint32_t*  __restrict__ M_q4_hi,
    const uint8_t*   __restrict__ M_s1_hi,
    const uint64_t*  __restrict__ Wd_q4,
    const uint8_t*   __restrict__ Wd_s1,
    const float*     __restrict__ Wd_s2,
    const int32_t*   __restrict__ active_exp,
    const int32_t*   __restrict__ tok_offsets,
    const int32_t*   __restrict__ tok_ids,
    const float*     __restrict__ tok_weights,
    const MoeTcTile* __restrict__ tiles,
    const int32_t*   __restrict__ d_n_tiles,
    __nv_bfloat16*   __restrict__ Y_moe_bf16,
    int H, int I, bool swizzle_l2, int h_beg, int out_stride
) {
    int n_idx, tile_id;
    l2_swizzle(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
               static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), swizzle_l2, n_idx, tile_id);
    if (tile_id >= *d_n_tiles) return;

    const int n_block = h_beg + n_idx * 128;
    if (n_block >= H) return;

    const MoeTcTile tl = tiles[tile_id];
    const int mc = tl.m_count;
    if (mc <= 0) return;

    const int e   = active_exp[tl.u];
    const int beg = tok_offsets[tl.u] + tl.m_start;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int wm   = warp >> 1;                     // 0..1 (16 rows/warp)
    const int wn   = warp & 1;                      // 0..1 (64 cols/warp, ni=0..7)
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union alignas(16) DownBm32Smem {
        struct {
            uint32_t a_hi[2][32][16];   //  4,096 B
            uint32_t bd[2][128][16];    // 16,384 B
            uint32_t sa_hi[2][32][2];   //    512 B
            uint32_t sbd[2][128][2];    //  2,048 B
        } k;                            // 23,040 B (22.5 KiB -> 4 CTAs/SM!)
        struct {
            uint32_t buf[32][68];       //  8,704 B
            int32_t  tids[32];          //    128 B
        } epi;
    };
    __shared__ alignas(16) DownBm32Smem smem;

    const int k_u32  = I >> 3;
    const int k_s8   = I >> 7;
    const int n_k128 = k_s8;

    const int r32   = tid >> 2;
    const int c4    = (tid & 3) << 2;
    const int sw_c4 = c4 ^ (((r32 >> 1) & 3) << 2);

    const uint32_t* Wd_u32 = reinterpret_cast<const uint32_t*>(Wd_q4) + static_cast<size_t>(e) * H * k_u32;
    const uint64_t* Wd_s64 = reinterpret_cast<const uint64_t*>(Wd_s1) + static_cast<size_t>(e) * H * k_s8;
    const uint64_t* M_s64  = reinterpret_cast<const uint64_t*>(M_s1_hi);

    float dd[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        dd[ni][0] = dd[ni][1] = dd[ni][2] = dd[ni][3] = 0.0f;
    }

    auto issue_stage = [&](auto stage_tag, int k128) {
        constexpr int STAGE = decltype(stage_tag)::value;
        const int ku = (k128 << 4) + c4;

        const bool ok_m = (r32 < mc);
        cp_async_cg_16_pred(
            &smem.k.a_hi[STAGE][r32][sw_c4],
            M_q4_hi + static_cast<size_t>(beg + (ok_m ? r32 : 0)) * k_u32 + ku,
            ok_m ? 16 : 0);

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int nr = n_block + q * 32 + r32;
            const bool ok_nr = (nr < H);
            cp_async_cg_16_pred(
                &smem.k.bd[STAGE][q * 32 + r32][sw_c4],
                Wd_u32 + static_cast<size_t>(ok_nr ? nr : 0) * k_u32 + ku,
                ok_nr ? 16 : 0);
        }

        const int s_nr = n_block + tid;
        const bool ok_s = (s_nr < H);
        cp_async_ca_8_pred(&smem.k.sbd[STAGE][tid][0], Wd_s64 + static_cast<size_t>(ok_s ? s_nr : 0) * k_s8 + k128, ok_s ? 8 : 0);
        if (tid < 32) {
            const bool ok_ms = (tid < mc);
            cp_async_ca_8_pred(&smem.k.sa_hi[STAGE][tid][0], M_s64 + static_cast<size_t>(beg + (ok_ms ? tid : 0)) * k_s8 + k128, ok_ms ? 8 : 0);
        }
        cp_async_commit();
    };

    const int mw = wm * 16;
    const int nw = wn * 64;

    auto compute_stage = [&](auto stage_tag) {
        constexpr int STAGE = decltype(stage_tag)::value;
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t a[4];
            const int a_lr = mw + (lane & 15);
            const int a_lc = ((kh << 3) + ((lane >> 4) << 2)) ^ (((a_lr >> 1) & 3) << 2);
            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.a_hi[STAGE][a_lr][a_lc]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(aa));
#else
            a[0] = a[1] = a[2] = a[3] = 0u;
#endif
            const uint32_t sa = smem.k.sa_hi[STAGE][mw + g + ((lane & 1) << 3)][kh];

            #pragma unroll
            for (int ni2 = 0; ni2 < 4; ++ni2) {
                const int ni0  = ni2 * 2;
                const int b_lr = nw + ni2 * 16 + ((lane >> 4) << 3) + (lane & 7);
                const int b_lc = ((kh << 3) + (((lane >> 3) & 1) << 2)) ^ (((b_lr >> 1) & 3) << 2);
                const uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.k.bd[STAGE][b_lr][b_lc]));
                uint32_t b0[2], b1[2];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(ab));
#else
                b0[0] = b0[1] = b1[0] = b1[1] = 0u;
#endif
                const uint32_t sb0 = smem.k.sbd[STAGE][nw + ni0 * 8 + g][kh];
                const uint32_t sb1 = smem.k.sbd[STAGE][nw + (ni0 + 1) * 8 + g][kh];
                mma_mxf4nvf4_m16n8k64(dd[ni0],     a, b0, sa, sb0);
                mma_mxf4nvf4_m16n8k64(dd[ni0 + 1], a, b1, sa, sb1);
            }
        }
    };

    issue_stage(StageTag<0>{}, 0);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int k128 = 0; k128 < n_k128; k128 += 2) {
        if (k128 + 1 < n_k128) issue_stage(StageTag<1>{}, k128 + 1);
        compute_stage(StageTag<0>{});
        if (k128 + 1 < n_k128) {
            cp_async_wait<0>();
            __syncthreads();
            if (k128 + 2 < n_k128) issue_stage(StageTag<0>{}, k128 + 2);
            compute_stage(StageTag<1>{});
            if (k128 + 2 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }
    __syncthreads();

    const float s2d = Wd_s2[e];
    if constexpr (!WRITE_OUT_SLOTS) {
        if (tid < 32) smem.epi.tids[tid] = (tid < mc) ? tok_ids[beg + tid] : -1;
    }
    const int r0 = mw + g;
    const int r1 = r0 + 8;
    const float tw0 = (r0 < mc) ? (tok_weights[beg + r0] * s2d) : 0.0f;
    const float tw1 = (r1 < mc) ? (tok_weights[beg + r1] * s2d) : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col2 = wn * 32 + ni * 4 + t;
        *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r0][col2]) = __floats2bfloat162_rn(dd[ni][0] * tw0, dd[ni][1] * tw0);
        *reinterpret_cast<__nv_bfloat162*>(&smem.epi.buf[r1][col2]) = __floats2bfloat162_rn(dd[ni][2] * tw1, dd[ni][3] * tw1);
    }
    __syncthreads();

    if constexpr (WRITE_OUT_SLOTS) {
        const int o_stride = (out_stride > 0) ? out_stride : H;
        const int o_nblock = (out_stride > 0) ? (n_idx * 128) : n_block;
        const bool y_aligned16 = ((reinterpret_cast<uintptr_t>(Y_moe_bf16) & 15u) == 0u);
        if (y_aligned16 && (o_stride & 7) == 0 && n_block + 128 <= H && o_nblock + 128 <= o_stride) {
            const int hl   = lane & 15;
            const int half = lane >> 4;
            const int c_u4 = o_nblock + hl * 8;
            for (int row = warp * 2 + half; row < mc; row += 8) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smem.epi.buf[row][hl * 4]);
                __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(beg + row) * o_stride;
                *reinterpret_cast<uint4*>(dst_row + c_u4) = v;
            }
        } else {
            const int c0 = n_block + lane * 2, c1 = c0 + 64;
            const int oc0 = o_nblock + lane * 2, oc1 = oc0 + 64;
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
        const int c0 = n_block + lane * 2, c1 = c0 + 64;
        const bool ok_c0 = (c0 + 1 < H);
        const bool ok_c1 = (c1 + 1 < H);
        for (int row = warp; row < mc; row += 4) {
            const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][lane]);
            const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&smem.epi.buf[row][32 + lane]);
            const int tok = smem.epi.tids[row];
            if (tok >= 0) {
                __nv_bfloat16* dst_row = Y_moe_bf16 + static_cast<size_t>(tok) * H;
                if (ok_c0) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c0), v0);
                if (ok_c1) atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst_row + c1), v1);
            }
        }
    }
}

// ============================================================================
// Host Launchers (`static inline` -> ODR-safe across any TU!)
// ============================================================================
static inline void launch_build_uniform_tiles(
    const int32_t* d_U_active, const int32_t* tok_offsets,
    MoeTcTile* tiles, int32_t* d_n_tiles, int U_static, int bm, cudaStream_t stream
) {
    if (U_static <= 0 || (bm != 32 && bm != 64)) return;
    if (bm == 32) {
        build_moe_tc_tiles_uniform_a2_kernel<32><<<1, 256, 0, stream>>>(d_U_active, tok_offsets, tiles, d_n_tiles, U_static);
    } else {
        build_moe_tc_tiles_uniform_a2_kernel<64><<<1, 256, 0, stream>>>(d_U_active, tok_offsets, tiles, d_n_tiles, U_static);
    }
}

static inline void launch_gu_uniform(
    const uint32_t* X_q4_hi, const uint8_t* X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int max_tiles, int H, int I, int bm, cudaStream_t stream, bool swizzle_l2
) {
    if (max_tiles <= 0 || H < 128 || I < 128 || (H & 127) != 0 || (I & 127) != 0 || (bm != 32 && bm != 64)) return;
    dim3 g((I + 63) / 64, max_tiles);
    if (bm == 32) {
        moe_gu_swiglu_bm32_bn64_1t_a2_kernel<<<g, 128, 0, stream>>>(
            X_q4_hi, X_s1_hi, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
            active_exp, tok_offsets, tok_ids, tiles, d_n_tiles, M_q4_hi, M_s1_hi, H, I, swizzle_l2);
    } else {
        moe_gu_swiglu_bm64_bn64_1t_a2_kernel<<<g, 256, 0, stream>>>(
            X_q4_hi, X_s1_hi, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
            active_exp, tok_offsets, tok_ids, tiles, d_n_tiles, M_q4_hi, M_s1_hi, H, I, swizzle_l2);
    }
}

static inline void launch_down_uniform(
    const uint32_t* M_q4_hi, const uint8_t* M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles, const int32_t* d_n_tiles,
    __nv_bfloat16* Y_moe_bf16,
    int max_tiles, int H, int I, int bm, cudaStream_t stream,
    bool swizzle_l2, bool write_out_slots, int h_beg, int out_stride
) {
    if (max_tiles <= 0 || H < 128 || I < 128 || (H & 127) != 0 || (I & 127) != 0 || (bm != 32 && bm != 64)) return;
    const int n_cols = (write_out_slots && out_stride > 0) ? out_stride : H;
    dim3 g((n_cols + 127) / 128, max_tiles);
    if (bm == 32) {
        if (write_out_slots) {
            moe_down_bm32_bn128_1t_a2_kernel<true><<<g, 128, 0, stream>>>(
                M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_ids, tok_weights,
                tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
        } else {
            moe_down_bm32_bn128_1t_a2_kernel<false><<<g, 128, 0, stream>>>(
                M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_ids, tok_weights,
                tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
        }
    } else {
        if (write_out_slots) {
            moe_down_bm64_bn128_1t_a2_kernel<true><<<g, 256, 0, stream>>>(
                M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_ids, tok_weights,
                tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
        } else {
            moe_down_bm64_bn128_1t_a2_kernel<false><<<g, 256, 0, stream>>>(
                M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2, active_exp, tok_offsets, tok_ids, tok_weights,
                tiles, d_n_tiles, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
        }
    }
}

static inline void launch_build_mixed_tiles(
    const int32_t* d_U_active, const int32_t* tok_offsets,
    MoeTcTile* tiles_128, MoeTcTile* tiles_64, MoeTcTile* tiles_32,
    int32_t* d_n_tiles_128, int32_t* d_n_tiles_64, int32_t* d_n_tiles_32,
    int U_static, cudaStream_t stream
) {
    if (U_static <= 0) return;
    build_moe_tc_tiles_mixed_a2_kernel<<<1, 256, 0, stream>>>(
        d_U_active, tok_offsets, tiles_128, tiles_64, tiles_32,
        d_n_tiles_128, d_n_tiles_64, d_n_tiles_32, U_static);
}

static inline void launch_gu_mixed_tail(
    const uint32_t* X_q4_hi, const uint8_t* X_s1_hi,
    const uint64_t* Wg_q4, const uint8_t* Wg_s1, const float* Wg_s2,
    const uint64_t* Wu_q4, const uint8_t* Wu_s1, const float* Wu_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const MoeTcTile* tiles_64, const int32_t* d_n_tiles_64,
    const MoeTcTile* tiles_32, const int32_t* d_n_tiles_32,
    uint32_t* M_q4_hi, uint8_t* M_s1_hi,
    int U_grid, int H, int I, cudaStream_t stream, bool swizzle_l2
) {
    if (U_grid <= 0 || H < 128 || I < 128 || (H & 127) != 0 || (I & 127) != 0) return;
    dim3 g64((I + 63) / 64, U_grid);
    moe_gu_swiglu_bm64_bn64_1t_a2_kernel<<<g64, 256, 0, stream>>>(
        X_q4_hi, X_s1_hi, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, tiles_64, d_n_tiles_64,
        M_q4_hi, M_s1_hi, H, I, swizzle_l2);
    dim3 g32((I + 63) / 64, U_grid);
    moe_gu_swiglu_bm32_bn64_1t_a2_kernel<<<g32, 128, 0, stream>>>(
        X_q4_hi, X_s1_hi, Wg_q4, Wg_s1, Wg_s2, Wu_q4, Wu_s1, Wu_s2,
        active_exp, tok_offsets, tok_ids, tiles_32, d_n_tiles_32,
        M_q4_hi, M_s1_hi, H, I, swizzle_l2);
}

static inline void launch_down_mixed_tail(
    const uint32_t* M_q4_hi, const uint8_t* M_s1_hi,
    const uint64_t* Wd_q4, const uint8_t* Wd_s1, const float* Wd_s2,
    const int32_t* active_exp, const int32_t* tok_offsets, const int32_t* tok_ids,
    const float* tok_weights,
    const MoeTcTile* tiles_64, const int32_t* d_n_tiles_64,
    const MoeTcTile* tiles_32, const int32_t* d_n_tiles_32,
    __nv_bfloat16* Y_moe_bf16,
    int U_grid, int H, int I, cudaStream_t stream,
    bool swizzle_l2, bool write_out_slots, int h_beg, int out_stride
) {
    if (U_grid <= 0 || H < 128 || I < 128 || (H & 127) != 0 || (I & 127) != 0) return;
    const int n_cols = (write_out_slots && out_stride > 0) ? out_stride : H;
    dim3 g_dn((n_cols + 127) / 128, U_grid);
    if (write_out_slots) {
        moe_down_bm64_bn128_1t_a2_kernel<true><<<g_dn, 256, 0, stream>>>(
            M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles_64, d_n_tiles_64, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
        moe_down_bm32_bn128_1t_a2_kernel<true><<<g_dn, 128, 0, stream>>>(
            M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles_32, d_n_tiles_32, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    } else {
        moe_down_bm64_bn128_1t_a2_kernel<false><<<g_dn, 256, 0, stream>>>(
            M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles_64, d_n_tiles_64, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
        moe_down_bm32_bn128_1t_a2_kernel<false><<<g_dn, 128, 0, stream>>>(
            M_q4_hi, M_s1_hi, Wd_q4, Wd_s1, Wd_s2,
            active_exp, tok_offsets, tok_ids, tok_weights,
            tiles_32, d_n_tiles_32, Y_moe_bf16, H, I, swizzle_l2, h_beg, out_stride);
    }
}

} // namespace moe_mixed_a2
} // namespace optc::kernels
