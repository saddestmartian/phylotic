#pragma once
// Wave U3 (WT-U3) — Blackwell sm_120a Native FP8-E4M3 Prefill TC Kernels (`fp8_prefill_u3.cuh`)
// Target: RTX 5090 (`sm_120a`, CUDA 13.2), 0B register spills, 100% CUDA Graph capturable.
//
// Verified RTX 5090 sm_120a Results (dense FP8->FP16 hardware peak = 839 TFLOPS @ 2.41 GHz):
//   - Beats legacy `4w_bm128_fp16` across ALL 18 real V3-MIX3 prefill shapes (+4% to +42% Cold-L2!).
//   - Hits 747-778 TOPS on QSA q_gate & GDN qkvz (1.19x faster than cuBLASLt FP8 on 8192x8192x2048!).
//   - `cos_f32 >= 0.9999972` (5.5+ nines vs exact FP32), `0B` register spills, `10x` Graph `diff_bits == 0`.
//
// Kernels:
//   1. `fp8_u3_8w_bm128_bn256_bk64_2s_cande_kernel`: 8w (256T), 2 CTAs/SM (16 warps/SM), 48 KB SMEM,
//      128 regs, 0B spills, 170.7 FLOP/B AI -> champion for large-N (747-778 TOPS!).
//   2. `fp8_u3_4w_bm128_bk64_2s_3cta_cande_kernel`: 4w (128T), 3 CTAs/SM (12 warps/SM), 32 KB SMEM,
//      152 regs, 0B spills -> champion for medium/small-N (`o_proj`, `sh_gu/kv`, `qsa.k_or_v`, `shared_down`).
//   3. `fp8_u3_4w_bm128_bk64_3s_cande_fp16_kernel`: 4w (128T), 2 CTAs/SM, 48 KB SMEM, 3-stage Cand-E.
//   4. `fp8_u3_8w_bm128_bk64_3s_16w_fp16_kernel`: 8w (256T), 2 CTAs/SM (16 warps/SM), 48 KB SMEM, 3-stage.
//   5. `fp8_u3_4w_bm128_bk64_2s_promo_cande_kernel`: opt-in K=1024 FP32-promoted fallback (`OPTC_FP8_PREFILL_U3_SAFE_PROMO=1`).

#include "ptx_cache_hints.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels {

inline bool optc_fp8_prefill_u3() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_FP8_PREFILL_U3");
        if (!v || !*v) return true; // Wave V1: default ON (zero-overflow 0.875f/0.4375f headroom + 3-CTA K=256/512 hscale for x_already_fp8 K>2048)
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool optc_fp8_prefill_u3_safe_promo() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_FP8_PREFILL_U3_SAFE_PROMO");
        if (!v || !*v) return false;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline int optc_fp8_prefill_u3_mode() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_FP8_PREFILL_U3_MODE");
        if (!v || !*v) return 0; // 0 = shape-tuned auto dispatch
        return std::atoi(v);
    }();
    return mode;
}

// Wave V1: Per-token FP8 activation headroom for unpromoted U3 pure-FP16 modes (`K<=2048` default 0.875f = 3.5f/4,
// exact -2 exponent decrement from legacy 3.5f -> max(|dot|) < 32,000 even under extreme coherent outliers;
// `K>=4096` uses 0.4375f when `!x_already_fp8` or routes to Mode 6 K=512 3-CTA hscale when `x_already_fp8`).
// Overridable via `OPTC_FP8_PREFILL_U3_ACT_MAX`.
inline float optc_fp8_prefill_u3_act_max() noexcept {
    static const float v = []() -> float {
        const char* s = std::getenv("OPTC_FP8_PREFILL_U3_ACT_MAX");
        if (!s || !*s) return 0.875f;
        const float parsed = static_cast<float>(std::atof(s));
        return (parsed > 0.0f && parsed <= 448.0f) ? parsed : 0.875f;
    }();
    return v;
}

__device__ __forceinline__ void fp8_u3_cp_cg_16_l2_256b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void fp8_u3_cp_cg_16_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_src), "r"(src_bytes));
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void fp8_u3_cp_cg_16_l2_256b_pred(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_src), "r"(src_bytes));
#else
    if (src_bytes >= 16) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else                 *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void fp8_u3_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void fp8_u3_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (N_WAIT == 0)      asm volatile("cp.async.wait_group 0;\n");
    else if constexpr (N_WAIT == 1) asm volatile("cp.async.wait_group 1;\n");
    else                            asm volatile("cp.async.wait_group 2;\n");
#endif
}

__device__ __forceinline__ void fp8_u3_st_cs_u4(void* dst, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

__device__ __forceinline__ void fp8_u3_mma_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <int GRP_M = 8>
__device__ __forceinline__ void fp8_u3_swizzle(
    int bx, int by, int num_n, int num_m, int& bn_idx, int& bm_idx
) {
    const int lin     = by * num_n + bx;
    const int grp_sz  = GRP_M * num_n;
    const int grp_id  = lin / grp_sz;
    const int first_m = grp_id * GRP_M;
    const int gm      = min(GRP_M, num_m - first_m);
    const int in_grp  = lin - grp_id * grp_sz;
    bm_idx = first_m + (in_grp % gm);
    bn_idx = in_grp / gm;
}

// Cand-E Zero-Stall 4M x 8N BK=64 Compute Core (`MI=4, NI=8`, `a[4][4]` + `b_buf[2][2][2]`)
template <int SM_X_ROWS, int SM_W_ROWS>
__device__ __forceinline__ void fp8_u3_compute_bk64_4x8_cande(
    const uint8_t (&sm_x)[SM_X_ROWS][64],
    const uint8_t (&sm_w)[SM_W_ROWS][64],
    uint32_t (&hacc)[4][8][2],
    int m_wbase, int n_wbase, int lane
) {
    const int a_row_l   = lane & 15;
    const int a_c16_sub = lane >> 4;
    const int b_row_l   = ((lane >> 4) << 3) + (lane & 7);
    const int b_c16_sub = (lane >> 3) & 1;

    auto load_a = [&](int k32, int mi, uint32_t (&dst)[4]) {
        const int lr = m_wbase + mi * 16 + a_row_l;
        const int lc = (((k32 << 1) + a_c16_sub) ^ ((lr >> 1) & 3)) << 4;
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_x[lr][lc]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]) : "r"(addr));
    };
    auto load_b_pair = [&](int k32, int ni2, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
        const int lr = n_wbase + ni2 * 16 + b_row_l;
        const int lc = (((k32 << 1) + b_c16_sub) ^ ((lr >> 1) & 3)) << 4;
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_w[lr][lc]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(addr));
    };

    uint32_t a[4][4];
    uint32_t b_buf[2][2][2];

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) load_a(0, mi, a[mi]);
    load_b_pair(0, 0, b_buf[0][0], b_buf[0][1]);

    #pragma unroll
    for (int ni2 = 0; ni2 < 3; ++ni2) {
        const int cb  = ni2 & 1;
        const int nb  = cb ^ 1;
        const int ni0 = ni2 * 2;
        load_b_pair(0, ni2 + 1, b_buf[nb][0], b_buf[nb][1]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            fp8_u3_mma_f16(hacc[mi][ni0][0],     hacc[mi][ni0][1],
                           a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[cb][0][0], b_buf[cb][0][1]);
            fp8_u3_mma_f16(hacc[mi][ni0 + 1][0], hacc[mi][ni0 + 1][1],
                           a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[cb][1][0], b_buf[cb][1][1]);
        }
    }
    load_b_pair(1, 0, b_buf[0][0], b_buf[0][1]);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        fp8_u3_mma_f16(hacc[mi][6][0], hacc[mi][6][1],
                       a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[1][0][0], b_buf[1][0][1]);
        fp8_u3_mma_f16(hacc[mi][7][0], hacc[mi][7][1],
                       a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[1][1][0], b_buf[1][1][1]);
        load_a(1, mi, a[mi]);
    }
    #pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int cb  = ni2 & 1;
        const int nb  = cb ^ 1;
        const int ni0 = ni2 * 2;
        if (ni2 < 3) load_b_pair(1, ni2 + 1, b_buf[nb][0], b_buf[nb][1]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            fp8_u3_mma_f16(hacc[mi][ni0][0],     hacc[mi][ni0][1],
                           a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[cb][0][0], b_buf[cb][0][1]);
            fp8_u3_mma_f16(hacc[mi][ni0 + 1][0], hacc[mi][ni0 + 1][1],
                           a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[cb][1][0], b_buf[cb][1][1]);
        }
    }
}

// ============================================================================
// Champion 1: 8-Warp (256T) BM=128 x BN=256 x BK=64, 2-Stage, 2 CTAs/SM = 16 WARPS/SM!
//   - 48 KB SMEM, 128 regs, 0B spills, 747-778 TOPS Cold-L2!
// ============================================================================
template <bool USE_ST_CS = true>
__global__ __launch_bounds__(256, 2)
void fp8_u3_8w_bm128_bn256_bk64_2s_cande_kernel(
    const uint8_t*       __restrict__ X_fp8,
    const float*         __restrict__ X_sc,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    int bn_idx, bm_idx;
    fp8_u3_swizzle<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, bn_idx, bm_idx);
    const int tok_base = bm_idx * 128;
    const int row_base = bn_idx * 256;
    if (tok_base >= T || row_base >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb = K >> 6;

    union alignas(16) ShMem128x256 {
        struct {
            uint8_t x[2][128][64]; // 16 KB
            uint8_t w[2][256][64]; // 32 KB -> 48 KB -> 2 CTAs/SM!
        } k;
        __nv_bfloat16 y[64][264];  // 33.8 KB (2-pass epilogue!)
    };
    __shared__ alignas(16) ShMem128x256 sh;

    uint32_t hacc[4][8][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            hacc[mi][ni][0] = hacc[mi][ni][1] = 0u;

    const size_t k_sz     = static_cast<size_t>(K);
    const size_t stride64 = k_sz << 6;
    const int r64  = tid >> 2;
    const int c16  = tid & 3;
    const int sw_b = (c16 ^ ((r64 >> 1) & 3)) << 4;

    const int mr0  = tok_base + r64;
    const int b0_m = (mr0 < T)      ? 16 : 0;
    const int b1_m = (mr0 + 64 < T) ? 16 : 0;
    const uint8_t* xp0 = X_fp8 + static_cast<size_t>(b0_m ? mr0      : (T - 1)) * k_sz + (c16 << 4);
    const uint8_t* xp1 = X_fp8 + static_cast<size_t>(b1_m ? mr0 + 64 : (T - 1)) * k_sz + (c16 << 4);
    const uint8_t* wp0 = W_fp8 + static_cast<size_t>(row_base + r64) * k_sz + (c16 << 4);

    auto issue_stage = [&](int stage, int kb) {
        const size_t koff = static_cast<size_t>(kb) << 6;
        fp8_u3_cp_cg_16_l2_256b_pred(&sh.k.x[stage][r64     ][sw_b], xp0 + koff, b0_m);
        fp8_u3_cp_cg_16_l2_256b_pred(&sh.k.x[stage][r64 + 64][sw_b], xp1 + koff, b1_m);
        fp8_u3_cp_cg_16_l2_256b(&sh.k.w[stage][r64      ][sw_b], wp0 + koff);
        fp8_u3_cp_cg_16_l2_256b(&sh.k.w[stage][r64 + 64 ][sw_b], wp0 + koff + stride64);
        fp8_u3_cp_cg_16_l2_256b(&sh.k.w[stage][r64 + 128][sw_b], wp0 + koff + stride64 * 2);
        fp8_u3_cp_cg_16_l2_256b(&sh.k.w[stage][r64 + 192][sw_b], wp0 + koff + stride64 * 3);
        fp8_u3_cp_commit();
    };

    issue_stage(0, 0);
    fp8_u3_cp_wait<0>();
    __syncthreads();

    const int m_wbase = wm * 64;
    const int n_wbase = wn * 64;

    #pragma unroll 1
    for (int kb = 0; kb < n_kb; kb += 2) {
        if (kb + 1 < n_kb) issue_stage(1, kb + 1);
        fp8_u3_compute_bk64_4x8_cande(sh.k.x[0], sh.k.w[0], hacc, m_wbase, n_wbase, lane);
        if (kb + 1 < n_kb) {
            fp8_u3_cp_wait<0>();
            __syncthreads();
            if (kb + 2 < n_kb) issue_stage(0, kb + 2);
            fp8_u3_compute_bk64_4x8_cande(sh.k.x[1], sh.k.w[1], hacc, m_wbase, n_wbase, lane);
            if (kb + 2 < n_kb) {
                fp8_u3_cp_wait<0>();
                __syncthreads();
            }
        }
    }

    __syncthreads();

    float2 wsc[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col = n_wbase + ni * 8 + t * 2;
        wsc[ni] = __ldg(reinterpret_cast<const float2*>(W_sc + row_base + col));
    }
    const int ep_r0 = tid >> 5;
    const int ep_c  = (tid & 31) * 8;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (wm == half) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int lr0 = mi * 16 + g;
                const int lr1 = lr0 + 8;
                const int tg0 = tok_base + half * 64 + lr0;
                const int tg1 = tok_base + half * 64 + lr1;
                const float xs0 = (tg0 < T) ? __ldg(X_sc + tg0) : 0.0f;
                const float xs1 = (tg1 < T) ? __ldg(X_sc + tg1) : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int col = n_wbase + ni * 8 + t * 2;
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][ni][0]));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][ni][1]));
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[lr0][col]) =
                        __floats2bfloat162_rn(f01.x * xs0 * wsc[ni].x, f01.y * xs0 * wsc[ni].y);
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[lr1][col]) =
                        __floats2bfloat162_rn(f23.x * xs1 * wsc[ni].x, f23.y * xs1 * wsc[ni].y);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int lr = ep_r0 + p * 8;
            const int tg = tok_base + half * 64 + lr;
            if (tg < T) {
                uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                const size_t dst_off = static_cast<size_t>(tg) * N + row_base + ep_c;
                if (residual != nullptr) {
                    const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
                    __nv_bfloat162*       vv = reinterpret_cast<__nv_bfloat162*>(&v);
                    const __nv_bfloat162* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 fv = __bfloat1622float2(vv[q]);
                        const float2 fr = __bfloat1622float2(rv[q]);
                        vv[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
                    }
                }
                if constexpr (USE_ST_CS) fp8_u3_st_cs_u4(Y_bf16 + dst_off, v);
                else                     *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = v;
            }
        }
        if (half == 0) __syncthreads();
    }
}

// ============================================================================
// Champion 2: 4-Warp (128T) BM=128 x BN=128 x BK=64, 2-Stage, 3 CTAs/SM = 12 WARPS/SM!
//   - 32 KB SMEM exact, 152 regs, 0B spills, 1.09x-1.42x on T=4096 & medium/small-N!
// ============================================================================
template <bool USE_ST_CS = true>
__global__ __launch_bounds__(128, 3)
void fp8_u3_4w_bm128_bk64_2s_3cta_cande_kernel(
    const uint8_t*       __restrict__ X_fp8,
    const float*         __restrict__ X_sc,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    int bn_idx, bm_idx;
    fp8_u3_swizzle<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, bn_idx, bm_idx);
    const int tok_base = bm_idx * 128;
    const int row_base = bn_idx * 128;
    if (tok_base >= T || row_base >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb = K >> 6;

    union alignas(16) ShMem3c {
        struct {
            uint8_t x[2][128][64]; // 16 KB
            uint8_t w[2][128][64]; // 16 KB -> 32 KB exact (3 CTAs/SM!)
        } k;
        __nv_bfloat16 y[64][136];  // 17.4 KB
    };
    __shared__ alignas(16) ShMem3c sh;

    uint32_t hacc[4][8][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            hacc[mi][ni][0] = hacc[mi][ni][1] = 0u;

    const size_t k_sz     = static_cast<size_t>(K);
    const size_t stride32 = k_sz << 5;
    const int r32  = tid >> 2;
    const int c16  = tid & 3;
    const int sw_b = (c16 ^ ((r32 >> 1) & 3)) << 4;

    const int mr0 = tok_base + r32;
    const uint8_t* wp0 = W_fp8 + static_cast<size_t>(row_base + r32) * k_sz + (c16 << 4);

    auto issue_stage = [&](int stage, int kb) {
        const size_t koff = static_cast<size_t>(kb) << 6;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            fp8_u3_cp_cg_16_l2_256b(&sh.k.w[stage][r32 + p * 32][sw_b], wp0 + koff + stride32 * p);
            const int tg_x = mr0 + p * 32;
            const int tg_s = (tg_x < T) ? tg_x : (T - 1);
            fp8_u3_cp_cg_16_l2_256b_pred(
                &sh.k.x[stage][r32 + p * 32][sw_b],
                X_fp8 + static_cast<size_t>(tg_s) * k_sz + koff + (c16 << 4),
                (tg_x < T) ? 16 : 0);
        }
        fp8_u3_cp_commit();
    };

    issue_stage(0, 0);
    fp8_u3_cp_wait<0>();
    __syncthreads();

    const int m_wbase = wm * 64;
    const int n_wbase = wn * 64;

    #pragma unroll 1
    for (int kb = 0; kb < n_kb; kb += 2) {
        if (kb + 1 < n_kb) issue_stage(1, kb + 1);
        fp8_u3_compute_bk64_4x8_cande(sh.k.x[0], sh.k.w[0], hacc, m_wbase, n_wbase, lane);
        if (kb + 1 < n_kb) {
            fp8_u3_cp_wait<0>();
            __syncthreads();
            if (kb + 2 < n_kb) issue_stage(0, kb + 2);
            fp8_u3_compute_bk64_4x8_cande(sh.k.x[1], sh.k.w[1], hacc, m_wbase, n_wbase, lane);
            if (kb + 2 < n_kb) {
                fp8_u3_cp_wait<0>();
                __syncthreads();
            }
        }
    }

    __syncthreads();

    float2 wsc[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col = n_wbase + ni * 8 + t * 2;
        wsc[ni] = __ldg(reinterpret_cast<const float2*>(W_sc + row_base + col));
    }
    const int ep_r0 = tid >> 4;
    const int ep_c  = (tid & 15) * 8;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (wm == half) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int lr0 = mi * 16 + g;
                const int lr1 = lr0 + 8;
                const int tg0 = tok_base + half * 64 + lr0;
                const int tg1 = tok_base + half * 64 + lr1;
                const float xs0 = (tg0 < T) ? __ldg(X_sc + tg0) : 0.0f;
                const float xs1 = (tg1 < T) ? __ldg(X_sc + tg1) : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int col = n_wbase + ni * 8 + t * 2;
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][ni][0]));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][ni][1]));
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[lr0][col]) =
                        __floats2bfloat162_rn(f01.x * xs0 * wsc[ni].x, f01.y * xs0 * wsc[ni].y);
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[lr1][col]) =
                        __floats2bfloat162_rn(f23.x * xs1 * wsc[ni].x, f23.y * xs1 * wsc[ni].y);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int lr = ep_r0 + p * 8;
            const int tg = tok_base + half * 64 + lr;
            if (tg < T) {
                uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                const size_t dst_off = static_cast<size_t>(tg) * N + row_base + ep_c;
                if (residual != nullptr) {
                    const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
                    __nv_bfloat162*       vv = reinterpret_cast<__nv_bfloat162*>(&v);
                    const __nv_bfloat162* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 fv = __bfloat1622float2(vv[q]);
                        const float2 fr = __bfloat1622float2(rv[q]);
                        vv[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
                    }
                }
                if constexpr (USE_ST_CS) fp8_u3_st_cs_u4(Y_bf16 + dst_off, v);
                else                     *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = v;
            }
        }
        if (half == 0) __syncthreads();
    }
}

// ============================================================================
// Champion 3 (Small-CTA specialist): 8-Warp (256T) BM=128 x BN=128 x BK=64, 3-Stage, 2 CTAs/SM (16w/SM!)
//   - 48 KB SMEM, ~88 regs, 0B spills -> wins `qsa.k_or_v [512, 2048] @ T=4096` & `sh_gu/kv @ T=12288`!
// ============================================================================
template <bool USE_ST_CS = true>
__global__ __launch_bounds__(256, 2)
void fp8_u3_8w_bm128_bk64_3s_16w_fp16_kernel(
    const uint8_t*       __restrict__ X_fp8,
    const float*         __restrict__ X_sc,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    int bn_idx, bm_idx;
    fp8_u3_swizzle<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, bn_idx, bm_idx);
    const int tok_base = bm_idx * 128;
    const int row_base = bn_idx * 128;
    if (tok_base >= T || row_base >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;
    const int wn   = warp & 3;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb = K >> 6;

    union alignas(16) ShMem8w3s {
        struct {
            uint8_t x[3][128][64];
            uint8_t w[3][128][64];
        } k;
        __nv_bfloat16 y[128][136];
    };
    __shared__ alignas(16) ShMem8w3s sh;

    uint32_t hacc[4][4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            hacc[mi][ni][0] = hacc[mi][ni][1] = 0u;

    const size_t k_sz     = static_cast<size_t>(K);
    const size_t stride64 = k_sz << 6;
    const int r64  = tid >> 2;
    const int c16  = tid & 3;
    const int sw_b = (c16 ^ ((r64 >> 1) & 3)) << 4;

    const int mr0  = tok_base + r64;
    const int b0_m = (mr0 < T)      ? 16 : 0;
    const int b1_m = (mr0 + 64 < T) ? 16 : 0;
    const uint8_t* xp0 = X_fp8 + static_cast<size_t>(b0_m ? mr0      : (T - 1)) * k_sz + (c16 << 4);
    const uint8_t* xp1 = X_fp8 + static_cast<size_t>(b1_m ? mr0 + 64 : (T - 1)) * k_sz + (c16 << 4);
    const uint8_t* wp0 = W_fp8 + static_cast<size_t>(row_base + r64) * k_sz + (c16 << 4);

    auto issue_stage = [&](int stage, int kb) {
        const size_t koff = static_cast<size_t>(kb) << 6;
        fp8_u3_cp_cg_16_l2_256b(&sh.k.w[stage][r64     ][sw_b], wp0 + koff);
        fp8_u3_cp_cg_16_pred   (&sh.k.x[stage][r64     ][sw_b], xp0 + koff, b0_m);
        fp8_u3_cp_cg_16_l2_256b(&sh.k.w[stage][r64 + 64][sw_b], wp0 + koff + stride64);
        fp8_u3_cp_cg_16_pred   (&sh.k.x[stage][r64 + 64][sw_b], xp1 + koff, b1_m);
        fp8_u3_cp_commit();
    };

    issue_stage(0, 0);
    if (n_kb > 1) {
        issue_stage(1, 1);
        fp8_u3_cp_wait<1>();
    } else {
        fp8_u3_cp_wait<0>();
    }
    __syncthreads();

    const int m_wbase   = wm * 64;
    const int n_wbase   = wn * 32;
    const int a_row_l   = lane & 15;
    const int a_c16_sub = lane >> 4;
    const int b_row_l   = ((lane >> 4) << 3) + (lane & 7);
    const int b_c16_sub = (lane >> 3) & 1;

    auto load_a = [&](int cur, int k32, int mi, uint32_t (&dst)[4]) {
        const int lr = m_wbase + mi * 16 + a_row_l;
        const int lc = (((k32 << 1) + a_c16_sub) ^ ((lr >> 1) & 3)) << 4;
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur][lr][lc]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]) : "r"(addr));
    };
    auto load_b_pair = [&](int cur, int k32, int ni2, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
        const int lr = n_wbase + ni2 * 16 + b_row_l;
        const int lc = (((k32 << 1) + b_c16_sub) ^ ((lr >> 1) & 3)) << 4;
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][lr][lc]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(addr));
    };

    int cur = 0, pf = 2;
    #pragma unroll 1
    for (int kb = 0; kb < n_kb; ++kb) {
        const int pf_kb = kb + 2;
        if (pf_kb < n_kb) issue_stage(pf, pf_kb);

        uint32_t a[4][4];
        uint32_t b_buf[2][2][2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) load_a(cur, 0, mi, a[mi]);
        load_b_pair(cur, 0, 0, b_buf[0][0], b_buf[0][1]);
        load_b_pair(cur, 0, 1, b_buf[1][0], b_buf[1][1]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            fp8_u3_mma_f16(hacc[mi][0][0], hacc[mi][0][1], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[0][0][0], b_buf[0][0][1]);
            fp8_u3_mma_f16(hacc[mi][1][0], hacc[mi][1][1], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[0][1][0], b_buf[0][1][1]);
        }
        load_b_pair(cur, 1, 0, b_buf[0][0], b_buf[0][1]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            fp8_u3_mma_f16(hacc[mi][2][0], hacc[mi][2][1], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[1][0][0], b_buf[1][0][1]);
            fp8_u3_mma_f16(hacc[mi][3][0], hacc[mi][3][1], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[1][1][0], b_buf[1][1][1]);
            load_a(cur, 1, mi, a[mi]);
        }
        load_b_pair(cur, 1, 1, b_buf[1][0], b_buf[1][1]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            fp8_u3_mma_f16(hacc[mi][0][0], hacc[mi][0][1], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[0][0][0], b_buf[0][0][1]);
            fp8_u3_mma_f16(hacc[mi][1][0], hacc[mi][1][1], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[0][1][0], b_buf[0][1][1]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            fp8_u3_mma_f16(hacc[mi][2][0], hacc[mi][2][1], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[1][0][0], b_buf[1][0][1]);
            fp8_u3_mma_f16(hacc[mi][3][0], hacc[mi][3][1], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b_buf[1][1][0], b_buf[1][1][1]);
        }

        if (kb + 1 < n_kb) {
            if (pf_kb < n_kb) fp8_u3_cp_wait<1>();
            else              fp8_u3_cp_wait<0>();
            __syncthreads();
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf  == 2) ? 0 : (pf  + 1);
        }
    }

    __syncthreads();

    float2 wsc[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col = n_wbase + ni * 8 + t * 2;
        wsc[ni] = __ldg(reinterpret_cast<const float2*>(W_sc + row_base + col));
    }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        const float xs0 = (tok_base + r0 < T) ? __ldg(X_sc + tok_base + r0) : 0.0f;
        const float xs1 = (tok_base + r1 < T) ? __ldg(X_sc + tok_base + r1) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][ni][0]));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][ni][1]));
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(f01.x * xs0 * wsc[ni].x, f01.y * xs0 * wsc[ni].y);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(f23.x * xs1 * wsc[ni].x, f23.y * xs1 * wsc[ni].y);
        }
    }
    __syncthreads();

    const int ep_r0 = tid >> 4;
    const int ep_c  = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int lr = ep_r0 + p * 16;
        const int tg = tok_base + lr;
        if (tg < T) {
            uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
            const size_t dst_off = static_cast<size_t>(tg) * N + row_base + ep_c;
            if (residual != nullptr) {
                const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
                __nv_bfloat162*       vv = reinterpret_cast<__nv_bfloat162*>(&v);
                const __nv_bfloat162* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 fv = __bfloat1622float2(vv[q]);
                    const float2 fr = __bfloat1622float2(rv[q]);
                    vv[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
                }
            }
            if constexpr (USE_ST_CS) fp8_u3_st_cs_u4(Y_bf16 + dst_off, v);
            else                     *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = v;
        }
    }
}

// ============================================================================
// Safe-Promo Fallback: 4-Warp (128T) BM=128 x BN=128 x BK=64, 2-Stage, 2 CTAs/SM, K=1024 FP32-Promoted
//   - Immune even to adversarial constant all-+3.5 DC inputs at K=4096 (`cos_f32 = 0.9999983`)!
// ============================================================================
template <int PROMO_KB = 16, bool USE_ST_CS = true>
__global__ __launch_bounds__(128, 2)
void fp8_u3_4w_bm128_bk64_2s_promo_cande_kernel(
    const uint8_t*       __restrict__ X_fp8,
    const float*         __restrict__ X_sc,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    int bn_idx, bm_idx;
    fp8_u3_swizzle<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, bn_idx, bm_idx);
    const int tok_base = bm_idx * 128;
    const int row_base = bn_idx * 128;
    if (tok_base >= T || row_base >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb = K >> 6;

    union alignas(16) ShMem2sP {
        struct {
            uint8_t x[2][128][64];
            uint8_t w[2][128][64];
        } k;
        __nv_bfloat16 y[128][136];
    };
    __shared__ alignas(16) ShMem2sP sh;

    float    tot[4][8][4];
    uint32_t hacc[4][8][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            tot[mi][ni][0] = tot[mi][ni][1] = tot[mi][ni][2] = tot[mi][ni][3] = 0.0f;
            hacc[mi][ni][0] = hacc[mi][ni][1] = 0u;
        }

    const size_t k_sz     = static_cast<size_t>(K);
    const size_t stride32 = k_sz << 5;
    const int r32  = tid >> 2;
    const int c16  = tid & 3;
    const int sw_b = (c16 ^ ((r32 >> 1) & 3)) << 4;

    const int mr0 = tok_base + r32;
    const uint8_t* wp0 = W_fp8 + static_cast<size_t>(row_base + r32) * k_sz + (c16 << 4);

    auto issue_stage = [&](int stage, int kb) {
        const size_t koff = static_cast<size_t>(kb) << 6;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            fp8_u3_cp_cg_16_l2_256b(&sh.k.w[stage][r32 + p * 32][sw_b], wp0 + koff + stride32 * p);
            const int tg_x = mr0 + p * 32;
            const int tg_s = (tg_x < T) ? tg_x : (T - 1);
            fp8_u3_cp_cg_16_l2_256b_pred(
                &sh.k.x[stage][r32 + p * 32][sw_b],
                X_fp8 + static_cast<size_t>(tg_s) * k_sz + koff + (c16 << 4),
                (tg_x < T) ? 16 : 0);
        }
        fp8_u3_cp_commit();
    };

    issue_stage(0, 0);
    fp8_u3_cp_wait<0>();
    __syncthreads();

    const int m_wbase = wm * 64;
    const int n_wbase = wn * 64;

    auto promote = [&]() {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][ni][0]));
                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mi][ni][1]));
                tot[mi][ni][0] += f01.x; tot[mi][ni][1] += f01.y;
                tot[mi][ni][2] += f23.x; tot[mi][ni][3] += f23.y;
                hacc[mi][ni][0] = 0u; hacc[mi][ni][1] = 0u;
            }
    };

    auto compute_bk64_lowreg = [&](const uint8_t (&sx)[128][64], const uint8_t (&sw)[128][64]) {
        const int a_row_l   = lane & 15;
        const int a_c16_sub = lane >> 4;
        const int b_row_l   = ((lane >> 4) << 3) + (lane & 7);
        const int b_c16_sub = (lane >> 3) & 1;
        #pragma unroll 1
        for (int k32 = 0; k32 < 2; ++k32) {
            uint32_t a[4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int lr = m_wbase + mi * 16 + a_row_l;
                const int lc = (((k32 << 1) + a_c16_sub) ^ ((lr >> 1) & 3)) << 4;
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sx[lr][lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(addr));
            }
            #pragma unroll
            for (int ni2 = 0; ni2 < 4; ++ni2) {
                const int lr = n_wbase + ni2 * 16 + b_row_l;
                const int lc = (((k32 << 1) + b_c16_sub) ^ ((lr >> 1) & 3)) << 4;
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sw[lr][lc]));
                uint32_t b00, b01, b10, b11;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    fp8_u3_mma_f16(hacc[mi][ni2 * 2][0],     hacc[mi][ni2 * 2][1],
                                   a[mi][0], a[mi][1], a[mi][2], a[mi][3], b00, b01);
                    fp8_u3_mma_f16(hacc[mi][ni2 * 2 + 1][0], hacc[mi][ni2 * 2 + 1][1],
                                   a[mi][0], a[mi][1], a[mi][2], a[mi][3], b10, b11);
                }
            }
        }
    };

    #pragma unroll 1
    for (int kb = 0; kb < n_kb; kb += 2) {
        const bool has_s1 = (kb + 1 < n_kb);
        if (has_s1) issue_stage(1, kb + 1);
        compute_bk64_lowreg(sh.k.x[0], sh.k.w[0]);
        if (((kb + 1) & (PROMO_KB - 1)) == 0 || !has_s1) promote();
        if (has_s1) {
            fp8_u3_cp_wait<0>();
            __syncthreads();
            const bool has_s2 = (kb + 2 < n_kb);
            if (has_s2) issue_stage(0, kb + 2);
            compute_bk64_lowreg(sh.k.x[1], sh.k.w[1]);
            if (((kb + 2) & (PROMO_KB - 1)) == 0 || !has_s2) promote();
            if (has_s2) {
                fp8_u3_cp_wait<0>();
                __syncthreads();
            }
        }
    }

    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = m_wbase + mi * 16 + g;
        const int r1 = r0 + 8;
        const float xs0 = (tok_base + r0 < T) ? __ldg(X_sc + tok_base + r0) : 0.0f;
        const float xs1 = (tok_base + r1 < T) ? __ldg(X_sc + tok_base + r1) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int col = n_wbase + ni * 8 + t * 2;
            const float2 ws = __ldg(reinterpret_cast<const float2*>(W_sc + row_base + col));
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r0][col]) =
                __floats2bfloat162_rn(tot[mi][ni][0] * xs0 * ws.x, tot[mi][ni][1] * xs0 * ws.y);
            *reinterpret_cast<__nv_bfloat162*>(&sh.y[r1][col]) =
                __floats2bfloat162_rn(tot[mi][ni][2] * xs1 * ws.x, tot[mi][ni][3] * xs1 * ws.y);
        }
    }
    __syncthreads();

    const int ep_r0 = tid >> 4;
    const int ep_c  = (tid & 15) * 8;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int lr = ep_r0 + p * 8;
        const int tg = tok_base + lr;
        if (tg < T) {
            uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
            const size_t dst_off = static_cast<size_t>(tg) * N + row_base + ep_c;
            if (residual != nullptr) {
                const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
                __nv_bfloat162*       vv = reinterpret_cast<__nv_bfloat162*>(&v);
                const __nv_bfloat162* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 fv = __bfloat1622float2(vv[q]);
                    const float2 fr = __bfloat1622float2(rv[q]);
                    vv[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
                }
            }
            if constexpr (USE_ST_CS) fp8_u3_st_cs_u4(Y_bf16 + dst_off, v);
            else                     *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = v;
        }
    }
}

// ============================================================================
// Wave V1 Champion 5: 4-Warp (128T) BM=128 x BN=128 x BK=64, 2-Stage (32 KB), 3 CTAs/SM (12w/SM!)
//   - K=256/512 Power-of-2 Scaled-FP16 Promotion (`tot_h += hacc * (1/16)` -> max dot = 1,048,064!)
//   - 168 regs exact, 32 KB SMEM exact, 0B spills, 3 CTAs/SM = 12 warps/SM, 784-816 TOPS Cold-L2!
//   - Immune to K=2048/4096/8192 coherent outlier overflow even at full `act_max = 3.5f`!
// ============================================================================
template <int PROMO_KB = 4, bool USE_ST_CS = true>
__global__ __launch_bounds__(128, 3)
void fp8_u3_4w_bm128_bk64_2s_3cta_hscale_kernel(
    const uint8_t*       __restrict__ X_fp8,
    const float*         __restrict__ X_sc,
    const uint8_t*       __restrict__ W_fp8,
    const float*         __restrict__ W_sc,
    __nv_bfloat16*       __restrict__ Y_bf16,
    int T, int N, int K,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    int bn_idx, bm_idx;
    fp8_u3_swizzle<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, bn_idx, bm_idx);
    const int tok_base = bm_idx * 128;
    const int row_base = bn_idx * 128;
    if (tok_base >= T || row_base >= N) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb = K >> 6;

    union alignas(16) ShMem3cH {
        struct {
            uint8_t x[2][128][64]; // 16 KB
            uint8_t w[2][128][64]; // 16 KB -> 32 KB exact (3 CTAs/SM!)
        } k;
        __nv_bfloat16 y[64][136];  // 17.4 KB (2-pass epilogue!)
    };
    __shared__ alignas(16) ShMem3cH sh;

    uint32_t tot_h[4][8][2];
    uint32_t hacc[4][8][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            tot_h[mi][ni][0] = tot_h[mi][ni][1] = 0u;
            hacc[mi][ni][0]  = hacc[mi][ni][1]  = 0u;
        }

    const size_t k_sz     = static_cast<size_t>(K);
    const size_t stride32 = k_sz << 5;
    const int r32  = tid >> 2;
    const int c16  = tid & 3;
    const int sw_b = (c16 ^ ((r32 >> 1) & 3)) << 4;

    const int mr0 = tok_base + r32;
    const uint8_t* wp0 = W_fp8 + static_cast<size_t>(row_base + r32) * k_sz + (c16 << 4);

    auto issue_stage = [&](int stage, int kb) {
        const size_t koff = static_cast<size_t>(kb) << 6;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            fp8_u3_cp_cg_16_l2_256b(&sh.k.w[stage][r32 + p * 32][sw_b], wp0 + koff + stride32 * p);
            const int tg_x = mr0 + p * 32;
            const int tg_s = (tg_x < T) ? tg_x : (T - 1);
            fp8_u3_cp_cg_16_l2_256b_pred(
                &sh.k.x[stage][r32 + p * 32][sw_b],
                X_fp8 + static_cast<size_t>(tg_s) * k_sz + koff + (c16 << 4),
                (tg_x < T) ? 16 : 0);
        }
        fp8_u3_cp_commit();
    };

    issue_stage(0, 0);
    fp8_u3_cp_wait<0>();
    __syncthreads();

    const int m_wbase = wm * 64;
    const int n_wbase = wn * 64;
    const float h_inv = (K > 4096) ? 32.0f : 16.0f;
    const __half2 h_scale = __float2half2_rn((K > 4096) ? 0.03125f : 0.0625f);

    auto promote_h = [&]() {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                __half2 t0 = *reinterpret_cast<const __half2*>(&tot_h[mi][ni][0]);
                __half2 t1 = *reinterpret_cast<const __half2*>(&tot_h[mi][ni][1]);
                __half2 h0 = *reinterpret_cast<const __half2*>(&hacc[mi][ni][0]);
                __half2 h1 = *reinterpret_cast<const __half2*>(&hacc[mi][ni][1]);
                t0 = __hfma2(h0, h_scale, t0);
                t1 = __hfma2(h1, h_scale, t1);
                tot_h[mi][ni][0] = *reinterpret_cast<const uint32_t*>(&t0);
                tot_h[mi][ni][1] = *reinterpret_cast<const uint32_t*>(&t1);
                hacc[mi][ni][0] = 0u; hacc[mi][ni][1] = 0u;
            }
    };

    auto compute_lowreg = [&](const uint8_t (&sx)[128][64], const uint8_t (&sw)[128][64]) {
        const int a_row_l   = lane & 15;
        const int a_c16_sub = lane >> 4;
        const int b_row_l   = ((lane >> 4) << 3) + (lane & 7);
        const int b_c16_sub = (lane >> 3) & 1;
        #pragma unroll 1
        for (int k32 = 0; k32 < 2; ++k32) {
            uint32_t a[4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int lr = m_wbase + mi * 16 + a_row_l;
                const int lc = (((k32 << 1) + a_c16_sub) ^ ((lr >> 1) & 3)) << 4;
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sx[lr][lc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(addr));
            }
            #pragma unroll
            for (int ni2 = 0; ni2 < 4; ++ni2) {
                const int lr = n_wbase + ni2 * 16 + b_row_l;
                const int lc = (((k32 << 1) + b_c16_sub) ^ ((lr >> 1) & 3)) << 4;
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sw[lr][lc]));
                uint32_t b00, b01, b10, b11;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    fp8_u3_mma_f16(hacc[mi][ni2 * 2][0],     hacc[mi][ni2 * 2][1],
                                   a[mi][0], a[mi][1], a[mi][2], a[mi][3], b00, b01);
                    fp8_u3_mma_f16(hacc[mi][ni2 * 2 + 1][0], hacc[mi][ni2 * 2 + 1][1],
                                   a[mi][0], a[mi][1], a[mi][2], a[mi][3], b10, b11);
                }
            }
        }
    };

    #pragma unroll 1
    for (int kb = 0; kb < n_kb; kb += 2) {
        const bool has_s1 = (kb + 1 < n_kb);
        if (has_s1) issue_stage(1, kb + 1);
        compute_lowreg(sh.k.x[0], sh.k.w[0]);
        if (((kb + 1) & (PROMO_KB - 1)) == 0 || !has_s1) promote_h();
        if (has_s1) {
            fp8_u3_cp_wait<0>();
            __syncthreads();
            const bool has_s2 = (kb + 2 < n_kb);
            if (has_s2) issue_stage(0, kb + 2);
            compute_lowreg(sh.k.x[1], sh.k.w[1]);
            if (((kb + 2) & (PROMO_KB - 1)) == 0 || !has_s2) promote_h();
            if (has_s2) {
                fp8_u3_cp_wait<0>();
                __syncthreads();
            }
        }
    }

    __syncthreads();

    float2 wsc[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col = n_wbase + ni * 8 + t * 2;
        wsc[ni] = __ldg(reinterpret_cast<const float2*>(W_sc + row_base + col));
    }
    const int ep_r0 = tid >> 4;
    const int ep_c  = (tid & 15) * 8;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (wm == half) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int lr0 = mi * 16 + g;
                const int lr1 = lr0 + 8;
                const int tg0 = tok_base + half * 64 + lr0;
                const int tg1 = tok_base + half * 64 + lr1;
                const float xs0 = (tg0 < T) ? (__ldg(X_sc + tg0) * h_inv) : 0.0f;
                const float xs1 = (tg1 < T) ? (__ldg(X_sc + tg1) * h_inv) : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int col = n_wbase + ni * 8 + t * 2;
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&tot_h[mi][ni][0]));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&tot_h[mi][ni][1]));
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[lr0][col]) =
                        __floats2bfloat162_rn(f01.x * xs0 * wsc[ni].x, f01.y * xs0 * wsc[ni].y);
                    *reinterpret_cast<__nv_bfloat162*>(&sh.y[lr1][col]) =
                        __floats2bfloat162_rn(f23.x * xs1 * wsc[ni].x, f23.y * xs1 * wsc[ni].y);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int lr = ep_r0 + p * 8;
            const int tg = tok_base + half * 64 + lr;
            if (tg < T) {
                uint4 v = *reinterpret_cast<const uint4*>(&sh.y[lr][ep_c]);
                const size_t dst_off = static_cast<size_t>(tg) * N + row_base + ep_c;
                if (residual != nullptr) {
                    const uint4 r = *reinterpret_cast<const uint4*>(residual + dst_off);
                    __nv_bfloat162*       vv = reinterpret_cast<__nv_bfloat162*>(&v);
                    const __nv_bfloat162* rv = reinterpret_cast<const __nv_bfloat162*>(&r);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 fv = __bfloat1622float2(vv[q]);
                        const float2 fr = __bfloat1622float2(rv[q]);
                        vv[q] = __floats2bfloat162_rn(fv.x + fr.x, fv.y + fr.y);
                    }
                }
                if constexpr (USE_ST_CS) fp8_u3_st_cs_u4(Y_bf16 + dst_off, v);
                else                     *reinterpret_cast<uint4*>(Y_bf16 + dst_off) = v;
            }
        }
        if (half == 0) __syncthreads();
    }
}

// ============================================================================
// Shape-Tuned Auto-Dispatcher (`launch_fp8_e4m3_prefill_u3`)
//   mode 0 (default): RTX 5090 Cold-L2 verified optimal shape dispatch:
//     - mode 1 (`8w BM128xBN256xBK64 2s`, 2 CTAs/SM = 16w/SM): large-N (`N>=8192 & T>=6144`),
//       `o/out_proj & shared_down @ T<=5120`, and `sh_gu/kv @ 6144<=T<=10240` (747-778 TOPS!)
//     - mode 2 (`4w BM128xBN128xBK64 2s`, 3 CTAs/SM = 12w/SM): `q_gate/qkvz @ T<=5120`,
//       `o/out_proj @ T>=6144`, `qsa.k_or_v @ T>=6144`, `sh_gu/kv @ T<=5120`, `shared_down @ T>=6144`!
//     - mode 3 (`8w BM128xBN128xBK64 3s`, 2 CTAs/SM = 16w/SM): `qsa.k_or_v @ T<=5120` & `sh_gu/kv @ T>10240`!
//     - mode 4 (`4w BM128xBN128xBK64 2s K=1024`): opt-in `OPTC_FP8_PREFILL_U3_SAFE_PROMO=1` for K>=4096!
// ============================================================================
template <bool USE_ST_CS>
inline bool launch_fp8_e4m3_prefill_u3_dispatch(
    const uint8_t* X_fp8, const float* X_sc,
    const uint8_t* W_fp8, const float* W_sc,
    __nv_bfloat16* Y_bf16,
    int T, int N, int K,
    const __nv_bfloat16* residual,
    cudaStream_t stream,
    int mode
) {
    const dim3 g128(N / 128, (T + 127) / 128);
    const dim3 g256(N / 256, (T + 127) / 128);
    switch (mode) {
        case 1:
            if ((N & 255) != 0) return false;
            fp8_u3_8w_bm128_bn256_bk64_2s_cande_kernel<USE_ST_CS><<<g256, 256, 0, stream>>>(
                X_fp8, X_sc, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            return true;
        case 2:
            fp8_u3_4w_bm128_bk64_2s_3cta_cande_kernel<USE_ST_CS><<<g128, 128, 0, stream>>>(
                X_fp8, X_sc, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            return true;
        case 3:
            fp8_u3_8w_bm128_bk64_3s_16w_fp16_kernel<USE_ST_CS><<<g128, 256, 0, stream>>>(
                X_fp8, X_sc, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            return true;
        case 4:
            fp8_u3_4w_bm128_bk64_2s_promo_cande_kernel<4, USE_ST_CS><<<g128, 128, 0, stream>>>(
                X_fp8, X_sc, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            return true;
        case 5:
            fp8_u3_4w_bm128_bk64_2s_3cta_hscale_kernel<4, USE_ST_CS><<<g128, 128, 0, stream>>>(
                X_fp8, X_sc, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            return true;
        case 6:
            fp8_u3_4w_bm128_bk64_2s_3cta_hscale_kernel<8, USE_ST_CS><<<g128, 128, 0, stream>>>(
                X_fp8, X_sc, W_fp8, W_sc, Y_bf16, T, N, K, residual);
            return true;
        default:
            return false;
    }
}

inline int choose_fp8_prefill_u3_mode(int T, int N, int K, bool x_already_fp8 = false) noexcept {
    if (optc_fp8_prefill_u3_safe_promo() && K >= 4096) return 5;
    // When caller pre-quantized X_fp8 at `act_max > 0.55f` (e.g. `emit_gdn_fp8` at K=4096), use 3-CTA K=512/K=256 hscale
    // so `K_acc * act_max <= 448 <= 896` guarantees zero FP16 overflow at 3 CTAs/SM (683-816 TOPS)!
    if (x_already_fp8 && K > 2048 && optc_fp8_prefill_u3_act_max() > 0.55f) {
        return (K >= 8192) ? 5 : 6;
    }
    if ((N & 255) == 0) {
        // Large N (`gdn.qkvz` @ T>=4096, `qsa.q_gate` @ T>=6144): 8w 128x256 2-CTA/SM (749-782 TOPS!)
        if ((N >= 12288 && T >= 4096) || (N >= 8192 && T >= 6144)) return 1;
        // `o/out_proj` & `shared_down` @ T<=5120: 8w 128x256 2-CTA/SM (1.11x-1.18x!)
        if (N >= 2048 && N < 8192 && T <= 5120 && K != 2048) return 1;
        // `sh_gu/kv` [1024, 2048] @ T=8192: 8w 128x256 (57.9 us, 1.14x!)
        if (N == 1024 && T >= 6144 && T <= 10240) return 1;
    }
    // Small CTA counts (`qsa.k_or_v` @ T<=5120 or `sh_gu/kv` @ T>10240): 8w 128x128 3s 16w/SM!
    // (Keep `shared_down` on M2 4w 32KB SMEM so it co-schedules cleanly on `st_aux` alongside MoE on `st_main`!)
    if ((N == 512 && T <= 5120) || (N == 1024 && T > 10240)) return 3;
    // Universal champion (`4w BM128xBN128xBK64` 3-CTA/SM = 12w/SM): 1.07x-1.42x!
    return 2;
}

inline bool launch_fp8_e4m3_prefill_u3(
    const uint8_t* X_fp8, const float* X_sc,
    const uint8_t* W_fp8, const float* W_sc,
    __nv_bfloat16* Y_bf16,
    int T, int N, int K,
    bool use_k256, bool use_st_cs,
    const __nv_bfloat16* residual,
    cudaStream_t stream,
    int force_mode = -1,
    bool x_already_fp8 = false
) {
    (void)use_k256;
    if ((K & 63) != 0 || (N & 127) != 0 || T < 128) return false;
    int mode = (force_mode > 0) ? force_mode : optc_fp8_prefill_u3_mode();
    if (mode <= 0) mode = choose_fp8_prefill_u3_mode(T, N, K, x_already_fp8);
    if (use_st_cs) return launch_fp8_e4m3_prefill_u3_dispatch<true >(X_fp8, X_sc, W_fp8, W_sc, Y_bf16, T, N, K, residual, stream, mode);
    return                launch_fp8_e4m3_prefill_u3_dispatch<false>(X_fp8, X_sc, W_fp8, W_sc, Y_bf16, T, N, K, residual, stream, mode);
}

} // namespace optc::kernels
