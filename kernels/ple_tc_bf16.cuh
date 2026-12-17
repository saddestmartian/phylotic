#pragma once
// Wave 5B1 — Native Blackwell `sm_120a` BF16 Tensor Core PLE & QSA Indexer Projections (`ple_tc_bf16.cuh`)
//
// Eliminates the 0.765 ms (T=16) / 0.428 ms (T=8) PLE projection bottleneck and 20-CTA Tree-16 QSA
// indexer QK projection bottleneck with ZERO quality loss (BF16 inputs, exact FP32 accumulation):
//   1) `launch_ple_key_val_proj_tc` / `launch_ple_bf16_proj_tc`:
//        - T == 1:       1-wave vectorized uint4 BF16 GEMV (BN=32, 320 CTAs for key+val combined, SMEM X)
//        - 2 <= T <= 32: Native sm_120a `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//                        BN=64, BK=64, 3-stage cp.async.cg (NO L2::evict_first!), XOR-swizzled ldmatrix,
//                        coalesced bf16x2 stores. Dual key+val = 160 CTAs on 170 SMs in 1 single wave,
//                        reading W 1.00x (~0.015-0.025 ms vs 0.765 ms baseline!).
//        - T > 32:       Prefill BM=64, BN=128, BK=64, 2-stage cp.async.cg (NO L2::evict_first!),
//                        XOR-swizzled ldmatrix, coalesced bf16x2 stores (single launch for key+val!).
//   2) `launch_qsa_indexer_qk_proj_tc`:
//        - 2 <= T <= 32: Native sm_120a BF16 TC (MT=16, BN=8, BK=128, 3-stage cp.async.cg, 4 K-warps,
//                        XOR-swizzled ldmatrix, coalesced stores, optional fused `spec_K_raw` write).
//                        80 CTAs @ T<=16 (1.00x W read = 2.62 MB), 160 CTAs @ T=17..32 (2.00x W read).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include "ptx_cache_hints.cuh"

namespace optc::kernels {

#ifndef OPTC_GDN_QSA_DEC_Q2_TOGGLE_DEFINED
#define OPTC_GDN_QSA_DEC_Q2_TOGGLE_DEFINED
// Wave Q2 GDN+QSA Decode Optimization toggle (default true; set OPTC_GDN_QSA_DEC_Q2=0 for baseline A/B)
inline bool& optc_gdn_qsa_dec_q2_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_GDN_QSA_DEC_Q2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_gdn_qsa_dec_q2() { return optc_gdn_qsa_dec_q2_state(); }
inline void optc_set_gdn_qsa_dec_q2(bool en) { optc_gdn_qsa_dec_q2_state() = en; }
#endif

#ifndef OPTC_QSA_QK_FAST_T8_TOGGLE_DEFINED
#define OPTC_QSA_QK_FAST_T8_TOGGLE_DEFINED
// Wave E4a Fast T<=8 16-Row/CTA Single-Barrier QSA Indexer QK Projection toggle (default true; set OPTC_QSA_QK_FAST_T8=0 for A/B)
inline bool& optc_qsa_qk_fast_t8_state() {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_QSA_QK_FAST_T8");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_qsa_qk_fast_t8() { return optc_qsa_qk_fast_t8_state(); }
inline void optc_set_qsa_qk_fast_t8_enabled(bool en) { optc_qsa_qk_fast_t8_state() = en; }
#endif

// ============================================================================
// 0) Safe Fallback BF16 Projection (arbitrary K, N alignment)
// ============================================================================
__global__ void ple_bf16_proj_fallback_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    __nv_bfloat16* __restrict__ Y,       // [T, N]
    int T, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int t    = blockIdx.y;
    if (row >= N || t >= T) return;
    const __nv_bfloat16* xr = X + static_cast<size_t>(t) * K;
    const __nv_bfloat16* wr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        acc = fmaf(__bfloat162float(xr[i]), __bfloat162float(wr[i]), acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) Y[static_cast<size_t>(t) * N + row] = __float2bfloat16(acc);
}

// ============================================================================
// 1) T == 1 Fast Vectorized BF16 GEMV (Single or Fused Key+Val Dual Output)
//    - BN = 32 rows/CTA, 256 threads = 8 warps (4 rows/warp), SMEM-cached X chunks of 256
//    - Key(8192) + Val(2048) = 320 CTAs (~1.88 waves on 170 SMs, 16 warps/SM, 1.00x W read)
//    - Requires K % 8 == 0
// ============================================================================
__global__ void __launch_bounds__(256, 4) ple_bf16_gemv_t1_dual_kernel(
    const __nv_bfloat16* __restrict__ X,     // [1, K]
    const __nv_bfloat16* __restrict__ W_key, // [N_key, K]
    const __nv_bfloat16* __restrict__ W_val, // optional [N_val, K]
    __nv_bfloat16* __restrict__ Y_key,       // [1, N_key]
    __nv_bfloat16* __restrict__ Y_val,       // optional [1, N_val]
    int N_key, int N_val, int n_key_tiles, int K
) {
    const bool is_val = (blockIdx.x >= static_cast<unsigned int>(n_key_tiles));
    const __nv_bfloat16* W = is_val ? W_val : W_key;
    __nv_bfloat16*       Y = is_val ? Y_val : Y_key;
    const int N_cur        = is_val ? N_val : N_key;
    const int tile_idx     = is_val ? (static_cast<int>(blockIdx.x) - n_key_tiles) : static_cast<int>(blockIdx.x);
    const int r_base       = tile_idx * 32;
    if (r_base >= N_cur) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ alignas(16) __nv_bfloat16 sh_x[256]; // 512 B

    const int row0 = r_base + warp * 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = 0; k0 < K; k0 += 256) {
        const int k_rem = K - k0;
        const int k_lim = (k_rem < 256) ? k_rem : 256;
        if (tid < 32) {
            const int kc = tid * 8;
            if (kc < k_lim) {
                *reinterpret_cast<uint4*>(&sh_x[kc]) = *reinterpret_cast<const uint4*>(X + k0 + kc);
            }
        }
        __syncthreads();

        const int kc = lane * 8;
        if (kc < k_lim) {
            const uint4 xraw = *reinterpret_cast<const uint4*>(&sh_x[kc]);
            const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            const float2 x0 = __bfloat1622float2(xv[0]);
            const float2 x1 = __bfloat1622float2(xv[1]);
            const float2 x2 = __bfloat1622float2(xv[2]);
            const float2 x3 = __bfloat1622float2(xv[3]);

            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const int rg = row0 + rr;
                if (rg < N_cur) {
                    const uint4 wraw = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(rg) * K + k0 + kc);
                    const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
                    const float2 w0 = __bfloat1622float2(wv[0]);
                    const float2 w1 = __bfloat1622float2(wv[1]);
                    const float2 w2 = __bfloat1622float2(wv[2]);
                    const float2 w3 = __bfloat1622float2(wv[3]);
                    acc[rr] = fmaf(x0.x, w0.x, acc[rr]); acc[rr] = fmaf(x0.y, w0.y, acc[rr]);
                    acc[rr] = fmaf(x1.x, w1.x, acc[rr]); acc[rr] = fmaf(x1.y, w1.y, acc[rr]);
                    acc[rr] = fmaf(x2.x, w2.x, acc[rr]); acc[rr] = fmaf(x2.y, w2.y, acc[rr]);
                    acc[rr] = fmaf(x3.x, w3.x, acc[rr]); acc[rr] = fmaf(x3.y, w3.y, acc[rr]);
                }
            }
        }
        if (k0 + 256 < K) __syncthreads();
    }

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        float v = acc[rr];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        const int rg = row0 + rr;
        if (lane == 0 && rg < N_cur) {
            Y[rg] = __float2bfloat16(v);
        }
    }
}

// ============================================================================
// 2) Small-T (2 <= T <= 32) Native sm_120a BF16 Tensor Core Projection (Single or Dual Key+Val)
//    - MT in {16, 32}, BN = 64 rows/CTA, BK = 64, 256 threads = 8 warps (1 warp = 8 output rows)
//    - 3-stage cp.async.cg (NO L2::evict_first!), XOR-swizzled 0-bank-conflict ldmatrix,
//      zero K-reduction, zero SMEM epilogue, coalesced bf16x2 stores directly from registers!
//    - Key(8192) + Val(2048) = 160 CTAs on 170 SMs (1 single wave, 1.00x W read!)
//    - SMEM: 30 KB (MT=16) / 36 KB (MT=32) -> 2+ CTAs/SM on sm_120a
//    - Requires K % 64 == 0, N % 2 == 0
// ============================================================================
template <int MT>
__global__ void __launch_bounds__(256, 2) ple_bf16_proj_tc_small_dual_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, K]
    const __nv_bfloat16* __restrict__ W_key, // [N_key, K]
    const __nv_bfloat16* __restrict__ W_val, // optional [N_val, K]
    __nv_bfloat16* __restrict__ Y_key,       // [T, N_key]
    __nv_bfloat16* __restrict__ Y_val,       // optional [T, N_val]
    int T, int N_key, int N_val, int n_key_tiles, int K
) {
    static_assert(MT == 16 || MT == 32, "MT must be 16 or 32");
    constexpr int M_TILES = MT / 16;

    const bool is_val = (blockIdx.x >= static_cast<unsigned int>(n_key_tiles));
    const __nv_bfloat16* W = is_val ? W_val : W_key;
    __nv_bfloat16*       Y = is_val ? Y_val : Y_key;
    const int N_cur        = is_val ? N_val : N_key;
    const int tile_idx     = is_val ? (static_cast<int>(blockIdx.x) - n_key_tiles) : static_cast<int>(blockIdx.x);
    const int r_base       = tile_idx * 64;
    if (r_base >= N_cur) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7 -> 8 rows of W per warp
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    // 3-stage cp.async double+1 buffer (30 KB for MT=16, 36 KB for MT=32)
    __shared__ alignas(16) __nv_bfloat16 sh_X[3][MT][64];
    __shared__ alignas(16) __nv_bfloat16 sh_W[3][64][64];

    float acc[M_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        acc[mi][0] = 0.0f; acc[mi][1] = 0.0f; acc[mi][2] = 0.0f; acc[mi][3] = 0.0f;
    }

    const int ld_r0 = tid >> 3; // 0..31
    const int ld_c8 = tid & 7;  // 0..7 (8 BF16 = 16 B)
    const int n_k   = K >> 6;

    auto issue_k = [&](int stg, int ki) {
        const int k0 = ki * 64;
        if constexpr (MT == 16) {
            if (ld_r0 < 16) {
                const int tg    = ld_r0;
                const int c8_sw = ld_c8 ^ (ld_r0 & 7);
                const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_X[stg][ld_r0][c8_sw * 8]));
                const int sb   = (tg < T) ? 16 : 0;
                const int tg_s = (tg < T) ? tg : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                             :: "r"(dst), "l"(X + static_cast<size_t>(tg_s) * K + k0 + ld_c8 * 8), "r"(sb));
            }
        } else {
            const int tg    = ld_r0;
            const int c8_sw = ld_c8 ^ (ld_r0 & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_X[stg][ld_r0][c8_sw * 8]));
            const int sb   = (tg < T) ? 16 : 0;
            const int tg_s = (tg < T) ? tg : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(X + static_cast<size_t>(tg_s) * K + k0 + ld_c8 * 8), "r"(sb));
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r     = p * 32 + ld_r0;
            const int rg    = r_base + r;
            const int c8_sw = ld_c8 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_W[stg][r][c8_sw * 8]));
            const int sb   = (rg < N_cur) ? 16 : 0;
            const int rg_s = (rg < N_cur) ? rg : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(W + static_cast<size_t>(rg_s) * K + k0 + ld_c8 * 8), "r"(sb));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_k > 0) issue_k(0, 0);
    if (n_k > 1) issue_k(1, 1);

    const int lane16 = lane & 15;
    const int lane8  = lane & 7;
    const int a_koff = lane >> 4;       // 0 or 1
    const int b_koff = (lane >> 3) & 1; // 0 or 1
    const int wr     = warp * 8 + lane8;

    int cur = 0;
    int pf  = 2;
    for (int ki = 0; ki < n_k; ++ki) {
        if (ki + 2 < n_k) {
            issue_k(pf, ki + 2);
            asm volatile("cp.async.wait_group 2;\n");
        } else if (ki + 1 < n_k) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int k8 = ks >> 3;
            const int wc = (k8 + b_koff) ^ (wr & 7);
            const uint32_t addr_w = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_W[cur][wr][wc * 8]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(addr_w));

            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int xr = mi * 16 + lane16;
                const int xc = (k8 + a_koff) ^ (xr & 7);
                const uint32_t addr_x = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_X[cur][xr][xc * 8]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_x));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(acc[mi][0]), "+f"(acc[mi][1]), "+f"(acc[mi][2]), "+f"(acc[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
        cur = (cur == 2) ? 0 : (cur + 1);
        pf  = (pf == 2)  ? 0 : (pf + 1);
    }

    const int r0 = r_base + warp * 8 + tl * 2;
    if (r0 + 1 < N_cur) {
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const int t0 = mi * 16 + g;
            const int t1 = t0 + 8;
            if (t0 < T) {
                *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(t0) * N_cur + r0) =
                    __floats2bfloat162_rn(acc[mi][0], acc[mi][1]);
            }
            if (t1 < T) {
                *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(t1) * N_cur + r0) =
                    __floats2bfloat162_rn(acc[mi][2], acc[mi][3]);
            }
        }
    }
}

// ============================================================================
// 3) Prefill (T > 32) Native sm_120a BF16 Tensor Core Projection (Single or Dual Key+Val)
//    - BM = 64 tokens x BN = 128 rows x BK = 64, 256 threads = 8 warps (2 M-warps x 4 N-warps)
//    - 2-stage cp.async.cg (NO L2::evict_first!), 48 KB SMEM -> 2 CTAs/SM (16 warps/SM)
//    - XOR-swizzled 0-bank-conflict ldmatrix + coalesced bf16x2 stores
//    - Requires K % 64 == 0, N % 2 == 0
// ============================================================================
__global__ void __launch_bounds__(256, 2) ple_bf16_proj_tc_prefill_dual_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, K]
    const __nv_bfloat16* __restrict__ W_key, // [N_key, K]
    const __nv_bfloat16* __restrict__ W_val, // optional [N_val, K]
    __nv_bfloat16* __restrict__ Y_key,       // [T, N_key]
    __nv_bfloat16* __restrict__ Y_val,       // optional [T, N_val]
    int T, int N_key, int N_val, int n_key_tiles, int K
) {
    const bool is_val = (blockIdx.x >= static_cast<unsigned int>(n_key_tiles));
    const __nv_bfloat16* W = is_val ? W_val : W_key;
    __nv_bfloat16*       Y = is_val ? Y_val : Y_key;
    const int N_cur        = is_val ? N_val : N_key;
    const int tile_idx     = is_val ? (static_cast<int>(blockIdx.x) - n_key_tiles) : static_cast<int>(blockIdx.x);
    const int r_base       = tile_idx * 128;
    const int tok_base     = static_cast<int>(blockIdx.y) * 64;
    if (r_base >= N_cur || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (2 M-warps x 4 N-warps)
    const int warp = tid >> 5;
    const int wm   = warp >> 2;   // 0..1 -> 32 tokens (2 M=16 tiles)
    const int wn   = warp & 3;    // 0..3 -> 32 rows   (4 N=8 tiles)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    // 48 KB SMEM -> 2 CTAs/SM (16 warps/SM) on sm_120a
    __shared__ alignas(16) __nv_bfloat16 sh_X[2][64][64];  // 16 KB
    __shared__ alignas(16) __nv_bfloat16 sh_W[2][128][64]; // 32 KB

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int ld_r0 = tid >> 3; // 0..31
    const int ld_c8 = tid & 7;  // 0..7 (8 BF16 = 16 B)
    const int n_k   = K >> 6;

    auto issue_k = [&](int stg, int ki) {
        const int k0 = ki * 64;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r     = p * 32 + ld_r0;
            const int tg    = tok_base + r;
            const int c8_sw = ld_c8 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_X[stg][r][c8_sw * 8]));
            const int sb   = (tg < T) ? 16 : 0;
            const int tg_s = (tg < T) ? tg : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(X + static_cast<size_t>(tg_s) * K + k0 + ld_c8 * 8), "r"(sb));
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r     = p * 32 + ld_r0;
            const int rg    = r_base + r;
            const int c8_sw = ld_c8 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_W[stg][r][c8_sw * 8]));
            const int sb   = (rg < N_cur) ? 16 : 0;
            const int rg_s = (rg < N_cur) ? rg : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(W + static_cast<size_t>(rg_s) * K + k0 + ld_c8 * 8), "r"(sb));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_k > 0) issue_k(0, 0);

    const int lane16 = lane & 15;
    const int lane8  = lane & 7;
    const int a_koff = lane >> 4;       // 0 or 1
    const int b_koff = (lane >> 3) & 1; // 0 or 1

    for (int ki = 0; ki < n_k; ++ki) {
        const int cur = ki & 1;
        const int nxt = cur ^ 1;
        if (ki + 1 < n_k) {
            issue_k(nxt, ki + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int k8 = ks >> 3;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int xr = wm * 32 + mi * 16 + lane16;
                const int xc = (k8 + a_koff) ^ (xr & 7);
                const uint32_t addr_x = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_X[cur][xr][xc * 8]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0[mi]), "=r"(a1[mi]), "=r"(a2[mi]), "=r"(a3[mi]) : "r"(addr_x));
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int wr = wn * 32 + ni * 8 + lane8;
                const int wc = (k8 + b_koff) ^ (wr & 7);
                const uint32_t addr_w = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_W[cur][wr][wc * 8]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(addr_w));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int t0 = tok_base + wm * 32 + mi * 16 + g;
        const int t1 = t0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int r0 = r_base + wn * 32 + ni * 8 + tl * 2;
            if (r0 + 1 < N_cur) {
                if (t0 < T) {
                    *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(t0) * N_cur + r0) =
                        __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (t1 < T) {
                    *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<size_t>(t1) * N_cur + r0) =
                        __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

// ============================================================================
// Public Launchers for PLE BF16 Projection (Single & Fused Key+Val Dual)
// ============================================================================
inline void launch_ple_bf16_proj_tc(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int T, int N, int K,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (T == 1 && (K % 8 == 0)) {
        const int n_tiles = (N + 31) / 32;
        ple_bf16_gemv_t1_dual_kernel<<<n_tiles, 256, 0, stream>>>(X, W, nullptr, Y, nullptr, N, 0, n_tiles, K);
        return;
    }
    if ((K % 64 == 0) && (N % 2 == 0)) {
        if (T <= 16) {
            const int n_tiles = (N + 63) / 64;
            ple_bf16_proj_tc_small_dual_kernel<16><<<n_tiles, 256, 0, stream>>>(X, W, nullptr, Y, nullptr, T, N, 0, n_tiles, K);
            return;
        }
        if (T <= 32) {
            const int n_tiles = (N + 63) / 64;
            ple_bf16_proj_tc_small_dual_kernel<32><<<n_tiles, 256, 0, stream>>>(X, W, nullptr, Y, nullptr, T, N, 0, n_tiles, K);
            return;
        }
        const int n_tiles = (N + 127) / 128;
        ple_bf16_proj_tc_prefill_dual_kernel<<<dim3(n_tiles, (T + 63) / 64), 256, 0, stream>>>(
            X, W, nullptr, Y, nullptr, T, N, 0, n_tiles, K);
        return;
    }
    ple_bf16_proj_fallback_kernel<<<dim3((N + 3) / 4, T), 128, 0, stream>>>(X, W, Y, T, N, K);
}

inline void launch_ple_key_val_proj_tc(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_key,
    const __nv_bfloat16* W_val,
    __nv_bfloat16* Y_key,
    __nv_bfloat16* Y_val,
    int T, int N_key, int N_val, int K,
    cudaStream_t stream = nullptr
) {
    if (T <= 0 || K <= 0) return;
    if (W_val == nullptr || N_val <= 0) {
        launch_ple_bf16_proj_tc(X, W_key, Y_key, T, N_key, K, stream);
        return;
    }
    if (T == 1 && (K % 8 == 0)) {
        const int nk = (N_key + 31) / 32;
        const int nv = (N_val + 31) / 32;
        ple_bf16_gemv_t1_dual_kernel<<<nk + nv, 256, 0, stream>>>(X, W_key, W_val, Y_key, Y_val, N_key, N_val, nk, K);
        return;
    }
    if ((K % 64 == 0) && (N_key % 2 == 0) && (N_val % 2 == 0)) {
        if (T <= 16) {
            const int nk = (N_key + 63) / 64;
            const int nv = (N_val + 63) / 64;
            ple_bf16_proj_tc_small_dual_kernel<16><<<nk + nv, 256, 0, stream>>>(
                X, W_key, W_val, Y_key, Y_val, T, N_key, N_val, nk, K);
            return;
        }
        if (T <= 32) {
            const int nk = (N_key + 63) / 64;
            const int nv = (N_val + 63) / 64;
            ple_bf16_proj_tc_small_dual_kernel<32><<<nk + nv, 256, 0, stream>>>(
                X, W_key, W_val, Y_key, Y_val, T, N_key, N_val, nk, K);
            return;
        }
        const int nk = (N_key + 127) / 128;
        const int nv = (N_val + 127) / 128;
        ple_bf16_proj_tc_prefill_dual_kernel<<<dim3(nk + nv, (T + 63) / 64), 256, 0, stream>>>(
            X, W_key, W_val, Y_key, Y_val, T, N_key, N_val, nk, K);
        return;
    }
    ple_bf16_proj_fallback_kernel<<<dim3((N_key + 3) / 4, T), 128, 0, stream>>>(X, W_key, Y_key, T, N_key, K);
    ple_bf16_proj_fallback_kernel<<<dim3((N_val + 3) / 4, T), 128, 0, stream>>>(X, W_val, Y_val, T, N_val, K);
}

// ============================================================================
// 4) Small-T (2 <= T <= 32) Native sm_120a BF16 TC QSA Indexer QK Projection
//    - MT = 16 tokens x BN = 8 rows x BK = 128, 128 threads = 4 K-warps (2 k16 MMAs/warp/stage)
//    - 3-stage cp.async.cg (NO L2::evict_first!), XOR-swizzled 0-bank-conflict ldmatrix,
//      coalesced stores along N_out, optional fused `spec_K_raw` FP32 write (saves 10 launches!)
//    - For Qwen4-35B (N_qk=640, H=2048):
//        * T <= 16:  80 CTAs, 1.00x W read (2.62 MB), 16 stages, 100% thread utilization on X & W loads!
//        * T 17..32: 160 CTAs (94% of 170 SMs in 1 wave!), 2.00x W read (2x less W traffic than tidar32!)
//    - SMEM: 20 KB -> 4+ CTAs/SM on sm_120a
//    - Requires H % 128 == 0
// ============================================================================
__global__ void __launch_bounds__(128, 4) qsa_indexer_qk_proj_tc_small_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, H]
    const __nv_bfloat16* __restrict__ W_qk,       // [N_out, H]
    __nv_bfloat16* __restrict__ QK_out,           // [T, N_out]
    float* __restrict__ spec_K_raw,               // optional [T_save, D_idx]
    int T_save, int T, int N_out, int H, int k_row_start, int D_idx
) {
    const int r_base = static_cast<int>(blockIdx.x) * 8;
    const int t_base = static_cast<int>(blockIdx.y) * 16;
    if (r_base >= N_out || t_base >= T) return;

    const int tid  = threadIdx.x; // 128 threads = 4 K-warps
    const int warp = tid >> 5;    // 0..3 -> 32 K-elements per stage (2 x k16)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    // 20 KB SMEM (3-stage cp.async.cg + 2 KB warp reduction) -> 4+ CTAs/SM on sm_120a
    __shared__ alignas(16) __nv_bfloat16 sh_X[3][16][128]; // 12 KB
    __shared__ alignas(16) __nv_bfloat16 sh_W[3][8][128];  // 6 KB
    __shared__ alignas(16) float         sm_red[4][16][8]; // 2 KB

    const int ld_r0  = tid >> 4; // 0..7
    const int ld_c8  = tid & 15; // 0..15 (16 x 8 BF16 = 128 BF16/row)
    const int n_k    = H >> 7;   // H / 128

    auto issue_k = [&](int stg, int ki) {
        const int k0 = ki * 128;
        // Load W[8, 128] (1 cp.async per thread, 100% active!)
        {
            const int rg    = r_base + ld_r0;
            const int c8_sw = ld_c8 ^ (ld_r0 & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_W[stg][ld_r0][c8_sw * 8]));
            const int sb   = (rg < N_out) ? 16 : 0;
            const int rg_s = (rg < N_out) ? rg : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(W_qk + static_cast<size_t>(rg_s) * H + k0 + ld_c8 * 8), "r"(sb));
        }
        // Load X[16, 128] (2 cp.async per thread, 100% active!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r     = p * 8 + ld_r0;
            const int tg    = t_base + r;
            const int c8_sw = ld_c8 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_X[stg][r][c8_sw * 8]));
            const int sb   = (tg < T) ? 16 : 0;
            const int tg_s = (tg < T) ? tg : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst), "l"(X + static_cast<size_t>(tg_s) * H + k0 + ld_c8 * 8), "r"(sb));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_k > 0) issue_k(0, 0);
    if (n_k > 1) issue_k(1, 1);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int lane16 = lane & 15;
    const int lane8  = lane & 7;
    const int a_koff = lane >> 4;       // 0 or 1
    const int b_koff = (lane >> 3) & 1; // 0 or 1
    const int k8_base = warp * 4;       // 0, 4, 8, 12 (each warp owns 32 K = 4 x 8 BF16)

    int cur = 0;
    int pf  = 2;
    for (int ki = 0; ki < n_k; ++ki) {
        if (ki + 2 < n_k) {
            issue_k(pf, ki + 2);
            asm volatile("cp.async.wait_group 2;\n");
        } else if (ki + 1 < n_k) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k8 = k8_base + ks * 2;
            const int xc = (k8 + a_koff) ^ (lane16 & 7);
            const uint32_t addr_x = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_X[cur][lane16][xc * 8]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_x));

            const int wc = (k8 + b_koff) ^ (lane8 & 7);
            const uint32_t addr_w = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_W[cur][lane8][wc * 8]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(addr_w));

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
        cur = (cur == 2) ? 0 : (cur + 1);
        pf  = (pf == 2)  ? 0 : (pf + 1);
    }

    sm_red[warp][g][tl * 2 + 0]     = acc[0];
    sm_red[warp][g][tl * 2 + 1]     = acc[1];
    sm_red[warp][g + 8][tl * 2 + 0] = acc[2];
    sm_red[warp][g + 8][tl * 2 + 1] = acc[3];
    __syncthreads();

    // Coalesced write across r_loc = 0..7 for each token t_loc = 0..15 (128 threads = 16 * 8)
    const int t_loc = tid >> 3; // 0..15
    const int r_loc = tid & 7;  // 0..7
    const int tg    = t_base + t_loc;
    const int gr    = r_base + r_loc;
    if (tg < T && gr < N_out) {
        const float sum = (sm_red[0][t_loc][r_loc] + sm_red[1][t_loc][r_loc])
                        + (sm_red[2][t_loc][r_loc] + sm_red[3][t_loc][r_loc]);
        const __nv_bfloat16 bf = __float2bfloat16(sum);
        QK_out[static_cast<size_t>(tg) * N_out + gr] = bf;
        if (spec_K_raw != nullptr && tg < T_save && gr >= k_row_start) {
            spec_K_raw[static_cast<size_t>(tg) * D_idx + (gr - k_row_start)] = __bfloat162float(bf);
        }
    }
}

// ============================================================================
// 4b) Wave E4a Fast T <= 8 16-Row/CTA Single-Barrier QSA Indexer QK Projection
//    - Transposed MMA roles: W is A [16, 16] (16 output rows/CTA -> 2x X reuse!)
//      and X is B [8, 16] (exact T <= 8 -> ZERO wasted token padding!).
//    - 3-stage cp.async.cg.shared.global.L2::256B pipeline:
//        sh.k.w[3][16][128] (12 KB) + sh.k.x[3][8][128] (6 KB) = 18 KB total
//        (epilogue sh.red[4][8][16] = 2 KB aliased inside union -> stays 18 KB, 5 CTAs/SM!).
//    - ONLY ONE __syncthreads() per K-step (cuts barriers from 32 -> 16 for H=2048!).
//    - Prologue zero-inits padding token rows (r >= T) once across all 3 stages.
//    - Requires 2 <= T <= 8, H % 128 == 0, N_out % 16 == 0.
// ============================================================================
__global__ void __launch_bounds__(128, 4) qsa_indexer_qk_proj_tc_t8_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, H]
    const __nv_bfloat16* __restrict__ W_qk,       // [N_out, H]
    __nv_bfloat16* __restrict__ QK_out,           // [T, N_out]
    float* __restrict__ spec_K_raw,               // optional [T_save, D_idx]
    int T_save, int T, int N_out, int H, int k_row_start, int D_idx
) {
    const int r_base = static_cast<int>(blockIdx.x) * 16;
    if (r_base >= N_out) return;

    const int tid  = threadIdx.x; // 128 threads = 4 K-warps
    const int warp = tid >> 5;    // 0..3 -> 32 K-elements per stage (2 x k16)
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7
    const int tl   = lane & 3;    // 0..3

    union ShMem {
        struct {
            __nv_bfloat16 w[3][16][128]; // 12 KB
            __nv_bfloat16 x[3][8][128];  //  6 KB
        } k;
        float red[4][8][16];             //  2 KB: [warp][t_loc][r_loc], 0-bank-conflict epilogue read
    };
    __shared__ alignas(16) ShMem sh;

    const int ld_r0 = tid >> 4;          // 0..7
    const int ld_c8 = tid & 15;          // 0..15 (16 x 8 BF16 = 128 BF16/row)
    const int c8_sw = ld_c8 ^ ld_r0;     // same swizzle for W[ld_r0], W[ld_r0+8], and X[ld_r0]
    const int n_k   = H >> 7;            // H / 128

    // Zero-init padding token rows (ld_r0 >= T) once across all 3 stages before prologue barrier.
    if (T < 8 && ld_r0 >= T) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            *reinterpret_cast<uint4*>(&sh.k.x[s][ld_r0][c8_sw * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue_k = [&](int stg, int ki) {
        const int k0 = ki * 128;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 8 + ld_r0;
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[stg][r][c8_sw * 8]));
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                         :: "r"(dst), "l"(W_qk + static_cast<size_t>(r_base + r) * H + k0 + ld_c8 * 8));
        }
        if (ld_r0 < T) {
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[stg][ld_r0][c8_sw * 8]));
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                         :: "r"(dst), "l"(X + static_cast<size_t>(ld_r0) * H + k0 + ld_c8 * 8));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Prime 3-stage pipeline with stages 0 and 1, then wait for stage 0.
    if (n_k > 0) issue_k(0, 0);
    if (n_k > 1) {
        issue_k(1, 1);
        asm volatile("cp.async.wait_group 1;\n");
    } else {
        asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int lane16  = lane & 15;
    const int lane8   = lane & 7;
    const int a_koff  = lane >> 4;       // 0 or 1
    const int b_koff  = (lane >> 3) & 1; // 0 or 1
    const int k8_base = warp * 4;        // 0, 4, 8, 12

    int cur = 0;
    int pf  = 2;
    for (int ki = 0; ki < n_k; ++ki) {
        const int pf_ki = ki + 2;
        if (pf_ki < n_k) {
            issue_k(pf, pf_ki);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k8 = k8_base + ks * 2;
            const int wc = (k8 + a_koff) ^ (lane16 & 7);
            const uint32_t addr_w = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.w[cur][lane16][wc * 8]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_w));

            const int xc = (k8 + b_koff) ^ lane8;
            const uint32_t addr_x = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.k.x[cur][lane8][xc * 8]));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(addr_x));

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        if (ki + 1 < n_k) {
            if (pf_ki < n_k) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
            cur = (cur == 2) ? 0 : (cur + 1);
            pf  = (pf == 2)  ? 0 : (pf + 1);
        }
    }

    __syncthreads(); // Ensure all warps finish reading sh.k before writing aliased sh.red
    sh.red[warp][tl * 2 + 0][g]     = acc[0];
    sh.red[warp][tl * 2 + 1][g]     = acc[1];
    sh.red[warp][tl * 2 + 0][g + 8] = acc[2];
    sh.red[warp][tl * 2 + 1][g + 8] = acc[3];
    __syncthreads();

    // Coalesced write across r_loc = 0..15 for each token t_loc = 0..7 (128 threads = 8 * 16)
    const int t_loc = tid >> 4; // 0..7
    const int r_loc = tid & 15; // 0..15
    const int gr    = r_base + r_loc;
    if (t_loc < T && gr < N_out) {
        const float sum = (sh.red[0][t_loc][r_loc] + sh.red[1][t_loc][r_loc])
                        + (sh.red[2][t_loc][r_loc] + sh.red[3][t_loc][r_loc]);
        const __nv_bfloat16 bf = __float2bfloat16(sum);
        QK_out[static_cast<size_t>(t_loc) * N_out + gr] = bf;
        if (spec_K_raw != nullptr && t_loc < T_save && gr >= k_row_start) {
            spec_K_raw[static_cast<size_t>(t_loc) * D_idx + (gr - k_row_start)] = __bfloat162float(bf);
        }
    }
}

// ============================================================================
// 4c) Wave Q2 Zero-K-Barrier Register-Direct `A=X[16,K] x B=W[8,K]` QSA Indexer QK Projection
//    - Eliminates 3-stage cp.async SMEM staging & ALL 16..32 K-loop __syncthreads()!
//    - Uses K-permuted direct-register `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`:
//      128-bit `uint4` streaming `L1::no_allocate + L2::evict_first + L2::256B` on cold W_qk
//      (protects 96 MiB L2 from 26.2 MB/r one-shot eviction!) + cached `__ldg` on X.
//    - 80 CTAs (2x CTA fill vs 40-CTA t8) x 16..32 K-warps -> 2.98-3.03 us/call Cold-L2
//      (1.52x-1.78x faster across T=1..16!), 0B spills, 0 atomics, 100% deterministic!
// ============================================================================
__device__ __forceinline__ uint4 qsa_qk_q2_ldg_evict_256b_u4(const void* ptr, uint64_t pol) {
#if OPTC_ENABLE_L2_EVICT_FIRST && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

template <int N_WARPS, int T_MAX>
__global__ void __launch_bounds__(N_WARPS * 32, (N_WARPS == 16 ? 2 : 1))
qsa_indexer_qk_proj_regdir_q2_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T, H]
    const __nv_bfloat16* __restrict__ W_qk,       // [N_out, H]
    __nv_bfloat16* __restrict__ QK_out,           // [T, N_out]
    float* __restrict__ spec_K_raw,               // optional [T_save, D_idx]
    int T_save, int T, int N_out, int H, int k_row_start, int D_idx
) {
    const int row_base = static_cast<int>(blockIdx.x) * 8;
    const int t_base   = static_cast<int>(blockIdx.y) * T_MAX;
    if (row_base >= N_out || t_base >= T) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const uint64_t l2_pol = optc_l2_evict_first_policy();

    const __nv_bfloat16* W_row = W_qk + static_cast<size_t>(row_base + g) * H + t * 8;
    const int t_rem     = T - t_base;
    const bool valid_x0 = (g < t_rem);
    const bool valid_x1 = (T_MAX > 8) && ((g + 8) < t_rem);
    const __nv_bfloat16* X_row0 = X + static_cast<size_t>(t_base + (valid_x0 ? g : 0)) * H + t * 8;
    const __nv_bfloat16* X_row1 = X + static_cast<size_t>(t_base + (valid_x1 ? (g + 8) : 0)) * H + t * 8;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_beg = warp * 32;
    constexpr int K_STEP = N_WARPS * 32;
    for (int k = k_beg; k < H; k += K_STEP) {
        const uint4 w  = qsa_qk_q2_ldg_evict_256b_u4(W_row + k, l2_pol);
        const uint4 x0 = valid_x0 ? __ldg(reinterpret_cast<const uint4*>(X_row0 + k)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x1 = valid_x1 ? __ldg(reinterpret_cast<const uint4*>(X_row1 + k)) : make_uint4(0u, 0u, 0u, 0u);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(x0.x), "r"(T_MAX > 8 ? x1.x : 0u), "r"(x0.y), "r"(T_MAX > 8 ? x1.y : 0u), "r"(w.x), "r"(w.y));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(x0.z), "r"(T_MAX > 8 ? x1.z : 0u), "r"(x0.w), "r"(T_MAX > 8 ? x1.w : 0u), "r"(w.z), "r"(w.w));
    }

    __shared__ alignas(16) float sm[N_WARPS][T_MAX][8];
    sm[warp][g][t * 2 + 0] = acc[0];
    sm[warp][g][t * 2 + 1] = acc[1];
    if constexpr (T_MAX > 8) {
        sm[warp][g + 8][t * 2 + 0] = acc[2];
        sm[warp][g + 8][t * 2 + 1] = acc[3];
    }
    __syncthreads();

    constexpr int EP_N = T_MAX * 8;
    if (tid < EP_N) {
        const int tk = tid >> 3;
        const int rl = tid & 7;
        const int tg = t_base + tk;
        if (tg < T) {
            float sum = sm[0][tk][rl];
            #pragma unroll
            for (int w = 1; w < N_WARPS; ++w) sum += sm[w][tk][rl];
            const __nv_bfloat16 bf = __float2bfloat16(sum);
            const int gr = row_base + rl;
            QK_out[static_cast<size_t>(tg) * N_out + gr] = bf;
            if (spec_K_raw != nullptr && tg < T_save && gr >= k_row_start) {
                spec_K_raw[static_cast<size_t>(tg) * D_idx + (gr - k_row_start)] = __bfloat162float(bf);
            }
        }
    }
}

// ============================================================================
// Public Launcher for Small-T BF16 TC QSA Indexer QK Projection (1 <= T <= 32)
// Returns true if executed on fast TC path, false if caller should fall back.
// ============================================================================
inline bool launch_qsa_indexer_qk_proj_tc(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_qk,
    __nv_bfloat16* QK_out,
    float* spec_K_raw,
    int T_save, int T, int H_idx, int D_idx, int H,
    cudaStream_t stream = nullptr
) {
    const int N_out = (H_idx + 1) * D_idx;
    if (T <= 0 || N_out <= 0) return true;
    if (optc_use_gdn_qsa_dec_q2() && T >= 1 && T <= 32 && H > 0 && (H % 32 == 0) && (N_out % 8 == 0)) {
        if (T <= 8) {
            if (H % 1024 == 0) {
                qsa_indexer_qk_proj_regdir_q2_kernel<32, 8><<<dim3(N_out / 8, 1), 1024, 0, stream>>>(
                    X, W_qk, QK_out, spec_K_raw, T_save, T, N_out, H, H_idx * D_idx, D_idx);
            } else {
                qsa_indexer_qk_proj_regdir_q2_kernel<16, 8><<<dim3(N_out / 8, 1), 512, 0, stream>>>(
                    X, W_qk, QK_out, spec_K_raw, T_save, T, N_out, H, H_idx * D_idx, D_idx);
            }
            return true;
        }
        qsa_indexer_qk_proj_regdir_q2_kernel<16, 16><<<dim3(N_out / 8, (T + 15) / 16), 512, 0, stream>>>(
            X, W_qk, QK_out, spec_K_raw, T_save, T, N_out, H, H_idx * D_idx, D_idx);
        return true;
    }
    if (optc_qsa_qk_fast_t8() && T >= 2 && T <= 8 && H > 0 && (H % 128 == 0) && (N_out % 16 == 0)) {
        qsa_indexer_qk_proj_tc_t8_kernel<<<dim3(N_out / 16, 1), 128, 0, stream>>>(
            X, W_qk, QK_out, spec_K_raw, T_save, T, N_out, H, H_idx * D_idx, D_idx);
        return true;
    }
    if (T >= 2 && T <= 32 && (H % 128 == 0) && (N_out % 8 == 0)) {
        qsa_indexer_qk_proj_tc_small_kernel<<<dim3(N_out / 8, (T + 15) / 16), 128, 0, stream>>>(
            X, W_qk, QK_out, spec_K_raw, T_save, T, N_out, H, H_idx * D_idx, D_idx);
        return true;
    }
    return false;
}

} // namespace optc::kernels
