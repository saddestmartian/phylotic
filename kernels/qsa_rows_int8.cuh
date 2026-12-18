#pragma once
// Option C Kernel #2 — QSA_ROWS + Persistent Scaled-INT8 Indexer Scorer (PoC C locked: 1.63-1.75x!)
// Parameterized for BOTH idx_head_dim=128 (35B) AND idx_head_dim=256 (Flash-Next),
// auto-tiling arbitrary decode window T into <= 4-row tiles to sustain 4 CTAs/SM across RTX 5090's 170 SMs!

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels {

#ifndef OPTC_QSA_K8V8_X2_TOGGLE_DEFINED
#define OPTC_QSA_K8V8_X2_TOGGLE_DEFINED
inline bool& optc_qsa_k8v8_x2_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_QSA_K8V8_X2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_qsa_k8v8_x2() noexcept { return optc_qsa_k8v8_x2_state(); }
inline void optc_set_qsa_k8v8_x2(bool en) noexcept { optc_qsa_k8v8_x2_state() = en; }
#endif

#ifndef OPTC_QSA_ROWS_Y2_TOGGLE_DEFINED
#define OPTC_QSA_ROWS_Y2_TOGGLE_DEFINED
inline bool& optc_qsa_rows_y2_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_QSA_ROWS_Y2");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}
inline bool optc_use_qsa_rows_y2() noexcept { return optc_qsa_rows_y2_state(); }
inline void optc_set_qsa_rows_y2(bool en) noexcept { optc_qsa_rows_y2_state() = en; }
#endif

// ============================================================================
// Wave X2 Blackwell sm_120a Decode Indexer Kernels (`OPTC_QSA_K8V8_X2`, T=1..16, D=128)
//   1) `qsa_rows_int8_dec_t1_x2_kernel<IS_FP16>`:
//      - 4 lanes/K-block (8 K-blocks/warp = 1024 B/warp) via 1x `LDG.256` (`L2::evict_first`)!
//      - 0 SMEM, 0 barriers, 2 shuffles/head, coalesced uint4/float4 score stores, 0B spills!
//   2) `qsa_rows_int8_tc_dec_x2_kernel<MAX_T, IS_FP16>` (MAX_T = 4, 8, 16):
//      - Exact-sized M-tiles (0 wasted M-warps, 0 double-pass `mh=0..1`), persistent grid (`sh_Q` loaded ONCE!),
//      - Double-buffered `sh_K[2][128][32]` + `cp.async.cg`, INT8 IMMA `m16n8k32.s8.s8`, coalesced stores, 0B spills!
// ============================================================================
__device__ __forceinline__ void qsa_rows_x2_ldg256_i32x8(const int32_t* ptr, int32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    out[0] = static_cast<int32_t>(static_cast<uint32_t>(r0));
    out[1] = static_cast<int32_t>(static_cast<uint32_t>(r0 >> 32));
    out[2] = static_cast<int32_t>(static_cast<uint32_t>(r1));
    out[3] = static_cast<int32_t>(static_cast<uint32_t>(r1 >> 32));
    out[4] = static_cast<int32_t>(static_cast<uint32_t>(r2));
    out[5] = static_cast<int32_t>(static_cast<uint32_t>(r2 >> 32));
    out[6] = static_cast<int32_t>(static_cast<uint32_t>(r3));
    out[7] = static_cast<int32_t>(static_cast<uint32_t>(r3 >> 32));
#else
    const int4 v0 = __ldg(reinterpret_cast<const int4*>(ptr));
    const int4 v1 = __ldg(reinterpret_cast<const int4*>(ptr + 4));
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
#endif
}

template <bool IS_FP16, int WARPS_PER_CTA = 8>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, (WARPS_PER_CTA == 8) ? 4 : 8) qsa_rows_int8_dec_t1_x2_kernel(
    const int32_t* __restrict__ Q_i8, // [1, 4, 32]
    const float* __restrict__ Q_sc,   // [1, 4]
    const int32_t* __restrict__ K_i8, // [NB, 32]
    const float* __restrict__ K_sc,   // [NB]
    void* __restrict__ S_out,         // [NB] __half or float
    int NB,
    const int32_t* __restrict__ d_pos_last = nullptr
) {
    const int nb_eff = (d_pos_last != nullptr) ? min(NB, (*d_pos_last >> 2) + 1) : NB;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int grp    = lane >> 2; // 0..7 -> 8 consecutive K-blocks per warp
    const int sub    = lane & 3;  // 0..3 -> 32B (8 int32) per lane
    const int nwarps = gridDim.x * WARPS_PER_CTA;
    const int wid    = blockIdx.x * WARPS_PER_CTA + warp;

    if (wid * 8 >= nb_eff) return;

    const float qs0 = __ldg(Q_sc + 0);
    const float qs1 = __ldg(Q_sc + 1);
    const float qs2 = __ldg(Q_sc + 2);
    const float qs3 = __ldg(Q_sc + 3);

    int32_t q0[8], q1[8], q2[8], q3[8];
    auto load_q = [&](int h, int32_t (&dst)[8]) {
        const int4 v0 = __ldg(reinterpret_cast<const int4*>(Q_i8 + h * 32 + sub * 8));
        const int4 v1 = __ldg(reinterpret_cast<const int4*>(Q_i8 + h * 32 + sub * 8 + 4));
        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
        dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
    };
    load_q(0, q0);
    load_q(1, q1);
    load_q(2, q2);
    load_q(3, q3);

    const int stride_blks = nwarps * 8;
    for (int b0 = wid * 8; b0 < nb_eff; b0 += stride_blks) {
        const int b = b0 + grp;
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        float ks = 0.0f;
        if (b < nb_eff) {
            int32_t kv[8];
            qsa_rows_x2_ldg256_i32x8(K_i8 + static_cast<size_t>(b) * 32 + sub * 8, kv);
            if (sub == 0) ks = __ldg(K_sc + b);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                d0 = __dp4a(q0[i], kv[i], d0);
                d1 = __dp4a(q1[i], kv[i], d1);
                d2 = __dp4a(q2[i], kv[i], d2);
                d3 = __dp4a(q3[i], kv[i], d3);
            }
        }
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
            d3 += __shfl_xor_sync(0xffffffffu, d3, o);
        }
        float s = 0.0f;
        if (sub == 0 && b < nb_eff) {
            const float h0 = static_cast<float>(max(d0, 0)) * qs0;
            const float h1 = static_cast<float>(max(d1, 0)) * qs1;
            const float h2 = static_cast<float>(max(d2, 0)) * qs2;
            const float h3 = static_cast<float>(max(d3, 0)) * qs3;
            s = ((h0 + h1) + (h2 + h3)) * ks;
        }
        if constexpr (IS_FP16) {
            __half* S_h = reinterpret_cast<__half*>(S_out);
            const float sc = fminf(s, 65504.0f);
            const float s_hi = __shfl_down_sync(0xffffffffu, sc, 4);
            const __half2 h2 = __floats2half2_rn(sc, s_hi);
            const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&h2);
            const uint32_t w0 = __shfl_sync(0xffffffffu, u2, 0);
            const uint32_t w1 = __shfl_sync(0xffffffffu, u2, 8);
            const uint32_t w2 = __shfl_sync(0xffffffffu, u2, 16);
            const uint32_t w3 = __shfl_sync(0xffffffffu, u2, 24);
            if (b0 + 7 < nb_eff) {
                if (lane == 0) {
                    *reinterpret_cast<uint4*>(S_h + b0) = make_uint4(w0, w1, w2, w3);
                }
            } else if (sub == 0 && b < nb_eff) {
                S_h[b] = __float2half_rn(sc);
            }
        } else {
            float* S_f = reinterpret_cast<float*>(S_out);
            const float v0 = __shfl_sync(0xffffffffu, s, (lane < 16) ? 0  : 16);
            const float v1 = __shfl_sync(0xffffffffu, s, (lane < 16) ? 4  : 20);
            const float v2 = __shfl_sync(0xffffffffu, s, (lane < 16) ? 8  : 24);
            const float v3 = __shfl_sync(0xffffffffu, s, (lane < 16) ? 12 : 28);
            if (b0 + 7 < nb_eff) {
                if (lane == 0)  *reinterpret_cast<float4*>(S_f + b0)     = make_float4(v0, v1, v2, v3);
                if (lane == 16) *reinterpret_cast<float4*>(S_f + b0 + 4) = make_float4(v0, v1, v2, v3);
            } else if (sub == 0 && b < nb_eff) {
                S_f[b] = s;
            }
        }
    }
}

template <int MAX_T, bool IS_FP16, int BN_K = 128, bool DOUBLE_BUF = true>
__global__ void __launch_bounds__(256, (BN_K == 64 && !DOUBLE_BUF) ? 4 : ((BN_K == 64) ? 3 : 2)) qsa_rows_int8_tc_dec_x2_kernel(
    const int32_t* __restrict__ Q_i8, // [T, 4, 32]
    const float* __restrict__ Q_sc,   // [T, 4]
    const int32_t* __restrict__ K_i8, // [NB, 32]
    const float* __restrict__ K_sc,   // [NB]
    void* __restrict__ S_out,         // [T, NB] __half or float
    int T, int NB,
    const int32_t* __restrict__ d_pos_last = nullptr
) {
    static_assert(MAX_T == 4 || MAX_T == 8 || MAX_T == 16, "MAX_T must be 4, 8, or 16");
    static_assert(BN_K == 64 || BN_K == 128, "BN_K must be 64 or 128");
    constexpr int Q_ROWS   = MAX_T * 4;
    constexpr int MW       = MAX_T / 4;         // 1, 2, or 4 M-warps (16 Q-rows = 4 tokens each)
    constexpr int NW       = 8 / MW;            // 8, 4, or 2 N-warps
    constexpr int N_TILES  = (BN_K / 8) / NW;   // tiles of 8 K-blocks per warp
    constexpr int K_STAGES = DOUBLE_BUF ? 2 : 1;

    const int nb_eff = (d_pos_last != nullptr) ? min(NB, (*d_pos_last >> 2) + 1) : NB;
    int blk_base = static_cast<int>(blockIdx.x) * BN_K;
    if (blk_base >= nb_eff) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp / NW; // 0 .. MW-1
    const int wn   = warp % NW; // 0 .. NW-1
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    __shared__ alignas(16) int32_t sh_Q[Q_ROWS][32];
    __shared__ alignas(16) int32_t sh_K[K_STAGES][BN_K][32];
    __shared__ alignas(16) float   sh_Qsc[Q_ROWS];
    __shared__ alignas(16) float   sh_Ksc[K_STAGES][BN_K];

    auto issue_k_tile = [&](int buf, int b_start) {
        const int k_rows_valid = min(BN_K, nb_eff - b_start);
        constexpr int K_ITERS = (BN_K * 8) / 256; // 2 for BN=64, 4 for BN=128
        #pragma unroll
        for (int iter = 0; iter < K_ITERS; ++iter) {
            const int idx   = tid + iter * 256;
            const int r     = idx >> 3;
            const int c4    = idx & 7;
            const int c4_sw = c4 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[buf][r][c4_sw * 4]));
            const int kb = (r < k_rows_valid) ? 16 : 0;
            const int rk = (r < k_rows_valid) ? r : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(K_i8 + static_cast<size_t>(b_start + rk) * 32 + c4 * 4), "r"(kb));
        }
        asm volatile("cp.async.commit_group;\n");
        if (tid < BN_K) {
            sh_Ksc[buf][tid] = (tid < k_rows_valid) ? __ldg(K_sc + b_start + tid) : 0.0f;
        }
    };

    // Issue K tile 0 + load Q ONCE for the persistent CTA!
    issue_k_tile(0, blk_base);
    const int q_rows_valid = min(Q_ROWS, T * 4);
    constexpr int Q_VEC4 = Q_ROWS * 8;
    for (int idx = tid; idx < Q_VEC4; idx += 256) {
        const int r     = idx >> 3;
        const int c4    = idx & 7;
        const int c4_sw = c4 ^ (r & 7);
        if (r < q_rows_valid) {
            *reinterpret_cast<int4*>(&sh_Q[r][c4_sw * 4]) =
                __ldg(reinterpret_cast<const int4*>(Q_i8 + static_cast<size_t>(r) * 32 + c4 * 4));
        } else {
            *reinterpret_cast<int4*>(&sh_Q[r][c4_sw * 4]) = make_int4(0, 0, 0, 0);
        }
    }
    if (tid < Q_ROWS) {
        sh_Qsc[tid] = (tid < q_rows_valid) ? __ldg(Q_sc + tid) : 0.0f;
    }
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    auto sum4_tree = [](float v) {
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        return v;
    };

    const int qr0   = wt * 16 + g;
    const int qr1   = qr0 + 8;
    const float qs0 = sh_Qsc[qr0];
    const float qs1 = sh_Qsc[qr1];
    const int tok_a = wt * 4;
    const int step_blks = static_cast<int>(gridDim.x) * BN_K;

    int stage = 0;
    for (; blk_base < nb_eff; blk_base += step_blks, ++stage) {
        const int cur      = DOUBLE_BUF ? (stage & 1) : 0;
        const int nxt      = DOUBLE_BUF ? (cur ^ 1) : 0;
        const int next_blk = blk_base + step_blks;
        const bool has_next = DOUBLE_BUF && (next_blk < nb_eff);

        if constexpr (DOUBLE_BUF) {
            if (has_next) issue_k_tile(nxt, next_blk);
        }

        int acc[N_TILES][4];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0;

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            const int c4_0 = (ks >> 2) ^ g;
            const int c4_1 = ((ks + 4) >> 2) ^ g;
            const uint32_t a0 = static_cast<uint32_t>(sh_Q[qr0][c4_0 * 4 + t]);
            const uint32_t a1 = static_cast<uint32_t>(sh_Q[qr1][c4_0 * 4 + t]);
            const uint32_t a2 = static_cast<uint32_t>(sh_Q[qr0][c4_1 * 4 + t]);
            const uint32_t a3 = static_cast<uint32_t>(sh_Q[qr1][c4_1 * 4 + t]);
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int kr = wn * (N_TILES * 8) + ni * 8 + g;
                const uint32_t b0 = static_cast<uint32_t>(sh_K[cur][kr][c4_0 * 4 + t]);
                const uint32_t b1 = static_cast<uint32_t>(sh_K[cur][kr][c4_1 * 4 + t]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(acc[ni][0]), "+r"(acc[ni][1]), "+r"(acc[ni][2]), "+r"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        if constexpr (IS_FP16) {
            __half* S_h = reinterpret_cast<__half*>(S_out);
            auto store_h2 = [&](int tok, uint32_t packed_h2) {
                if (tok >= T || g >= N_TILES) return;
                const int gb0 = blk_base + wn * (N_TILES * 8) + lane * 2;
                if (gb0 + 1 < nb_eff && (((static_cast<size_t>(tok) * NB + gb0) & 1u) == 0u)) {
                    *reinterpret_cast<uint32_t*>(&S_h[static_cast<size_t>(tok) * NB + gb0]) = packed_h2;
                } else {
                    const __half2 h2 = *reinterpret_cast<const __half2*>(&packed_h2);
                    if (gb0 < nb_eff)     S_h[static_cast<size_t>(tok) * NB + gb0]     = __low2half(h2);
                    if (gb0 + 1 < nb_eff) S_h[static_cast<size_t>(tok) * NB + gb0 + 1] = __high2half(h2);
                }
            };
            {
                uint32_t out_a = 0u, out_b = 0u;
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    const int lb0 = wn * (N_TILES * 8) + ni * 8 + t * 2;
                    const float2 ks = *reinterpret_cast<const float2*>(&sh_Ksc[cur][lb0]);
                    const float v0  = sum4_tree(static_cast<float>(max(acc[ni][0], 0)) * qs0);
                    const float v1  = sum4_tree(static_cast<float>(max(acc[ni][1], 0)) * qs0);
                    const float s00 = fminf(v0 * ks.x, 65504.0f);
                    const float s01 = fminf(v1 * ks.y, 65504.0f);
                    const __half2 p0 = __floats2half2_rn(s00, s01);
                    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&p0);
                    const uint32_t va = __shfl_sync(0xffffffffu, u0, t);
                    const uint32_t vb = __shfl_sync(0xffffffffu, u0, 16 + t);
                    if (g == ni) { out_a = va; out_b = vb; }
                }
                store_h2(tok_a + 0, out_a);
                store_h2(tok_a + 1, out_b);
            }
            if (tok_a + 2 < T) {
                uint32_t out_c = 0u, out_d = 0u;
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    const int lb0 = wn * (N_TILES * 8) + ni * 8 + t * 2;
                    const float2 ks = *reinterpret_cast<const float2*>(&sh_Ksc[cur][lb0]);
                    const float v2  = sum4_tree(static_cast<float>(max(acc[ni][2], 0)) * qs1);
                    const float v3  = sum4_tree(static_cast<float>(max(acc[ni][3], 0)) * qs1);
                    const float s10 = fminf(v2 * ks.x, 65504.0f);
                    const float s11 = fminf(v3 * ks.y, 65504.0f);
                    const __half2 p1 = __floats2half2_rn(s10, s11);
                    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&p1);
                    const uint32_t vc = __shfl_sync(0xffffffffu, u1, t);
                    const uint32_t vd = __shfl_sync(0xffffffffu, u1, 16 + t);
                    if (g == ni) { out_c = vc; out_d = vd; }
                }
                store_h2(tok_a + 2, out_c);
                store_h2(tok_a + 3, out_d);
            }
        } else {
            float* S_f = reinterpret_cast<float*>(S_out);
            auto store_f2 = [&](int tok, float sx, float sy) {
                if (tok >= T || g >= N_TILES) return;
                const int gb0 = blk_base + wn * (N_TILES * 8) + lane * 2;
                if (gb0 + 1 < nb_eff && (((static_cast<size_t>(tok) * NB + gb0) & 1u) == 0u)) {
                    *reinterpret_cast<float2*>(&S_f[static_cast<size_t>(tok) * NB + gb0]) = make_float2(sx, sy);
                } else {
                    if (gb0 < nb_eff)     S_f[static_cast<size_t>(tok) * NB + gb0]     = sx;
                    if (gb0 + 1 < nb_eff) S_f[static_cast<size_t>(tok) * NB + gb0 + 1] = sy;
                }
            };
            {
                float ax = 0.0f, ay = 0.0f, bx = 0.0f, by = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    const int lb0 = wn * (N_TILES * 8) + ni * 8 + t * 2;
                    const float2 ks = *reinterpret_cast<const float2*>(&sh_Ksc[cur][lb0]);
                    const float s00 = sum4_tree(static_cast<float>(max(acc[ni][0], 0)) * qs0) * ks.x;
                    const float s01 = sum4_tree(static_cast<float>(max(acc[ni][1], 0)) * qs0) * ks.y;
                    const float vax = __shfl_sync(0xffffffffu, s00, t);
                    const float vay = __shfl_sync(0xffffffffu, s01, t);
                    const float vbx = __shfl_sync(0xffffffffu, s00, 16 + t);
                    const float vby = __shfl_sync(0xffffffffu, s01, 16 + t);
                    if (g == ni) { ax = vax; ay = vay; bx = vbx; by = vby; }
                }
                store_f2(tok_a + 0, ax, ay);
                store_f2(tok_a + 1, bx, by);
            }
            if (tok_a + 2 < T) {
                float cx = 0.0f, cy = 0.0f, dx = 0.0f, dy = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    const int lb0 = wn * (N_TILES * 8) + ni * 8 + t * 2;
                    const float2 ks = *reinterpret_cast<const float2*>(&sh_Ksc[cur][lb0]);
                    const float s10 = sum4_tree(static_cast<float>(max(acc[ni][2], 0)) * qs1) * ks.x;
                    const float s11 = sum4_tree(static_cast<float>(max(acc[ni][3], 0)) * qs1) * ks.y;
                    const float vcx = __shfl_sync(0xffffffffu, s10, t);
                    const float vcy = __shfl_sync(0xffffffffu, s11, t);
                    const float vdx = __shfl_sync(0xffffffffu, s10, 16 + t);
                    const float vdy = __shfl_sync(0xffffffffu, s11, 16 + t);
                    if (g == ni) { cx = vcx; cy = vcy; dx = vdx; dy = vdy; }
                }
                store_f2(tok_a + 2, cx, cy);
                store_f2(tok_a + 3, dx, dy);
            }
        }

        if constexpr (DOUBLE_BUF) {
            if (has_next) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        } else {
            break;
        }
    }
}

// ============================================================================
// Wave Y2 Blackwell sm_120a Streaming `LDG.256` IMMA Decode Indexer
// (`OPTC_QSA_ROWS_Y2`, T=2..16, D=128):
//   - `qsa_rows_int8_dec_y2_smem_kernel<MAX_T, IS_FP16>` (MAX_T in {8, 16}, BN_K = 64):
//     * Single-buffered `sh_K[64][32]` + `sh_Ksc[64]` = 8,448 B SMEM (4.5x less than X2's 38.0 KB!),
//       non-persistent 1-tile/CTA grid -> 48 regs (5 CTAs/SM = 40 warps/SM vs 2 CTAs/SM in X2),
//       0B spills, 1 barrier total, zero persistent tail-wave stragglers!
//     * 0B `sh_Q`: each M-warp loads its 4 tokens' Q weights directly from L2 into 16 registers
//       (`qa0[8]`, `qa1[8]`) overlapped behind the initial cold-HBM `LDG.256`!
//     * Exact int32 K-dimension permutation invariance: all 256 threads load 64 K-blocks (8,192 B)
//       via 1x `LDG.256` (`ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.b64`), commit
//       via 2x `STS.128` (0 bank conflicts!), and run 2-tile interleaved IMMAs (`2x LDS.128`, 0 bank conflicts!).
// ============================================================================
__device__ __forceinline__ void qsa_rows_y2_ldg256_i32x8(const int32_t* ptr, uint32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t r0, r1, r2, r3;
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.b64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(ptr));
    out[0] = static_cast<uint32_t>(r0);
    out[1] = static_cast<uint32_t>(r0 >> 32);
    out[2] = static_cast<uint32_t>(r1);
    out[3] = static_cast<uint32_t>(r1 >> 32);
    out[4] = static_cast<uint32_t>(r2);
    out[5] = static_cast<uint32_t>(r2 >> 32);
    out[6] = static_cast<uint32_t>(r3);
    out[7] = static_cast<uint32_t>(r3 >> 32);
#else
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(ptr));
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(ptr + 4));
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
#endif
}

__device__ __forceinline__ float qsa_rows_y2_ldg_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

template <int MAX_T, bool IS_FP16>
__global__ void __launch_bounds__(256, 5)
qsa_rows_int8_dec_y2_smem_kernel(
    const int32_t* __restrict__ Q_i8, // [T, 4, 32]
    const float* __restrict__ Q_sc,   // [T, 4]
    const int32_t* __restrict__ K_i8, // [NB, 32]
    const float* __restrict__ K_sc,   // [NB]
    void* __restrict__ S_out,         // [T, NB] __half or float
    int T, int NB,
    const int32_t* __restrict__ d_pos_last = nullptr
) {
    static_assert(MAX_T == 8 || MAX_T == 16, "MAX_T must be 8 or 16");
    constexpr int BN_K    = 64;
    constexpr int MW      = MAX_T / 4;       // 2 or 4 M-warps
    constexpr int NW      = 8 / MW;          // 4 or 2 N-warps
    constexpr int N_TILES = (BN_K / 8) / NW; // 2 (MAX_T=8) or 4 (MAX_T=16)

    const int nb_eff   = (d_pos_last != nullptr) ? min(NB, (*d_pos_last >> 2) + 1) : NB;
    const int blk_base = static_cast<int>(blockIdx.x) * BN_K;
    if (blk_base >= nb_eff) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp / NW;   // 0 .. MW-1
    const int wn   = warp % NW;   // 0 .. NW-1
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    const int r_ld  = tid >> 2;   // 0..63 (exact 1x LDG.256/thread covers 64 K-blocks = 8,192 B!)
    const int t_ld  = tid & 3;    // 0..3
    const int c4_s0 = (t_ld * 2) ^ (r_ld & 7);
    const int c4_s1 = (t_ld * 2 + 1) ^ (r_ld & 7);

    // 8,448 B static SMEM (4.5x less than X2!) + 0B sh_Q + 1 barrier total -> 5-6 CTAs/SM (40-48 warps/SM)!
    __shared__ alignas(16) uint4 sh_K[BN_K][8];
    __shared__ alignas(16) float sh_Ksc[BN_K];

    // Step 1: Issue 1x LDG.256 (`L1::no_allocate.L2::evict_first.L2::256B`) FIRST so HBM overlaps Q load!
    uint32_t kv[8];
    float ksc = 0.0f;
    if (blk_base + BN_K <= nb_eff) {
        qsa_rows_y2_ldg256_i32x8(K_i8 + static_cast<size_t>(blk_base + r_ld) * 32 + t_ld * 8, kv);
        if (tid < BN_K) ksc = qsa_rows_y2_ldg_f32(K_sc + blk_base + tid);
    } else {
        if (blk_base + r_ld < nb_eff) {
            qsa_rows_y2_ldg256_i32x8(K_i8 + static_cast<size_t>(blk_base + r_ld) * 32 + t_ld * 8, kv);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) kv[i] = 0u;
        }
        if (tid < BN_K) {
            ksc = (blk_base + tid < nb_eff) ? qsa_rows_y2_ldg_f32(K_sc + blk_base + tid) : 0.0f;
        }
    }

    // Step 2: Load THIS warp's 4 tokens (16 Q rows) from L2 into 16 registers while K LDG.256 is in flight!
    const int tok_a = wt * 4;
    const int q_rows_valid = T * 4;
    const int qr0 = wt * 16 + g;
    const int qr1 = qr0 + 8;
    uint32_t qa0[8], qa1[8];
    float qs0 = 0.0f, qs1 = 0.0f;
    if (qr0 < q_rows_valid) {
        const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(Q_i8 + static_cast<size_t>(qr0) * 32 + t * 8));
        const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(Q_i8 + static_cast<size_t>(qr0) * 32 + t * 8 + 4));
        qa0[0] = v0.x; qa0[1] = v0.y; qa0[2] = v0.z; qa0[3] = v0.w;
        qa0[4] = v1.x; qa0[5] = v1.y; qa0[6] = v1.z; qa0[7] = v1.w;
        qs0 = __ldg(Q_sc + qr0);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) qa0[i] = 0u;
    }
    if (qr1 < q_rows_valid) {
        const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(Q_i8 + static_cast<size_t>(qr1) * 32 + t * 8));
        const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(Q_i8 + static_cast<size_t>(qr1) * 32 + t * 8 + 4));
        qa1[0] = v0.x; qa1[1] = v0.y; qa1[2] = v0.z; qa1[3] = v0.w;
        qa1[4] = v1.x; qa1[5] = v1.y; qa1[6] = v1.z; qa1[7] = v1.w;
        qs1 = __ldg(Q_sc + qr1);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) qa1[i] = 0u;
    }

    // Step 3: Commit K tile into XOR-swizzled SMEM (2x STS.128, 0 bank conflicts) + single barrier!
    sh_K[r_ld][c4_s0] = make_uint4(kv[0], kv[1], kv[2], kv[3]);
    sh_K[r_ld][c4_s1] = make_uint4(kv[4], kv[5], kv[6], kv[7]);
    if (tid < BN_K) sh_Ksc[tid] = ksc;
    __syncthreads();

    if (tok_a >= T) return;

    auto sum4_tree = [](float v) {
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        return v;
    };

    const int c4_l0 = (t * 2) ^ g;
    const int c4_l1 = (t * 2 + 1) ^ g;

    uint32_t out0 = 0u, out1 = 0u, out2 = 0u, out3 = 0u;
    float2 f0 = make_float2(0.0f, 0.0f), f1 = make_float2(0.0f, 0.0f);
    float2 f2 = make_float2(0.0f, 0.0f), f3 = make_float2(0.0f, 0.0f);

    // Step 4: Interleaved 2-tile IMMAs (8 back-to-back IMMAs, 2x LDS.128/tile, 0 bank conflicts!)
    #pragma unroll
    for (int ni0 = 0; ni0 < N_TILES; ni0 += 2) {
        const int kr0 = wn * (N_TILES * 8) + ni0 * 8 + g;
        const int kr1 = kr0 + 8;
        const uint4 b0_01 = sh_K[kr0][c4_l0];
        const uint4 b1_01 = sh_K[kr1][c4_l0];
        const uint4 b0_23 = sh_K[kr0][c4_l1];
        const uint4 b1_23 = sh_K[kr1][c4_l1];

        int a00 = 0, a01 = 0, a02 = 0, a03 = 0;
        int a10 = 0, a11 = 0, a12 = 0, a13 = 0;

        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+r"(a00), "+r"(a01), "+r"(a02), "+r"(a03)
                     : "r"(qa0[0]), "r"(qa1[0]), "r"(qa0[1]), "r"(qa1[1]), "r"(b0_01.x), "r"(b0_01.y));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+r"(a10), "+r"(a11), "+r"(a12), "+r"(a13)
                     : "r"(qa0[0]), "r"(qa1[0]), "r"(qa0[1]), "r"(qa1[1]), "r"(b1_01.x), "r"(b1_01.y));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+r"(a00), "+r"(a01), "+r"(a02), "+r"(a03)
                     : "r"(qa0[2]), "r"(qa1[2]), "r"(qa0[3]), "r"(qa1[3]), "r"(b0_01.z), "r"(b0_01.w));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+r"(a10), "+r"(a11), "+r"(a12), "+r"(a13)
                     : "r"(qa0[2]), "r"(qa1[2]), "r"(qa0[3]), "r"(qa1[3]), "r"(b1_01.z), "r"(b1_01.w));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+r"(a00), "+r"(a01), "+r"(a02), "+r"(a03)
                     : "r"(qa0[4]), "r"(qa1[4]), "r"(qa0[5]), "r"(qa1[5]), "r"(b0_23.x), "r"(b0_23.y));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+r"(a10), "+r"(a11), "+r"(a12), "+r"(a13)
                     : "r"(qa0[4]), "r"(qa1[4]), "r"(qa0[5]), "r"(qa1[5]), "r"(b1_23.x), "r"(b1_23.y));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+r"(a00), "+r"(a01), "+r"(a02), "+r"(a03)
                     : "r"(qa0[6]), "r"(qa1[6]), "r"(qa0[7]), "r"(qa1[7]), "r"(b0_23.z), "r"(b0_23.w));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+r"(a10), "+r"(a11), "+r"(a12), "+r"(a13)
                     : "r"(qa0[6]), "r"(qa1[6]), "r"(qa0[7]), "r"(qa1[7]), "r"(b1_23.z), "r"(b1_23.w));

        auto epilogue_one = [&](int ni, int c0, int c1, int c2, int c3) {
            const int lb0 = wn * (N_TILES * 8) + ni * 8 + t * 2;
            const float2 ks = *reinterpret_cast<const float2*>(&sh_Ksc[lb0]);
            if constexpr (IS_FP16) {
                const float v0  = sum4_tree(static_cast<float>(max(c0, 0)) * qs0);
                const float v1  = sum4_tree(static_cast<float>(max(c1, 0)) * qs0);
                const __half2 p0 = __floats2half2_rn(fminf(v0 * ks.x, 65504.0f),
                                                     fminf(v1 * ks.y, 65504.0f));
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&p0);
                const uint32_t va = __shfl_sync(0xffffffffu, u0, t);
                const uint32_t vb = __shfl_sync(0xffffffffu, u0, 16 + t);
                if (g == ni) { out0 = va; out1 = vb; }

                if (tok_a + 2 < T) {
                    const float v2  = sum4_tree(static_cast<float>(max(c2, 0)) * qs1);
                    const float v3  = sum4_tree(static_cast<float>(max(c3, 0)) * qs1);
                    const __half2 p1 = __floats2half2_rn(fminf(v2 * ks.x, 65504.0f),
                                                         fminf(v3 * ks.y, 65504.0f));
                    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&p1);
                    const uint32_t vc = __shfl_sync(0xffffffffu, u1, t);
                    const uint32_t vd = __shfl_sync(0xffffffffu, u1, 16 + t);
                    if (g == ni) { out2 = vc; out3 = vd; }
                }
            } else {
                const float s00 = sum4_tree(static_cast<float>(max(c0, 0)) * qs0) * ks.x;
                const float s01 = sum4_tree(static_cast<float>(max(c1, 0)) * qs0) * ks.y;
                const float vax = __shfl_sync(0xffffffffu, s00, t);
                const float vay = __shfl_sync(0xffffffffu, s01, t);
                const float vbx = __shfl_sync(0xffffffffu, s00, 16 + t);
                const float vby = __shfl_sync(0xffffffffu, s01, 16 + t);
                if (g == ni) { f0 = make_float2(vax, vay); f1 = make_float2(vbx, vby); }

                if (tok_a + 2 < T) {
                    const float s10 = sum4_tree(static_cast<float>(max(c2, 0)) * qs1) * ks.x;
                    const float s11 = sum4_tree(static_cast<float>(max(c3, 0)) * qs1) * ks.y;
                    const float vcx = __shfl_sync(0xffffffffu, s10, t);
                    const float vcy = __shfl_sync(0xffffffffu, s11, t);
                    const float vdx = __shfl_sync(0xffffffffu, s10, 16 + t);
                    const float vdy = __shfl_sync(0xffffffffu, s11, 16 + t);
                    if (g == ni) { f2 = make_float2(vcx, vcy); f3 = make_float2(vdx, vdy); }
                }
            }
        };
        epilogue_one(ni0,     a00, a01, a02, a03);
        epilogue_one(ni0 + 1, a10, a11, a12, a13);
    }

    // Step 5: Coalesced 32B/64B FP16 or 64B/128B FP32 stores
    if (g < N_TILES) {
        const int gb0 = blk_base + wn * (N_TILES * 8) + lane * 2;
        const bool fast_even = (gb0 + 1 < nb_eff) && ((NB & 1) == 0);
        if constexpr (IS_FP16) {
            __half* S_h = reinterpret_cast<__half*>(S_out);
            auto st_h2 = [&](int tok, uint32_t val) {
                if (tok >= T) return;
                const size_t off = static_cast<size_t>(tok) * NB + gb0;
                if (fast_even || (gb0 + 1 < nb_eff && ((off & 1u) == 0u))) {
                    *reinterpret_cast<uint32_t*>(&S_h[off]) = val;
                } else {
                    const __half2 h2 = *reinterpret_cast<const __half2*>(&val);
                    if (gb0 < nb_eff)     S_h[off]     = __low2half(h2);
                    if (gb0 + 1 < nb_eff) S_h[off + 1] = __high2half(h2);
                }
            };
            st_h2(tok_a + 0, out0);
            st_h2(tok_a + 1, out1);
            if (tok_a + 2 < T) { st_h2(tok_a + 2, out2); st_h2(tok_a + 3, out3); }
        } else {
            float* S_f = reinterpret_cast<float*>(S_out);
            auto st_f2 = [&](int tok, float2 val) {
                if (tok >= T) return;
                const size_t off = static_cast<size_t>(tok) * NB + gb0;
                if (fast_even || (gb0 + 1 < nb_eff && ((off & 1u) == 0u))) {
                    *reinterpret_cast<float2*>(&S_f[off]) = val;
                } else {
                    if (gb0 < nb_eff)     S_f[off]     = val.x;
                    if (gb0 + 1 < nb_eff) S_f[off + 1] = val.y;
                }
            };
            st_f2(tok_a + 0, f0);
            st_f2(tok_a + 1, f1);
            if (tok_a + 2 < T) { st_f2(tok_a + 2, f2); st_f2(tok_a + 3, f3); }
        }
    }
}

template <bool IS_FP16>
inline bool launch_qsa_rows_int8_dec_y2(
    const int32_t* Q_i8, const float* Q_sc,
    const int32_t* K_i8, const float* K_sc,
    void* S_out, int T, int NB, int idx_head_dim, int /*num_sms*/,
    cudaStream_t stream, const int32_t* d_pos_last
) {
    if (idx_head_dim != 128 || T < 2 || T > 16 || NB <= 0) return false;
    constexpr int BLKS_PER_CTA = 64;
    const int grid = (NB + BLKS_PER_CTA - 1) / BLKS_PER_CTA;
    if (T <= 8) {
        qsa_rows_int8_dec_y2_smem_kernel<8, IS_FP16><<<grid, 256, 0, stream>>>(
            Q_i8, Q_sc, K_i8, K_sc, S_out, T, NB, d_pos_last);
    } else {
        qsa_rows_int8_dec_y2_smem_kernel<16, IS_FP16><<<grid, 256, 0, stream>>>(
            Q_i8, Q_sc, K_i8, K_sc, S_out, T, NB, d_pos_last);
    }
    return true;
}

template <bool IS_FP16>
inline bool launch_qsa_rows_int8_dec_x2(
    const int32_t* Q_i8, const float* Q_sc,
    const int32_t* K_i8, const float* K_sc,
    void* S_out, int T, int NB, int idx_head_dim, int num_sms,
    cudaStream_t stream, const int32_t* d_pos_last
) {
    if (idx_head_dim != 128 || T <= 0 || T > 16 || NB <= 0) return false;
    if (T == 1) {
        if (NB <= 2048) {
            const int grid = (NB + 7) / 8;
            qsa_rows_int8_dec_t1_x2_kernel<IS_FP16, 1><<<grid, 32, 0, stream>>>(
                Q_i8, Q_sc, K_i8, K_sc, S_out, NB, d_pos_last);
        } else {
            const int blocks_needed = (NB + 63) / 64;
            const int grid = (blocks_needed < num_sms * 4) ? blocks_needed : (num_sms * 4);
            qsa_rows_int8_dec_t1_x2_kernel<IS_FP16, 8><<<grid, 256, 0, stream>>>(
                Q_i8, Q_sc, K_i8, K_sc, S_out, NB, d_pos_last);
        }
        return true;
    }
    if (optc_use_qsa_rows_y2()) {
        if (launch_qsa_rows_int8_dec_y2<IS_FP16>(
                Q_i8, Q_sc, K_i8, K_sc, S_out, T, NB, idx_head_dim, num_sms, stream, d_pos_last)) {
            return true;
        }
    }
    if (T > 8) {
        const int tiles_needed = (NB + 63) / 64;
        if (tiles_needed <= num_sms * 3) {
            // Single-tile-per-CTA path (NB <= 32K): 17 KB SMEM -> 4+ CTAs/SM, 0 loop/double-buf overhead!
            qsa_rows_int8_tc_dec_x2_kernel<16, IS_FP16, 64, false><<<tiles_needed, 256, 0, stream>>>(
                Q_i8, Q_sc, K_i8, K_sc, S_out, T, NB, d_pos_last);
        } else {
            const int grid = num_sms * 3;
            qsa_rows_int8_tc_dec_x2_kernel<16, IS_FP16, 64, true><<<grid, 256, 0, stream>>>(
                Q_i8, Q_sc, K_i8, K_sc, S_out, T, NB, d_pos_last);
        }
        return true;
    }
    if (NB <= 2048 && T > 4) {
        const int grid = (NB + 63) / 64;
        qsa_rows_int8_tc_dec_x2_kernel<8, IS_FP16, 64, false><<<grid, 256, 0, stream>>>(
            Q_i8, Q_sc, K_i8, K_sc, S_out, T, NB, d_pos_last);
        return true;
    }
    const int tiles_needed = (NB + 127) / 128;
    const int grid = (tiles_needed < num_sms * 2) ? tiles_needed : (num_sms * 2);
    if (T <= 4) {
        qsa_rows_int8_tc_dec_x2_kernel<4, IS_FP16, 128, true><<<grid, 256, 0, stream>>>(
            Q_i8, Q_sc, K_i8, K_sc, S_out, T, NB, d_pos_last);
    } else {
        qsa_rows_int8_tc_dec_x2_kernel<8, IS_FP16, 128, true><<<grid, 256, 0, stream>>>(
            Q_i8, Q_sc, K_i8, K_sc, S_out, T, NB, d_pos_last);
    }
    return true;
}

// Quantize BF16 query/key rows [N, D] into packed int8x4 [N, D/4] + FP32 scale [N] (D multiple of 128)
__global__ void quantize_rows_int8_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    int32_t* __restrict__ out_i8x4,
    float* __restrict__ out_scale,
    int N,
    int D
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* src = in_bf16 + static_cast<size_t>(row) * D;

    float amax = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
    }
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float sm[4];
    if ((tid & 31) == 0) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = sm[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) m = fmaxf(m, sm[w]);
        sm[0] = fmaxf(m / 127.0f, 1e-8f);
        out_scale[row] = sm[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / sm[0];
    const int D4 = D >> 2;
    int32_t* dst = out_i8x4 + static_cast<size_t>(row) * D4;
    for (int j = tid; j < D4; j += blockDim.x) {
        int32_t packed = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = __bfloat162float(src[j * 4 + c]) * inv_sc;
            int q = __float2int_rn(fminf(fmaxf(v, -127.0f), 127.0f));
            packed |= (q & 0xFF) << (c * 8);
        }
        dst[j] = packed;
    }
}

// Persistent Scaled-INT8 QSA_ROWS kernel (4 indexer Q heads, 1 KV head, 6-shuffle 4-head scatter)
// VECS = idx_head_dim / 128 (1 for D=128, 2 for D=256!)
template <int NQ, int VECS = 1>
__global__ void qsa_rows_int8_kernel(
    const int32_t* __restrict__ Q_i8, // [NQ, 4, 32 * VECS]
    const float* __restrict__ Q_sc,   // [NQ, 4]
    const int32_t* __restrict__ K_i8, // [NB, 32 * VECS]
    const float* __restrict__ K_sc,   // [NB]
    float* __restrict__ S,            // [NQ, NB]
    int NB,
    const int32_t* __restrict__ d_pos_last = nullptr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int STRIDE = 32 * VECS;

    int32_t qr[NQ][4][VECS];
    float qs[NQ][4];
    #pragma unroll
    for (int t = 0; t < NQ; ++t) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            qs[t][h] = Q_sc[t * 4 + h];
            #pragma unroll
            for (int v = 0; v < VECS; ++v) {
                qr[t][h][v] = Q_i8[(t * 4 + h) * STRIDE + v * 32 + lane];
            }
        }
    }

    const int nwarps = gridDim.x * (blockDim.x >> 5);
    const int wid = blockIdx.x * (blockDim.x >> 5) + warp;
    const int nb_eff = (d_pos_last != nullptr) ? min(NB, (*d_pos_last >> 2) + 1) : NB;
    for (int b = wid; b < nb_eff; b += nwarps) {
        int32_t kv[VECS];
        #pragma unroll
        for (int v = 0; v < VECS; ++v) {
            kv[v] = K_i8[static_cast<size_t>(b) * STRIDE + v * 32 + lane];
        }
        const float ks = K_sc[b];
        #pragma unroll
        for (int t = 0; t < NQ; ++t) {
            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            #pragma unroll
            for (int v = 0; v < VECS; ++v) {
                d0 = __dp4a(qr[t][0][v], kv[v], d0);
                d1 = __dp4a(qr[t][1][v], kv[v], d1);
                d2 = __dp4a(qr[t][2][v], kv[v], d2);
                d3 = __dp4a(qr[t][3][v], kv[v], d3);
            }
            // 6-shuffle 4-head scatter
            d0 += __shfl_xor_sync(0xffffffffu, d0, 16); d0 += __shfl_xor_sync(0xffffffffu, d0, 8);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 16); d1 += __shfl_xor_sync(0xffffffffu, d1, 8);
            d2 += __shfl_xor_sync(0xffffffffu, d2, 16); d2 += __shfl_xor_sync(0xffffffffu, d2, 8);
            d3 += __shfl_xor_sync(0xffffffffu, d3, 16); d3 += __shfl_xor_sync(0xffffffffu, d3, 8);
            const int grp = lane >> 3;
            int mine = (grp == 0) ? d0 : (grp == 1) ? d1 : (grp == 2) ? d2 : d3;
            mine += __shfl_xor_sync(0xffffffffu, mine, 4);
            mine += __shfl_xor_sync(0xffffffffu, mine, 2);
            mine += __shfl_xor_sync(0xffffffffu, mine, 1);
            float h0 = fmaxf(static_cast<float>(__shfl_sync(0xffffffffu, mine, 0)) * qs[t][0] * ks, 0.0f);
            float h1 = fmaxf(static_cast<float>(__shfl_sync(0xffffffffu, mine, 8)) * qs[t][1] * ks, 0.0f);
            float h2 = fmaxf(static_cast<float>(__shfl_sync(0xffffffffu, mine, 16)) * qs[t][2] * ks, 0.0f);
            float h3 = fmaxf(static_cast<float>(__shfl_sync(0xffffffffu, mine, 24)) * qs[t][3] * ks, 0.0f);
            if (lane == 0) S[static_cast<size_t>(t) * NB + b] = h0 + h1 + h2 + h3;
        }
    }
}

// Wide-T Prefill INT8 IMMA Tensor-Core Indexer Scorer (m16n8k32.s32.s8.s8.s32, 0-ULP bit-exact vs DP4A!)
// Tile: BM=16 tokens (64 Q-head rows) x BN=64 K-blocks | 8 warps (4 tok-groups x 2 K-halves)
// All 4 heads of each token live in adjacent g-lanes (lane + 0,4,8,12) -> zero-SMEM exact ((h0+h1)+h2)+h3 reduction!
template <int VECS = 1>
__global__ void qsa_rows_int8_tc_prefill_kernel(
    const int32_t* __restrict__ Q_i8, // [T, 4, 32 * VECS]
    const float* __restrict__ Q_sc,   // [T, 4]
    const int32_t* __restrict__ K_i8, // [NB, 32 * VECS]
    const float* __restrict__ K_sc,   // [NB]
    float* __restrict__ S,            // [T, NB]
    int T, int NB,
    const int32_t* __restrict__ d_pos_last = nullptr
) {
    const int nb_eff = (d_pos_last != nullptr) ? min(NB, (*d_pos_last >> 2) + 1) : NB;
    const int blk_base = blockIdx.x * 64;
    const int tok_base = blockIdx.y * 16;
    if (blk_base >= nb_eff || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 1;   // 0..3 -> 4 tokens (16 Q-head rows)
    const int wn   = warp & 1;    // 0..1 -> 32 K-blocks (4 tiles of 8)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    constexpr int STRIDE = 32 * VECS;
    constexpr int SH_LD  = STRIDE + 4; // 16B aligned + odd 16B stride -> zero bank conflicts!
    __shared__ int32_t sh_Q[64][SH_LD];
    __shared__ int32_t sh_K[64][SH_LD];
    __shared__ float   sh_Qsc[64];
    __shared__ float   sh_Ksc[64];

    // Vectorized int4 load of Q[64, STRIDE] and K[64, STRIDE]
    constexpr int VEC4_PER_ROW = STRIDE >> 2; // 8 (D=128) or 16 (D=256)
    constexpr int TOT_VEC4 = 64 * VEC4_PER_ROW;
    const int q_rows_valid = min(64, (T - tok_base) * 4);
    const int k_rows_valid = min(64, nb_eff - blk_base);

    for (int idx = tid; idx < TOT_VEC4; idx += 256) {
        const int r = idx / VEC4_PER_ROW;
        const int c = (idx % VEC4_PER_ROW) * 4;
        if (r < q_rows_valid) {
            *reinterpret_cast<int4*>(&sh_Q[r][c]) =
                *reinterpret_cast<const int4*>(Q_i8 + static_cast<size_t>(tok_base * 4 + r) * STRIDE + c);
        } else {
            *reinterpret_cast<int4*>(&sh_Q[r][c]) = make_int4(0, 0, 0, 0);
        }
        if (r < k_rows_valid) {
            *reinterpret_cast<int4*>(&sh_K[r][c]) =
                *reinterpret_cast<const int4*>(K_i8 + static_cast<size_t>(blk_base + r) * STRIDE + c);
        } else {
            *reinterpret_cast<int4*>(&sh_K[r][c]) = make_int4(0, 0, 0, 0);
        }
    }
    if (tid < 64) {
        sh_Qsc[tid] = (tid < q_rows_valid) ? Q_sc[static_cast<size_t>(tok_base) * 4 + tid] : 0.0f;
    } else if (tid < 128) {
        const int ki = tid - 64;
        sh_Ksc[ki] = (ki < k_rows_valid) ? K_sc[blk_base + ki] : 0.0f;
    }
    __syncthreads();

    int acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0;

    const int qr0 = wt * 16 + g;
    const int qr1 = qr0 + 8;
    #pragma unroll
    for (int ks = 0; ks < STRIDE; ks += 8) {
        const uint32_t a0 = static_cast<uint32_t>(sh_Q[qr0][ks + t]);
        const uint32_t a1 = static_cast<uint32_t>(sh_Q[qr1][ks + t]);
        const uint32_t a2 = static_cast<uint32_t>(sh_Q[qr0][ks + 4 + t]);
        const uint32_t a3 = static_cast<uint32_t>(sh_Q[qr1][ks + 4 + t]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int kr = wn * 32 + ni * 8 + g;
            const uint32_t b0 = static_cast<uint32_t>(sh_K[kr][ks + t]);
            const uint32_t b1 = static_cast<uint32_t>(sh_K[kr][ks + 4 + t]);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+r"(acc[ni][0]), "+r"(acc[ni][1]), "+r"(acc[ni][2]), "+r"(acc[ni][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }

    const float qs0 = sh_Qsc[qr0];
    const float qs1 = sh_Qsc[qr1];
    auto sum4_exact = [](float v) {
        float h1 = __shfl_down_sync(0xffffffffu, v, 4);
        float h2 = __shfl_down_sync(0xffffffffu, v, 8);
        float h3 = __shfl_down_sync(0xffffffffu, v, 12);
        return ((v + h1) + h2) + h3;
    };

    const int tok0 = tok_base + wt * 4 + (g >> 2);
    const int tok1 = tok0 + 2;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int lb0 = wn * 32 + ni * 8 + t * 2;
        const int lb1 = lb0 + 1;
        const float ks0 = sh_Ksc[lb0];
        const float ks1 = sh_Ksc[lb1];

        const float s00 = sum4_exact(fmaxf(static_cast<float>(acc[ni][0]) * qs0 * ks0, 0.0f));
        const float s01 = sum4_exact(fmaxf(static_cast<float>(acc[ni][1]) * qs0 * ks1, 0.0f));
        const float s10 = sum4_exact(fmaxf(static_cast<float>(acc[ni][2]) * qs1 * ks0, 0.0f));
        const float s11 = sum4_exact(fmaxf(static_cast<float>(acc[ni][3]) * qs1 * ks1, 0.0f));

        if ((g & 3) == 0) {
            const int gb0 = blk_base + lb0;
            const int gb1 = blk_base + lb1;
            if (tok0 < T) {
                if (gb0 < nb_eff) S[static_cast<size_t>(tok0) * NB + gb0] = s00;
                if (gb1 < nb_eff) S[static_cast<size_t>(tok0) * NB + gb1] = s01;
            }
            if (tok1 < T) {
                if (gb0 < nb_eff) S[static_cast<size_t>(tok1) * NB + gb0] = s10;
                if (gb1 < nb_eff) S[static_cast<size_t>(tok1) * NB + gb1] = s11;
            }
        }
    }
}

// Wide-T Prefill v2 INT8 IMMA Tensor-Core Indexer Scorer (BM=32 tokens [128 Q-rows] x BN=128 K-blocks, 0-ULP bit-exact!)
// 4x fewer CTAs, 2x less Q & K bandwidth, float2 coalesced score stores, and XOR-swizzled 0-bank-conflict SMEM!
template <int VECS = 1>
__global__ void qsa_rows_int8_tc_prefill_v2_kernel(
    const int32_t* __restrict__ Q_i8, // [T, 4, 32 * VECS]
    const float* __restrict__ Q_sc,   // [T, 4]
    const int32_t* __restrict__ K_i8, // [NB, 32 * VECS]
    const float* __restrict__ K_sc,   // [NB]
    float* __restrict__ S,            // [T, NB]
    int T, int NB,
    const int32_t* __restrict__ d_pos_last = nullptr
) {
    const int nb_eff = (d_pos_last != nullptr) ? min(NB, (*d_pos_last >> 2) + 1) : NB;
    const int blk_base = blockIdx.x * 128;
    const int tok_base = blockIdx.y * 32;
    if (blk_base >= nb_eff || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (4 M-warps x 2 N-warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 1;   // 0..3 -> 8 tokens (32 Q-rows = 2 M=16 halves)
    const int wn   = warp & 1;    // 0..1 -> 64 K-blocks (8 N=8 tiles)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    constexpr int STRIDE = 32 * VECS;
    constexpr int VEC4_PER_ROW = STRIDE >> 2; // 8 (D=128) or 16 (D=256)
    // 32.77 KB + 1 KB scales = 33.8 KB (fits 2 CTAs/SM with zero padding & XOR-swizzled 0 bank conflicts!)
    __shared__ alignas(16) int32_t sh_Q[128][STRIDE];
    __shared__ alignas(16) int32_t sh_K[128][STRIDE];
    __shared__ float               sh_Qsc[128];
    __shared__ float               sh_Ksc[128];

    const int q_rows_valid = min(128, (T - tok_base) * 4);
    const int k_rows_valid = min(128, nb_eff - blk_base);

    // Vectorized cp.async.cg load of Q[128, STRIDE] and K[128, STRIDE] with XOR swizzle on 16B chunks!
    constexpr int TOT_VEC4 = 128 * VEC4_PER_ROW;
    for (int idx = tid; idx < TOT_VEC4; idx += 256) {
        const int r  = idx / VEC4_PER_ROW;
        const int c4 = idx % VEC4_PER_ROW;
        const int c4_sw = c4 ^ (r & 7);
        const uint32_t sq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Q[r][c4_sw * 4]));
        const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c4_sw * 4]));
        const int qb = (r < q_rows_valid) ? 16 : 0;
        const int kb = (r < k_rows_valid) ? 16 : 0;
        const int rq = (r < q_rows_valid) ? r : 0;
        const int rk = (r < k_rows_valid) ? r : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sq), "l"(Q_i8 + static_cast<size_t>(tok_base * 4 + rq) * STRIDE + c4 * 4), "r"(qb));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sk), "l"(K_i8 + static_cast<size_t>(blk_base + rk) * STRIDE + c4 * 4), "r"(kb));
    }
    asm volatile("cp.async.commit_group;\n");
    if (tid < 128) {
        sh_Qsc[tid] = (tid < q_rows_valid) ? Q_sc[static_cast<size_t>(tok_base) * 4 + tid] : 0.0f;
    } else {
        const int ki = tid - 128;
        sh_Ksc[ki] = (ki < k_rows_valid) ? K_sc[blk_base + ki] : 0.0f;
    }
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    auto sum4_exact = [](float v) {
        float h1 = __shfl_down_sync(0xffffffffu, v, 4);
        float h2 = __shfl_down_sync(0xffffffffu, v, 8);
        float h3 = __shfl_down_sync(0xffffffffu, v, 12);
        return ((v + h1) + h2) + h3;
    };

    const int g_sw = g & 7;
    // Process 2 M-halves (4 tokens each -> 8 tokens/warp) sequentially to keep regs <= 48!
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        int acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0;

        const int qr0 = wt * 32 + mh * 16 + g;
        const int qr1 = qr0 + 8;
        #pragma unroll
        for (int ks = 0; ks < STRIDE; ks += 8) {
            const int c4_0 = (ks >> 2) ^ g_sw;
            const int c4_1 = ((ks + 4) >> 2) ^ g_sw;
            const uint32_t a0 = static_cast<uint32_t>(sh_Q[qr0][c4_0 * 4 + t]);
            const uint32_t a1 = static_cast<uint32_t>(sh_Q[qr1][c4_0 * 4 + t]);
            const uint32_t a2 = static_cast<uint32_t>(sh_Q[qr0][c4_1 * 4 + t]);
            const uint32_t a3 = static_cast<uint32_t>(sh_Q[qr1][c4_1 * 4 + t]);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int kr = wn * 64 + ni * 8 + g;
                const uint32_t b0 = static_cast<uint32_t>(sh_K[kr][c4_0 * 4 + t]);
                const uint32_t b1 = static_cast<uint32_t>(sh_K[kr][c4_1 * 4 + t]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(acc[ni][0]), "+r"(acc[ni][1]), "+r"(acc[ni][2]), "+r"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        const float qs0 = sh_Qsc[qr0];
        const float qs1 = sh_Qsc[qr1];
        const int tok0 = tok_base + wt * 8 + mh * 4 + (g >> 2);
        const int tok1 = tok0 + 2;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int lb0 = wn * 64 + ni * 8 + t * 2;
            const int lb1 = lb0 + 1;
            const float ks0 = sh_Ksc[lb0];
            const float ks1 = sh_Ksc[lb1];

            const float s00 = sum4_exact(fmaxf(static_cast<float>(acc[ni][0]) * qs0 * ks0, 0.0f));
            const float s01 = sum4_exact(fmaxf(static_cast<float>(acc[ni][1]) * qs0 * ks1, 0.0f));
            const float s10 = sum4_exact(fmaxf(static_cast<float>(acc[ni][2]) * qs1 * ks0, 0.0f));
            const float s11 = sum4_exact(fmaxf(static_cast<float>(acc[ni][3]) * qs1 * ks1, 0.0f));

            if ((g & 3) == 0) {
                const int gb0 = blk_base + lb0;
                const int gb1 = blk_base + lb1;
                if (tok0 < T) {
                    if (gb1 < nb_eff && ((gb0 & 1) == 0)) {
                        *reinterpret_cast<float2*>(&S[static_cast<size_t>(tok0) * NB + gb0]) = make_float2(s00, s01);
                    } else {
                        if (gb0 < nb_eff) S[static_cast<size_t>(tok0) * NB + gb0] = s00;
                        if (gb1 < nb_eff) S[static_cast<size_t>(tok0) * NB + gb1] = s01;
                    }
                }
                if (tok1 < T) {
                    if (gb1 < nb_eff && ((gb0 & 1) == 0)) {
                        *reinterpret_cast<float2*>(&S[static_cast<size_t>(tok1) * NB + gb0]) = make_float2(s10, s11);
                    } else {
                        if (gb0 < nb_eff) S[static_cast<size_t>(tok1) * NB + gb0] = s10;
                        if (gb1 < nb_eff) S[static_cast<size_t>(tok1) * NB + gb1] = s11;
                    }
                }
            }
        }
    }
}

// Auto-tiling dispatcher (T>=32 & NB>=128 uses v2 BM=32xBN=128 cp.async IMMA; T>=16 uses BM=16xBN=64; T<16 keeps DP4A!)
inline void launch_qsa_rows_int8(
    const int32_t* Q_i8, const float* Q_sc,
    const int32_t* K_i8, const float* K_sc,
    float* S, int T, int NB, int idx_head_dim = 128, int num_sms = 170, cudaStream_t stream = nullptr,
    const int32_t* d_pos_last = nullptr, bool canonical = false
) {
    if (!canonical && optc_use_qsa_k8v8_x2() && T >= 1 && T <= 16 && idx_head_dim == 128) {
        if (launch_qsa_rows_int8_dec_x2<false>(Q_i8, Q_sc, K_i8, K_sc, S, T, NB, idx_head_dim, num_sms, stream, d_pos_last)) {
            return;
        }
    }
    if (!canonical && T >= 32 && NB >= 128 && idx_head_dim == 128) {
        dim3 grid((NB + 127) / 128, (T + 31) / 32);
        qsa_rows_int8_tc_prefill_v2_kernel<1><<<grid, 256, 0, stream>>>(Q_i8, Q_sc, K_i8, K_sc, S, T, NB, d_pos_last);
        return;
    }
    if (!canonical && T >= 16) {
        dim3 grid((NB + 63) / 64, (T + 15) / 16);
        if (idx_head_dim == 128) {
            qsa_rows_int8_tc_prefill_kernel<1><<<grid, 256, 0, stream>>>(Q_i8, Q_sc, K_i8, K_sc, S, T, NB, d_pos_last);
        } else {
            qsa_rows_int8_tc_prefill_kernel<2><<<grid, 256, 0, stream>>>(Q_i8, Q_sc, K_i8, K_sc, S, T, NB, d_pos_last);
        }
        return;
    }
    const int grid = num_sms * 4;
    const int stride_q = (idx_head_dim >> 2) * 4;
    int offset = 0;
    while (offset < T) {
        int chunk = (T - offset >= 4) ? 4 : (T - offset);
        const int32_t* q_ptr = Q_i8 + static_cast<size_t>(offset) * stride_q;
        const float* qs_ptr = Q_sc + static_cast<size_t>(offset) * 4;
        float* s_ptr = S + static_cast<size_t>(offset) * NB;
        if (idx_head_dim == 128) {
            if (chunk == 4) qsa_rows_int8_kernel<4, 1><<<grid, 256, 0, stream>>>(q_ptr, qs_ptr, K_i8, K_sc, s_ptr, NB, d_pos_last);
            else if (chunk == 3) qsa_rows_int8_kernel<3, 1><<<grid, 256, 0, stream>>>(q_ptr, qs_ptr, K_i8, K_sc, s_ptr, NB, d_pos_last);
            else if (chunk == 2) qsa_rows_int8_kernel<2, 1><<<grid, 256, 0, stream>>>(q_ptr, qs_ptr, K_i8, K_sc, s_ptr, NB, d_pos_last);
            else qsa_rows_int8_kernel<1, 1><<<grid, 256, 0, stream>>>(q_ptr, qs_ptr, K_i8, K_sc, s_ptr, NB, d_pos_last);
        } else {
            if (chunk == 4) qsa_rows_int8_kernel<4, 2><<<grid, 256, 0, stream>>>(q_ptr, qs_ptr, K_i8, K_sc, s_ptr, NB, d_pos_last);
            else if (chunk == 3) qsa_rows_int8_kernel<3, 2><<<grid, 256, 0, stream>>>(q_ptr, qs_ptr, K_i8, K_sc, s_ptr, NB, d_pos_last);
            else if (chunk == 2) qsa_rows_int8_kernel<2, 2><<<grid, 256, 0, stream>>>(q_ptr, qs_ptr, K_i8, K_sc, s_ptr, NB, d_pos_last);
            else qsa_rows_int8_kernel<1, 2><<<grid, 256, 0, stream>>>(q_ptr, qs_ptr, K_i8, K_sc, s_ptr, NB, d_pos_last);
        }
        offset += chunk;
    }
}

// ============================================================================
// WT-3C3: FP16-Output Wide-T Prefill v2 INT8 IMMA Tensor-Core Indexer Scorer
// - Cuts dIdxScores HBM traffic 2x (2.68 GB -> 1.34 GB across 10L @ 64K)!
// - Warp-shuffle coalesced 128B (32 x half2) full cache-line stores (zero partial-sector RMW!)
// - Clamps finite scores to [0, 65504.0f] so IEEE FP16 order-preserving u16 radix TopK has 0 Inf ties!
// ============================================================================
template <int VECS = 1>
__global__ void __launch_bounds__(256, (VECS == 1) ? 3 : 1) qsa_rows_int8_tc_prefill_v2_fp16_kernel(
    const int32_t* __restrict__ Q_i8, // [T, 4, 32 * VECS]
    const float* __restrict__ Q_sc,   // [T, 4]
    const int32_t* __restrict__ K_i8, // [NB, 32 * VECS]
    const float* __restrict__ K_sc,   // [NB]
    __half* __restrict__ S,           // [T, NB] FP16
    int T, int NB,
    const int32_t* __restrict__ d_pos_last = nullptr
) {
    const int nb_eff = (d_pos_last != nullptr) ? min(NB, (*d_pos_last >> 2) + 1) : NB;
    const int blk_base = blockIdx.x * 128;
    const int tok_base = blockIdx.y * 32;
    if (blk_base >= nb_eff || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (4 M-warps x 2 N-warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 1;   // 0..3 -> 8 tokens (32 Q-rows = 2 M=16 halves)
    const int wn   = warp & 1;    // 0..1 -> 64 K-blocks (8 N=8 tiles)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    constexpr int STRIDE = 32 * VECS;
    constexpr int VEC4_PER_ROW = STRIDE >> 2; // 8 (D=128) or 16 (D=256)
    __shared__ alignas(16) int32_t sh_Q[128][STRIDE];
    __shared__ alignas(16) int32_t sh_K[128][STRIDE];
    __shared__ float               sh_Qsc[128];
    __shared__ float               sh_Ksc[128];

    const int q_rows_valid = min(128, (T - tok_base) * 4);
    const int k_rows_valid = min(128, nb_eff - blk_base);

    constexpr int TOT_VEC4 = 128 * VEC4_PER_ROW;
    for (int idx = tid; idx < TOT_VEC4; idx += 256) {
        const int r  = idx / VEC4_PER_ROW;
        const int c4 = idx % VEC4_PER_ROW;
        const int c4_sw = c4 ^ (r & 7);
        const uint32_t sq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Q[r][c4_sw * 4]));
        const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c4_sw * 4]));
        const int qb = (r < q_rows_valid) ? 16 : 0;
        const int kb = (r < k_rows_valid) ? 16 : 0;
        const int rq = (r < q_rows_valid) ? r : 0;
        const int rk = (r < k_rows_valid) ? r : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sq), "l"(Q_i8 + static_cast<size_t>(tok_base * 4 + rq) * STRIDE + c4 * 4), "r"(qb));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sk), "l"(K_i8 + static_cast<size_t>(blk_base + rk) * STRIDE + c4 * 4), "r"(kb));
    }
    asm volatile("cp.async.commit_group;\n");
    if (tid < 128) {
        sh_Qsc[tid] = (tid < q_rows_valid) ? Q_sc[static_cast<size_t>(tok_base) * 4 + tid] : 0.0f;
    } else {
        const int ki = tid - 128;
        sh_Ksc[ki] = (ki < k_rows_valid) ? K_sc[blk_base + ki] : 0.0f;
    }
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    auto sum4_exact = [](float v) {
        float h1 = __shfl_down_sync(0xffffffffu, v, 4);
        float h2 = __shfl_down_sync(0xffffffffu, v, 8);
        float h3 = __shfl_down_sync(0xffffffffu, v, 12);
        return ((v + h1) + h2) + h3;
    };

    auto store_tok_64_fp16 = [&](int tok, uint32_t packed_h2) {
        if (tok >= T) return;
        const int gb0 = blk_base + wn * 64 + lane * 2;
        if (gb0 + 1 < nb_eff && (((static_cast<size_t>(tok) * NB + gb0) & 1u) == 0u)) {
            *reinterpret_cast<uint32_t*>(&S[static_cast<size_t>(tok) * NB + gb0]) = packed_h2;
        } else {
            const __half2 h2 = *reinterpret_cast<const __half2*>(&packed_h2);
            if (gb0 < nb_eff)     S[static_cast<size_t>(tok) * NB + gb0]     = __low2half(h2);
            if (gb0 + 1 < nb_eff) S[static_cast<size_t>(tok) * NB + gb0 + 1] = __high2half(h2);
        }
    };

    const int g_sw = g & 7;
    #pragma unroll 1
    for (int mh = 0; mh < 2; ++mh) {
        int acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0;

        const int qr0 = wt * 32 + mh * 16 + g;
        const int qr1 = qr0 + 8;
        #pragma unroll
        for (int ks = 0; ks < STRIDE; ks += 8) {
            const int c4_0 = (ks >> 2) ^ g_sw;
            const int c4_1 = ((ks + 4) >> 2) ^ g_sw;
            const uint32_t a0 = static_cast<uint32_t>(sh_Q[qr0][c4_0 * 4 + t]);
            const uint32_t a1 = static_cast<uint32_t>(sh_Q[qr1][c4_0 * 4 + t]);
            const uint32_t a2 = static_cast<uint32_t>(sh_Q[qr0][c4_1 * 4 + t]);
            const uint32_t a3 = static_cast<uint32_t>(sh_Q[qr1][c4_1 * 4 + t]);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int kr = wn * 64 + ni * 8 + g;
                const uint32_t b0 = static_cast<uint32_t>(sh_K[kr][c4_0 * 4 + t]);
                const uint32_t b1 = static_cast<uint32_t>(sh_K[kr][c4_1 * 4 + t]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(acc[ni][0]), "+r"(acc[ni][1]), "+r"(acc[ni][2]), "+r"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        const float qs0 = sh_Qsc[qr0];
        const float qs1 = sh_Qsc[qr1];
        const int tok_a = tok_base + wt * 8 + mh * 4;

        // First half (tok_a + 0, tok_a + 1): compute & warp-shuffle to 128B coalesced store (lowers peak regs!)
        {
            uint32_t out_a = 0u, out_b = 0u;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int lb0 = wn * 64 + ni * 8 + t * 2;
                const float ks0 = sh_Ksc[lb0];
                const float ks1 = sh_Ksc[lb0 + 1];
                const float s00 = fminf(sum4_exact(fmaxf(static_cast<float>(acc[ni][0]) * qs0 * ks0, 0.0f)), 65504.0f);
                const float s01 = fminf(sum4_exact(fmaxf(static_cast<float>(acc[ni][1]) * qs0 * ks1, 0.0f)), 65504.0f);
                const __half2 p0 = __floats2half2_rn(s00, s01);
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&p0);
                const uint32_t va = __shfl_sync(0xffffffffu, u0, t);
                const uint32_t vb = __shfl_sync(0xffffffffu, u0, 16 + t);
                if (g == ni) { out_a = va; out_b = vb; }
            }
            store_tok_64_fp16(tok_a + 0, out_a);
            store_tok_64_fp16(tok_a + 1, out_b);
        }
        // Second half (tok_a + 2, tok_a + 3)
        {
            uint32_t out_c = 0u, out_d = 0u;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int lb0 = wn * 64 + ni * 8 + t * 2;
                const float ks0 = sh_Ksc[lb0];
                const float ks1 = sh_Ksc[lb0 + 1];
                const float s10 = fminf(sum4_exact(fmaxf(static_cast<float>(acc[ni][2]) * qs1 * ks0, 0.0f)), 65504.0f);
                const float s11 = fminf(sum4_exact(fmaxf(static_cast<float>(acc[ni][3]) * qs1 * ks1, 0.0f)), 65504.0f);
                const __half2 p1 = __floats2half2_rn(s10, s11);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&p1);
                const uint32_t vc = __shfl_sync(0xffffffffu, u1, t);
                const uint32_t vd = __shfl_sync(0xffffffffu, u1, 16 + t);
                if (g == ni) { out_c = vc; out_d = vd; }
            }
            store_tok_64_fp16(tok_a + 2, out_c);
            store_tok_64_fp16(tok_a + 3, out_d);
        }
    }
}

inline void launch_qsa_rows_int8_fp16(
    const int32_t* Q_i8, const float* Q_sc,
    const int32_t* K_i8, const float* K_sc,
    __half* S, int T, int NB, int idx_head_dim = 128, cudaStream_t stream = nullptr,
    const int32_t* d_pos_last = nullptr
) {
    if (T <= 0 || NB <= 0) return;
    if (optc_use_qsa_k8v8_x2() && T <= 16 && idx_head_dim == 128) {
        if (launch_qsa_rows_int8_dec_x2<true>(Q_i8, Q_sc, K_i8, K_sc, S, T, NB, idx_head_dim, 170, stream, d_pos_last)) {
            return;
        }
    }
    dim3 grid((NB + 127) / 128, (T + 31) / 32);
    if (idx_head_dim == 128) {
        qsa_rows_int8_tc_prefill_v2_fp16_kernel<1><<<grid, 256, 0, stream>>>(Q_i8, Q_sc, K_i8, K_sc, S, T, NB, d_pos_last);
    } else {
        qsa_rows_int8_tc_prefill_v2_fp16_kernel<2><<<grid, 256, 0, stream>>>(Q_i8, Q_sc, K_i8, K_sc, S, T, NB, d_pos_last);
    }
}

// ============================================================================
// WT-5A3: Shared-Group Query Pooling (`qsa_pool_idx_q_kernel`)
// Pools G consecutive prefill tokens (G=2 or G=4) per indexer head h=0..3
// into [T_grp, 4, D/4] packed int8x4 + [T_grp, 4] FP32 scale, where
// T_grp = (T + G - 1) / G, and optionally outputs causal group min-pos
// `pos_grp[g] = min_{u in 0..cnt-1} pos_ids[g*G + u]` (zero future-block leakage!).
//   POOL_MODE = 0: mean pooling
//   POOL_MODE = 1: signed-preserving max-abs pooling
// Pure warp-shuffle implementation (1 warp per (g, h) row, 0 SMEM, 0 spills!).
// ============================================================================
template <int G, int POOL_MODE, int VECS = 1>
__global__ void qsa_pool_idx_q_kernel(
    const int32_t* __restrict__ Q_i8,     // [T, 4, 32 * VECS]
    const float* __restrict__ Q_sc,       // [T, 4]
    const int32_t* __restrict__ pos_ids,  // [T] (optional; may be nullptr)
    int32_t* __restrict__ Q_i8_grp,       // [T_grp, 4, 32 * VECS]
    float* __restrict__ Q_sc_grp,         // [T_grp, 4]
    int32_t* __restrict__ pos_grp,        // [T_grp] (optional; may be nullptr)
    int T
) {
    static_assert(G >= 1 && G <= 8, "G must be in 1..8");
    static_assert(POOL_MODE == 0 || POOL_MODE == 1, "POOL_MODE must be 0 (mean) or 1 (max_abs_signed)");
    constexpr int STRIDE = 32 * VECS;

    const int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane        = threadIdx.x & 31;
    const int g           = warp_global >> 2; // group index
    const int h           = warp_global & 3;  // indexer Q head 0..3
    const int t0          = g * G;
    if (t0 >= T) return;

    const int cnt = min(G, T - t0);

    // Emit causal minimum position for the group once per group (h == 0, lane == 0)
    if (pos_grp != nullptr && pos_ids != nullptr && h == 0 && lane == 0) {
        int32_t pmin = pos_ids[t0];
        #pragma unroll
        for (int u = 1; u < G; ++u) {
            if (u < cnt) pmin = min(pmin, pos_ids[t0 + u]);
        }
        pos_grp[g] = pmin;
    }

    float val[VECS][4];
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        val[v][0] = 0.0f; val[v][1] = 0.0f; val[v][2] = 0.0f; val[v][3] = 0.0f;
    }

    if constexpr (POOL_MODE == 0) {
        // Mean pooling over cnt tokens in group g
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            if (u < cnt) {
                const size_t row = static_cast<size_t>(t0 + u) * 4 + h;
                const float qsc  = Q_sc[row];
                const int32_t* qptr = Q_i8 + row * STRIDE + lane;
                #pragma unroll
                for (int v = 0; v < VECS; ++v) {
                    const uint32_t w = static_cast<uint32_t>(qptr[v * 32]);
                    val[v][0] = fmaf(static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(w & 0xFFu))), qsc, val[v][0]);
                    val[v][1] = fmaf(static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>((w >> 8) & 0xFFu))), qsc, val[v][1]);
                    val[v][2] = fmaf(static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>((w >> 16) & 0xFFu))), qsc, val[v][2]);
                    val[v][3] = fmaf(static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>((w >> 24) & 0xFFu))), qsc, val[v][3]);
                }
            }
        }
        const float inv_cnt = 1.0f / static_cast<float>(cnt);
        #pragma unroll
        for (int v = 0; v < VECS; ++v) {
            val[v][0] *= inv_cnt;
            val[v][1] *= inv_cnt;
            val[v][2] *= inv_cnt;
            val[v][3] *= inv_cnt;
        }
    } else {
        // Signed-preserving max-abs pooling over cnt tokens in group g
        float best_abs[VECS][4];
        #pragma unroll
        for (int v = 0; v < VECS; ++v) {
            best_abs[v][0] = -1.0f; best_abs[v][1] = -1.0f;
            best_abs[v][2] = -1.0f; best_abs[v][3] = -1.0f;
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            if (u < cnt) {
                const size_t row = static_cast<size_t>(t0 + u) * 4 + h;
                const float qsc  = Q_sc[row];
                const int32_t* qptr = Q_i8 + row * STRIDE + lane;
                #pragma unroll
                for (int v = 0; v < VECS; ++v) {
                    const uint32_t w = static_cast<uint32_t>(qptr[v * 32]);
                    const float e0 = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(w & 0xFFu))) * qsc;
                    const float e1 = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>((w >> 8) & 0xFFu))) * qsc;
                    const float e2 = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>((w >> 16) & 0xFFu))) * qsc;
                    const float e3 = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>((w >> 24) & 0xFFu))) * qsc;
                    const float a0 = fabsf(e0), a1 = fabsf(e1), a2 = fabsf(e2), a3 = fabsf(e3);
                    if (a0 > best_abs[v][0]) { best_abs[v][0] = a0; val[v][0] = e0; }
                    if (a1 > best_abs[v][1]) { best_abs[v][1] = a1; val[v][1] = e1; }
                    if (a2 > best_abs[v][2]) { best_abs[v][2] = a2; val[v][2] = e2; }
                    if (a3 > best_abs[v][3]) { best_abs[v][3] = a3; val[v][3] = e3; }
                }
            }
        }
    }

    float amax = 0.0f;
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(val[v][0]), fabsf(val[v][1])),
                                 fmaxf(fabsf(val[v][2]), fabsf(val[v][3]))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }

    const float sc     = fmaxf(amax / 127.0f, 1e-8f);
    const float inv_sc = 1.0f / sc;
    const size_t out_row = static_cast<size_t>(g) * 4 + h;
    if (lane == 0) Q_sc_grp[out_row] = sc;

    int32_t* out_ptr = Q_i8_grp + out_row * STRIDE + lane;
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        int32_t packed = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int q = __float2int_rn(fminf(fmaxf(val[v][c] * inv_sc, -127.0f), 127.0f));
            packed |= (q & 0xFF) << (c * 8);
        }
        out_ptr[v * 32] = packed;
    }
}

template <int G>
inline void launch_qsa_pool_idx_q(
    const int32_t* Q_i8,
    const float*   Q_sc,
    const int32_t* pos_ids,
    int32_t*       Q_i8_grp,
    float*         Q_sc_grp,
    int32_t*       pos_grp,
    int T,
    int pool_mode = 0, // 0 = mean, 1 = max_abs_signed
    int idx_head_dim = 128,
    cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    const int T_grp = (T + G - 1) / G;
    const int n_warps = T_grp * 4;
    const int grid = (n_warps + 7) / 8; // 8 warps (256 threads) = 2 groups per CTA
    if (idx_head_dim == 128) {
        if (pool_mode == 0) {
            qsa_pool_idx_q_kernel<G, 0, 1><<<grid, 256, 0, stream>>>(Q_i8, Q_sc, pos_ids, Q_i8_grp, Q_sc_grp, pos_grp, T);
        } else {
            qsa_pool_idx_q_kernel<G, 1, 1><<<grid, 256, 0, stream>>>(Q_i8, Q_sc, pos_ids, Q_i8_grp, Q_sc_grp, pos_grp, T);
        }
    } else {
        if (pool_mode == 0) {
            qsa_pool_idx_q_kernel<G, 0, 2><<<grid, 256, 0, stream>>>(Q_i8, Q_sc, pos_ids, Q_i8_grp, Q_sc_grp, pos_grp, T);
        } else {
            qsa_pool_idx_q_kernel<G, 1, 2><<<grid, 256, 0, stream>>>(Q_i8, Q_sc, pos_ids, Q_i8_grp, Q_sc_grp, pos_grp, T);
        }
    }
}

// ============================================================================
// WT-5A3: FP16-Output Wide-T Prefill v3 INT8 IMMA Indexer Scorer (BM=64 x BN=128)
// - Lossless G=1 acceleration (and also accelerates G=2 / G=4 grouped scoring!):
// - Loads K[128, 32] ONCE per CTA and reuses across M_STEPS=4 x 16-token Q tiles (2x less K L2 traffic vs v2!)
// - Double-buffered sh_Q[2][64][32] with overlapped cp.async prefetch (hides Q load behind IMMA + epilogue!)
// - Static SMEM = 33.0 KB (33,792 B) -> fits 3 CTAs/SM on sm_120a (99.0 KB <= 100 KB), 0 spills!
// - Optimized epilogue: integer max(acc, 0), 2-shuffle tree 4-head sum, float2 Ksc load, factored post-sum * ks!
// ============================================================================
template <int M_STEPS = 4>
__global__ void __launch_bounds__(256, 3) qsa_rows_int8_tc_prefill_v3_fp16_kernel(
    const int32_t* __restrict__ Q_i8, // [T, 4, 32] (idx_head_dim == 128)
    const float* __restrict__ Q_sc,   // [T, 4]
    const int32_t* __restrict__ K_i8, // [NB, 32]
    const float* __restrict__ K_sc,   // [NB]
    __half* __restrict__ S,           // [T, NB] FP16
    int T, int NB,
    const int32_t* __restrict__ d_pos_last = nullptr
) {
    constexpr int BM_CTA = 16 * M_STEPS;
    const int nb_eff   = (d_pos_last != nullptr) ? min(NB, (*d_pos_last >> 2) + 1) : NB;
    const int blk_base = blockIdx.x * 128;
    const int tok_base = blockIdx.y * BM_CTA;
    if (blk_base >= nb_eff || tok_base >= T) return;

    const int tid  = threadIdx.x; // 256 threads = 8 warps (4 M-warps x 2 N-warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 1;   // 0..3 -> 4 tokens (16 Q-rows) per step
    const int wn   = warp & 1;    // 0..1 -> 64 K-blocks (8 N=8 tiles)
    const int g    = lane >> 2;   // 0..7
    const int t    = lane & 3;    // 0..3

    // 33,792 B total static SMEM -> 3 CTAs/SM (99.0 KB <= 100 KB on sm_120a!)
    __shared__ alignas(16) int32_t sh_K[128][32];
    __shared__ alignas(16) int32_t sh_Q[2][64][32];
    __shared__ alignas(16) float   sh_Ksc[128];
    __shared__ alignas(16) float   sh_Qsc[2][64];

    const int k_rows_valid = min(128, nb_eff - blk_base);

    // Load K[128, 32] ONCE (4 cp.async per thread)
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int idx   = tid + iter * 256;
        const int r     = idx >> 3; // 0..127
        const int c4    = idx & 7;  // 0..7
        const int c4_sw = c4 ^ (r & 7);
        const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c4_sw * 4]));
        const int kb = (r < k_rows_valid) ? 16 : 0;
        const int rk = (r < k_rows_valid) ? r : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sk), "l"(K_i8 + static_cast<size_t>(blk_base + rk) * 32 + c4 * 4), "r"(kb));
    }

    auto issue_q_tile = [&](int buf, int tok_step) {
        const int q_rows_valid = min(64, (T - tok_step) * 4);
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx   = tid + iter * 256;
            const int r     = idx >> 3; // 0..63
            const int c4    = idx & 7;  // 0..7
            const int c4_sw = c4 ^ (r & 7);
            const uint32_t sq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Q[buf][r][c4_sw * 4]));
            const int qb = (r < q_rows_valid) ? 16 : 0;
            const int rq = (r < q_rows_valid) ? r : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sq), "l"(Q_i8 + static_cast<size_t>(tok_step * 4 + rq) * 32 + c4 * 4), "r"(qb));
        }
        asm volatile("cp.async.commit_group;\n");
        if (tid < 64) {
            sh_Qsc[buf][tid] = (tid < q_rows_valid) ? Q_sc[static_cast<size_t>(tok_step) * 4 + tid] : 0.0f;
        }
    };

    // Issue initial Q[0] tile + load Ksc
    issue_q_tile(0, tok_base);
    if (tid >= 128) {
        const int ki = tid - 128;
        sh_Ksc[ki] = (ki < k_rows_valid) ? K_sc[blk_base + ki] : 0.0f;
    }
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    auto sum4_tree = [](float v) {
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        return v;
    };

    auto store_tok_64_fp16 = [&](int tok, uint32_t packed_h2) {
        if (tok >= T) return;
        const int gb0 = blk_base + wn * 64 + lane * 2;
        if (gb0 + 1 < nb_eff && (((static_cast<size_t>(tok) * NB + gb0) & 1u) == 0u)) {
            *reinterpret_cast<uint32_t*>(&S[static_cast<size_t>(tok) * NB + gb0]) = packed_h2;
        } else {
            const __half2 h2 = *reinterpret_cast<const __half2*>(&packed_h2);
            if (gb0 < nb_eff)     S[static_cast<size_t>(tok) * NB + gb0]     = __low2half(h2);
            if (gb0 + 1 < nb_eff) S[static_cast<size_t>(tok) * NB + gb0 + 1] = __high2half(h2);
        }
    };

    const int qr0 = wt * 16 + g;
    const int qr1 = qr0 + 8;

    #pragma unroll 1
    for (int step = 0; step < M_STEPS; ++step) {
        const int tok_step = tok_base + step * 16;
        if (tok_step >= T) break;
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int next_tok_step = tok_step + 16;
        const bool has_next = (step + 1 < M_STEPS) && (next_tok_step < T);

        if (has_next) {
            issue_q_tile(nxt, next_tok_step);
        }

        int acc[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0;

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            const int c4_0 = (ks >> 2) ^ g;
            const int c4_1 = ((ks + 4) >> 2) ^ g;
            const uint32_t a0 = static_cast<uint32_t>(sh_Q[cur][qr0][c4_0 * 4 + t]);
            const uint32_t a1 = static_cast<uint32_t>(sh_Q[cur][qr1][c4_0 * 4 + t]);
            const uint32_t a2 = static_cast<uint32_t>(sh_Q[cur][qr0][c4_1 * 4 + t]);
            const uint32_t a3 = static_cast<uint32_t>(sh_Q[cur][qr1][c4_1 * 4 + t]);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int kr = wn * 64 + ni * 8 + g;
                const uint32_t b0 = static_cast<uint32_t>(sh_K[kr][c4_0 * 4 + t]);
                const uint32_t b1 = static_cast<uint32_t>(sh_K[kr][c4_1 * 4 + t]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(acc[ni][0]), "+r"(acc[ni][1]), "+r"(acc[ni][2]), "+r"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        const float qs0 = sh_Qsc[cur][qr0];
        const float qs1 = sh_Qsc[cur][qr1];
        const int tok_a = tok_step + wt * 4;

        // Tokens tok_a + 0, tok_a + 1
        {
            uint32_t out_a = 0u, out_b = 0u;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int lb0 = wn * 64 + ni * 8 + t * 2;
                const float2 ks = *reinterpret_cast<const float2*>(&sh_Ksc[lb0]);
                const float v0  = sum4_tree(static_cast<float>(max(acc[ni][0], 0)) * qs0);
                const float v1  = sum4_tree(static_cast<float>(max(acc[ni][1], 0)) * qs0);
                const float s00 = fminf(v0 * ks.x, 65504.0f);
                const float s01 = fminf(v1 * ks.y, 65504.0f);
                const __half2 p0 = __floats2half2_rn(s00, s01);
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&p0);
                const uint32_t va = __shfl_sync(0xffffffffu, u0, t);
                const uint32_t vb = __shfl_sync(0xffffffffu, u0, 16 + t);
                if (g == ni) { out_a = va; out_b = vb; }
            }
            store_tok_64_fp16(tok_a + 0, out_a);
            store_tok_64_fp16(tok_a + 1, out_b);
        }
        // Tokens tok_a + 2, tok_a + 3
        {
            uint32_t out_c = 0u, out_d = 0u;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int lb0 = wn * 64 + ni * 8 + t * 2;
                const float2 ks = *reinterpret_cast<const float2*>(&sh_Ksc[lb0]);
                const float v2  = sum4_tree(static_cast<float>(max(acc[ni][2], 0)) * qs1);
                const float v3  = sum4_tree(static_cast<float>(max(acc[ni][3], 0)) * qs1);
                const float s10 = fminf(v2 * ks.x, 65504.0f);
                const float s11 = fminf(v3 * ks.y, 65504.0f);
                const __half2 p1 = __floats2half2_rn(s10, s11);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&p1);
                const uint32_t vc = __shfl_sync(0xffffffffu, u1, t);
                const uint32_t vd = __shfl_sync(0xffffffffu, u1, 16 + t);
                if (g == ni) { out_c = vc; out_d = vd; }
            }
            store_tok_64_fp16(tok_a + 2, out_c);
            store_tok_64_fp16(tok_a + 3, out_d);
        }

        if (has_next) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }
}

inline void launch_qsa_rows_int8_fp16_v3(
    const int32_t* Q_i8, const float* Q_sc,
    const int32_t* K_i8, const float* K_sc,
    __half* S, int T, int NB, int idx_head_dim = 128, cudaStream_t stream = nullptr,
    const int32_t* d_pos_last = nullptr
) {
    if (T <= 0 || NB <= 0) return;
    if (idx_head_dim == 128 && T >= 64) {
        dim3 grid((NB + 127) / 128, (T + 63) / 64);
        qsa_rows_int8_tc_prefill_v3_fp16_kernel<4><<<grid, 256, 0, stream>>>(Q_i8, Q_sc, K_i8, K_sc, S, T, NB, d_pos_last);
        return;
    }
    launch_qsa_rows_int8_fp16(Q_i8, Q_sc, K_i8, K_sc, S, T, NB, idx_head_dim, stream, d_pos_last);
}

// ============================================================================
// Wave Z2b: DEFECT-K_idx (arXiv:2612.22714) 2D RoPE-Pair VQ QSA Indexer
//   - Pre-RoPE 2D pair VQ with partial-IMRoPE (D_idx=128, N_ROT=64):
//       * RoPE pairs p=0..31:  dims (p, p + 32), rotated at block pos p0 = 4*b
//       * NoPE pairs p=32..63: dims (64 + 2*(p-32), 64 + 2*(p-32) + 1), zero trig!
//   - Per-block byte-aligned layout [8b | 4b | 2b | 1b] (blk_bytes multiple of 4, <= 64 B):
//       * Disjoint per-block ownership -> zero sub-byte torn-write races!
//       * O(1) single-block repack on partial speculative rejection & PrefixSnapshot!
//       * 64-block tile = 64 * blk_bytes = 256*k bytes -> 100% aligned LDG.256 streaming!
//   - Decode kernel (`qsa_rows_defect_dec_z2_kernel<MAX_T, IS_FP16>`):
//       * Persistent SMEM codebook (`sh_cb` loaded ONCE per CTA -> 7.7x less L2 traffic!)
//       * Unioned `sh_K[64][32]` + `sh_codes` -> <= 33 KB SMEM at 2.5 BPE (3 CTAs/SM!)
//       * Radix-8 zero-drift RoPE (`0.38 us` SFU @ 1M, <2 ULP at pos=1,048,576!)
//       * Exact dynamic per-block INT8 repack (2-shuffle amax, 0B K_sc in HBM, 0 outlier clipping!)
//       * Native sm_120a `m16n8k32.s32.s8.s8.s32` IMMA + coalesced stores, 0B spills!
// ============================================================================

#ifndef OPTC_DEFECT_KIDX_Z2_TOGGLE_DEFINED
#define OPTC_DEFECT_KIDX_Z2_TOGGLE_DEFINED
inline bool optc_defect_kidx_z2_env_explicit_off() noexcept {
    const char* v = std::getenv("OPTC_DEFECT_KIDX_Z2");
    if (!v || !*v) return false;
    return (v[0] == '0' && v[1] == '\0') ||
           (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}
inline bool& optc_defect_kidx_z2_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_DEFECT_KIDX_Z2");
        if (v && *v) {
            return !(v[0] == '0' && v[1] == '\0') &&
                   !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
        }
        // Default OFF unless a codebook path is provided via OPTC_DEFECT_KIDX_CODEBOOK or CLI
        const char* cb = std::getenv("OPTC_DEFECT_KIDX_CODEBOOK");
        return (cb != nullptr && *cb != '\0');
    }();
    return enabled;
}
inline bool optc_use_defect_kidx_z2() noexcept { return optc_defect_kidx_z2_state(); }
inline void optc_set_defect_kidx_z2(bool en) noexcept { optc_defect_kidx_z2_state() = en; }
#endif

struct DefectKidxLayerDesc {
    const __half2*  cb_enc_f16;       // [64 * 16 = 1024] unscaled FP16x2 centroids (16B-aligned; padded slots = 60000.0f)
    const __half2*  cb_rope_s_f16;    // [32 * 16 = 512] pre-scaled (c / layer_k_sc) FP16x2 RoPE centroids (16B-aligned)
    const uint16_t* cb_nope_i8x2;     // [32 * 16 = 512] pre-quantized int8x2 NoPE centroids (16B-aligned)
    uint32_t        blk_bytes;        // 32 exact (2.000 BPE, 32-block SoA stride = 1024 B = 256 uint32_t!)
    float           layer_k_sc;       // fixed per-layer INT8 dequant scale (max_v / 126.5f -> zero clamp!)
    float           rope_theta;       // 1e7f
};

struct DefectKidxRepackSlotDesc {
    const float*        k_raw;
    const float*        k_norm;
    uint8_t*            k_defect;
    DefectKidxLayerDesc desc;
};

// V5 32-block SoA Uniform-4b (`b <= 4`, `32 B/blk` = `2.000 BPE`) buffer size helper:
// Storage layout: `uint32_t K_defect[N_GRP32][8][32]`, where `grp32 = blk >> 5`, `sub32 = blk & 31`.
// Word `w in 0..7` packs 4 RoPE pairs (`4w..4w+3` in bits 0..15) + 4 NoPE pairs (`32+4w..32+4w+3` in bits 16..31).
// Every block `blk` owns its own independent 8 `uint32_t`s -> ZERO partial-group RMW!
inline size_t defect_kidx_buf_bytes(int max_idx_blocks) {
    const size_t n_grp32 = (static_cast<size_t>(max_idx_blocks) + 31u) / 32u;
    return n_grp32 * 256u * sizeof(uint32_t); // 1,024 B per 32 blocks = 32 B/blk
}

__device__ __forceinline__ uint32_t defect_ldcs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

// V5 Online Block-4 DEFECT Encoder (`b <= 4`, `32 B/blk` 32-block SoA):
//   - 1 CTA = 4 blocks (256 threads = 64 pairs x 4 threads/pair -> ONLY 4 centroid steps/thread!)
//   - Entire 1,024-centroid codebook (`4,096 B`) loads in 1 single `LDG.128` per thread!
//   - ZERO `Pass 2`, ZERO warp divergence, ZERO partial-group RMW, `~6.8 KB` SMEM -> `6 CTAs/SM`!
__global__ void __launch_bounds__(256, 4)
qsa_indexer_pack_defect_z2_kernel(
    const float* __restrict__ K_ring_raw,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ K_defect,
    DefectKidxLayerDesc desc,
    int T,
    float eps,
    int raw_ring_mask
) {
    const int pos_start = pos_ids[0];
    const int pos_end   = pos_ids[T - 1];
    const int blk_beg   = pos_start >> 2;
    const int blk_end   = pos_end >> 2;
    const int blk_base  = blk_beg + static_cast<int>(blockIdx.x) * 4;
    if (blk_base > blk_end) return;
    const int n_blks    = min(4, blk_end - blk_base + 1);

    __shared__ __align__(16) __half2 sh_cb[1024]; // 4,096 B (64 pairs x 16 centroids)
    __shared__ float   sh_v[4][128];              // 2,048 B
    __shared__ float   sh_kn[128];                // 512 B
    __shared__ uint8_t sh_codes[4][64];           // 256 B

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    // 1x LDG.128 per thread loads ALL 1,024 centroids (4,096 B exact)!
    if ((reinterpret_cast<uintptr_t>(desc.cb_enc_f16) & 15u) == 0u) {
        reinterpret_cast<uint4*>(sh_cb)[tid] = __ldg(reinterpret_cast<const uint4*>(desc.cb_enc_f16) + tid);
    } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) sh_cb[tid * 4 + u] = __ldg(desc.cb_enc_f16 + tid * 4 + u);
    }
    if (tid < 128) sh_kn[tid] = __ldg(k_norm_w + tid);
    __syncthreads();

    // Warps 0..3 compute pre-RoPE RMSNorm for blocks 0..n_blks-1 (0 barriers!)
    if (warp < n_blks) {
        const int blk = blk_base + warp;
        const int p0  = blk * 4;
        const int cnt = min(4, pos_end - p0 + 1);
        const float inv_cnt = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
        float mv[4];
        float ss = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            float acc = 0.0f;
            for (int i = 0; i < cnt; ++i) {
                acc += K_ring_raw[static_cast<size_t>((p0 + i) & raw_ring_mask) * 128 + d];
            }
            mv[u] = acc * inv_cnt;
            ss = fmaf(mv[u], mv[u], ss);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            sh_v[warp][d] = mv[u] * inv_rms * sh_kn[d];
        }
    }
    __syncthreads();

    // 64 pairs x 4 threads/pair -> ONLY 4 centroid checks/thread across 4 blocks (100% branch-free, convergent!)
    const int p      = tid >> 2;
    const int lane4  = tid & 3;
    const int cb_off = p * 16;
    const int dx_idx = (p < 32) ? p : (64 + 2 * (p - 32));
    const int dy_idx = (p < 32) ? (p + 32) : (64 + 2 * (p - 32) + 1);

    float kx[4], ky[4], bd[4];
    uint32_t bk[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        kx[b] = (b < n_blks) ? sh_v[b][dx_idx] : 0.0f;
        ky[b] = (b < n_blks) ? sh_v[b][dy_idx] : 0.0f;
        bd[b] = 3.402823466e+38f;
        bk[b] = 0u;
    }
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const uint32_t k = static_cast<uint32_t>(step * 4 + lane4);
        const float2 cv = __half22float2(sh_cb[cb_off + k]);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float dx = kx[b] - cv.x, dy = ky[b] - cv.y;
            const float d2 = fmaf(dx, dx, dy * dy);
            if (d2 < bd[b]) { bd[b] = d2; bk[b] = k; }
        }
    }
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float d_cur = bd[b]; uint32_t k_cur = bk[b];
        #pragma unroll
        for (int off = 2; off >= 1; off >>= 1) {
            const float od = __shfl_xor_sync(0xffffffffu, d_cur, off);
            const uint32_t ok = __shfl_xor_sync(0xffffffffu, k_cur, off);
            if (od < d_cur || (od == d_cur && ok < k_cur)) { d_cur = od; k_cur = ok; }
        }
        if (lane4 == 0 && b < n_blks) sh_codes[b][p] = static_cast<uint8_t>(k_cur & 15u);
    }
    __syncthreads();

    // 32 threads pack 4 blocks x 8 words -> direct 32-bit STG into 32-block SoA (ZERO RMW!)
    if (tid < 32) {
        const int b = tid >> 3;
        const int w = tid & 7;
        if (b < n_blks) {
            const uint32_t r0 = sh_codes[b][w * 4 + 0];
            const uint32_t r1 = sh_codes[b][w * 4 + 1];
            const uint32_t r2 = sh_codes[b][w * 4 + 2];
            const uint32_t r3 = sh_codes[b][w * 4 + 3];
            const uint32_t n0 = sh_codes[b][32 + w * 4 + 0];
            const uint32_t n1 = sh_codes[b][32 + w * 4 + 1];
            const uint32_t n2 = sh_codes[b][32 + w * 4 + 2];
            const uint32_t n3 = sh_codes[b][32 + w * 4 + 3];
            const uint32_t packed = r0 | (r1 << 4) | (r2 << 8) | (r3 << 12)
                                  | (n0 << 16) | (n1 << 20) | (n2 << 24) | (n3 << 28);
            const int blk = blk_base + b;
            uint32_t* dst = reinterpret_cast<uint32_t*>(K_defect) + static_cast<size_t>(blk >> 5) * 256u;
            dst[w * 32 + (blk & 31)] = packed;
        }
    }
}

// Wave Z3b: T<=16 Single-Block-Per-CTA Zero-Codebook-SMEM DEFECT Encoder (`576 B` SMEM vs `6.9 KB`, 0B spills!)
//   - 1 CTA = 1 touched block (256 threads = 64 pairs x 4 threads/pair -> 1x LDG.128 directly into registers!).
//   - Warp 0 computes exact pre-RoPE RMSNorm in parallel with all 8 warps prefetching their 4 register centroids.
//   - Bit-exact identical output to `qsa_indexer_pack_defect_z2_kernel` (0-ULP RMSNorm + deterministic tie-break).
inline bool optc_defect_pack_dec_z3() {
    static const bool v = []() {
        const char* e = std::getenv("OPTC_DEFECT_PACK_DEC_Z3");
        return (e == nullptr) ? true : (std::atoi(e) != 0);
    }();
    return v;
}

__global__ void __launch_bounds__(256, 6)
qsa_indexer_pack_defect_dec_z3_kernel(
    const float* __restrict__ K_ring_raw,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_ids,
    uint8_t* __restrict__ K_defect,
    DefectKidxLayerDesc desc,
    int T,
    float eps,
    int raw_ring_mask
) {
    const int pos_start = pos_ids[0];
    const int pos_end   = pos_ids[T - 1];
    const int blk       = (pos_start >> 2) + static_cast<int>(blockIdx.x);
    if (blk > (pos_end >> 2)) return;

    __shared__ float   sh_v[128];    // 512 B
    __shared__ uint8_t sh_codes[64]; // 64 B

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int p     = tid >> 2;
    const int lane4 = tid & 3;

    // All 256 threads issue 1x coalesced LDG.128 directly into registers (ZERO sh_cb SMEM!)
    __half2 cb_reg[4];
    if ((reinterpret_cast<uintptr_t>(desc.cb_enc_f16) & 15u) == 0u) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(desc.cb_enc_f16) + tid);
        *reinterpret_cast<uint4*>(cb_reg) = raw;
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) cb_reg[s] = __ldg(desc.cb_enc_f16 + tid * 4 + s);
    }

    // Warp 0 computes exact pre-RoPE RMSNorm concurrently with centroid LDG.128!
    if (warp == 0) {
        const int p0  = blk * 4;
        const int cnt = min(4, pos_end - p0 + 1);
        const float inv_cnt = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
        float mv[4];
        float ss = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            float acc = 0.0f;
            for (int i = 0; i < cnt; ++i) {
                acc += K_ring_raw[static_cast<size_t>((p0 + i) & raw_ring_mask) * 128 + d];
            }
            mv[u] = acc * inv_cnt;
            ss = fmaf(mv[u], mv[u], ss);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            sh_v[d] = mv[u] * inv_rms * __ldg(k_norm_w + d);
        }
    }
    __syncthreads();

    const int dx_idx = (p < 32) ? p : (64 + 2 * (p - 32));
    const int dy_idx = (p < 32) ? (p + 32) : (64 + 2 * (p - 32) + 1);
    const float kx = sh_v[dx_idx];
    const float ky = sh_v[dy_idx];

    float bd = 3.402823466e+38f;
    uint32_t bk = 0u;
    const uint32_t k_base = static_cast<uint32_t>(lane4 * 4);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t k = k_base + static_cast<uint32_t>(s);
        const float2 cv = __half22float2(cb_reg[s]);
        const float dx = kx - cv.x;
        const float dy = ky - cv.y;
        const float d2 = fmaf(dx, dx, dy * dy);
        if (d2 < bd || (d2 == bd && k < bk)) { bd = d2; bk = k; }
    }
    #pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
        const float od = __shfl_xor_sync(0xffffffffu, bd, off);
        const uint32_t ok = __shfl_xor_sync(0xffffffffu, bk, off);
        if (od < bd || (od == bd && ok < bk)) { bd = od; bk = ok; }
    }
    if (lane4 == 0) sh_codes[p] = static_cast<uint8_t>(bk & 15u);
    __syncthreads();

    if (tid < 8) {
        const int w = tid;
        const uint32_t r0 = sh_codes[w * 4 + 0];
        const uint32_t r1 = sh_codes[w * 4 + 1];
        const uint32_t r2 = sh_codes[w * 4 + 2];
        const uint32_t r3 = sh_codes[w * 4 + 3];
        const uint32_t n0 = sh_codes[32 + w * 4 + 0];
        const uint32_t n1 = sh_codes[32 + w * 4 + 1];
        const uint32_t n2 = sh_codes[32 + w * 4 + 2];
        const uint32_t n3 = sh_codes[32 + w * 4 + 3];
        const uint32_t packed = r0 | (r1 << 4) | (r2 << 8) | (r3 << 12)
                              | (n0 << 16) | (n1 << 20) | (n2 << 24) | (n3 << 28);
        uint32_t* dst = reinterpret_cast<uint32_t*>(K_defect) + static_cast<size_t>(blk >> 5) * 256u;
        dst[w * 32 + (blk & 31)] = packed;
    }
}

// V5 Batched Single-Block DEFECT Repack after partial speculative rejection (all QSA layers in 1 launch, ZERO RMW!)
__global__ void __launch_bounds__(256, 4)
qsa_indexer_repack_single_block_defect_batched_z2_kernel(
    const DefectKidxRepackSlotDesc* __restrict__ descs,
    int n_slots,
    int pos_end,
    float eps,
    int raw_ring_mask
) {
    const int si = blockIdx.x;
    if (si >= n_slots || pos_end < 0) return;
    const DefectKidxRepackSlotDesc slot = descs[si];
    const int blk = pos_end >> 2;
    const int p0  = blk * 4;
    const int cnt = min(4, pos_end - p0 + 1);
    if (cnt <= 0) return;

    __shared__ __align__(16) __half2 sh_cb[1024]; // 4,096 B
    __shared__ float   sh_v[128];                 // 512 B
    __shared__ float   sh_kn[128];                // 512 B
    __shared__ uint8_t sh_codes[64];              // 64 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if ((reinterpret_cast<uintptr_t>(slot.desc.cb_enc_f16) & 15u) == 0u) {
        reinterpret_cast<uint4*>(sh_cb)[tid] = __ldg(reinterpret_cast<const uint4*>(slot.desc.cb_enc_f16) + tid);
    } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) sh_cb[tid * 4 + u] = __ldg(slot.desc.cb_enc_f16 + tid * 4 + u);
    }
    if (tid < 128) sh_kn[tid] = __ldg(slot.k_norm + tid);
    __syncthreads();

    if (warp == 0) {
        const float inv_cnt = 1.0f / static_cast<float>(cnt);
        float mv[4];
        float ss = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            float acc = 0.0f;
            for (int i = 0; i < cnt; ++i) acc += slot.k_raw[static_cast<size_t>((p0 + i) & raw_ring_mask) * 128 + d];
            mv[u] = acc * inv_cnt;
            ss = fmaf(mv[u], mv[u], ss);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int d = lane + u * 32;
            sh_v[d] = mv[u] * inv_rms * sh_kn[d];
        }
    }
    __syncthreads();

    const int p     = tid >> 2;
    const int lane4 = tid & 3;
    const float kx  = (p < 32) ? sh_v[p]      : sh_v[64 + 2 * (p - 32)];
    const float ky  = (p < 32) ? sh_v[p + 32] : sh_v[64 + 2 * (p - 32) + 1];
    float best_d2   = 3.402823466e+38f;
    uint32_t best_k = 0u;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const uint32_t k = static_cast<uint32_t>(step * 4 + lane4);
        const float2 cv = __half22float2(sh_cb[p * 16 + k]);
        const float dx = kx - cv.x, dy = ky - cv.y;
        const float d2 = fmaf(dx, dx, dy * dy);
        if (d2 < best_d2) { best_d2 = d2; best_k = k; }
    }
    #pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
        const float o_d2   = __shfl_xor_sync(0xffffffffu, best_d2, off);
        const uint32_t o_k = __shfl_xor_sync(0xffffffffu, best_k, off);
        if (o_d2 < best_d2 || (o_d2 == best_d2 && o_k < best_k)) { best_d2 = o_d2; best_k = o_k; }
    }
    if (lane4 == 0) sh_codes[p] = static_cast<uint8_t>(best_k & 15u);
    __syncthreads();

    if (tid < 8) {
        const int w = tid;
        const uint32_t packed = static_cast<uint32_t>(sh_codes[w * 4 + 0])
                              | (static_cast<uint32_t>(sh_codes[w * 4 + 1]) << 4)
                              | (static_cast<uint32_t>(sh_codes[w * 4 + 2]) << 8)
                              | (static_cast<uint32_t>(sh_codes[w * 4 + 3]) << 12)
                              | (static_cast<uint32_t>(sh_codes[32 + w * 4 + 0]) << 16)
                              | (static_cast<uint32_t>(sh_codes[32 + w * 4 + 1]) << 20)
                              | (static_cast<uint32_t>(sh_codes[32 + w * 4 + 2]) << 24)
                              | (static_cast<uint32_t>(sh_codes[32 + w * 4 + 3]) << 28);
        uint32_t* dst = reinterpret_cast<uint32_t*>(slot.k_defect) + static_cast<size_t>(blk >> 5) * 256u;
        dst[w * 32 + (blk & 31)] = packed;
    }
}

// V5 Uniform-4b (`b <= 4`, `32 B/blk` = `2.000 BPE`) 32-Block SoA Ping-Pong Persistent Decode Indexer:
//   - ZERO `sh_cb` in SMEM! Each warp holds ALL 128 centroids of its 4 RoPE + 4 NoPE pairs in 4 registers (`r01, r23, n01, n23`)!
//   - 1-cycle register `__shfl_sync` centroid lookups (ZERO `LDS` bank conflicts, ZERO `sh_cb` prologue reload!)
//   - 100% coalesced `LDG.E.EF` (`32 lanes x 4B = 128B`, ZERO divergent loads), 2-tile prefetch distance!
//   - PURE `STS.32` writes into double-buffered `sh_K[2][64][32]` (`16.4 KB` SMEM -> `4-5 CTAs/SM`, ONLY 1 barrier/tile!)
template <int MAX_T, bool IS_FP16>
__global__ void __launch_bounds__(256, ((MAX_T == 4) || (MAX_T == 8 && IS_FP16)) ? 4 : 3)
qsa_rows_defect_dec_z2_kernel(
    const int32_t* __restrict__ Q_i8,    // [T, 4, 32]
    const float* __restrict__ Q_sc,      // [T, 4]
    const uint8_t* __restrict__ K_defect,// [N_GRP32, 8, 32] uint32_t (32-block SoA!)
    DefectKidxLayerDesc desc,
    void* __restrict__ S_out,            // [T, NB] __half or float
    int T, int NB,
    const int32_t* __restrict__ d_pos_last = nullptr
) {
    static_assert(MAX_T == 4 || MAX_T == 8 || MAX_T == 16, "MAX_T must be 4, 8, or 16");
    constexpr int BN_K    = 64;
    constexpr int MW      = MAX_T / 4;       // 1, 2, or 4 M-warps
    constexpr int NW      = 8 / MW;          // 8, 4, or 2 N-warps
    constexpr int N_TILES = (BN_K / 8) / NW; // 1 (MAX_T=4), 2 (MAX_T=8), or 4 (MAX_T=16)

    const int nb_eff = (d_pos_last != nullptr) ? min(NB, (*d_pos_last >> 2) + 1) : NB;
    int blk_base = static_cast<int>(blockIdx.x) * BN_K;
    if (blk_base >= nb_eff) return;

    __shared__ __align__(16) uint32_t sh_K[2][64 * 32];         // 16,384 B double-buffered swizzled INT8 K!
    __shared__ __align__(16) uint32_t sh_Q[MAX_T * 4 * 32];     // 2/4/8 KB Q_i8 in SMEM -> frees 16 regs -> 0B spills, 4-5 CTAs/SM!
    __shared__ float3 sh_trig[32];                              // 384 B: {w_p, cos(128*w_p), sin(128*w_p)}

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp / NW;
    const int wn   = warp % NW;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    if (tid < 32) {
        const float w = powf(desc.rope_theta, -static_cast<float>(2 * tid) * (1.0f / 64.0f));
        float ds32, dc32;
        __sincosf(128.0f * w, &ds32, &dc32);
        sh_trig[tid] = make_float3(w, dc32, ds32);
    }

    // Load THIS warp's 4 RoPE + 4 NoPE pairs' 16-centroid tables ONCE into 4 registers (4 coalesced LDGs, 0B SMEM!)
    const uint32_t r01 = __ldg(reinterpret_cast<const uint32_t*>(desc.cb_rope_s_f16) + (warp * 4 + 0) * 16 + lane);
    const uint32_t r23 = __ldg(reinterpret_cast<const uint32_t*>(desc.cb_rope_s_f16) + (warp * 4 + 2) * 16 + lane);
    const uint32_t n01 = static_cast<uint32_t>(__ldg(desc.cb_nope_i8x2 + (warp * 4 + 0) * 16 + lane));
    const uint32_t n23 = static_cast<uint32_t>(__ldg(desc.cb_nope_i8x2 + (warp * 4 + 2) * 16 + lane));

    const uint32_t* K_u32 = reinterpret_cast<const uint32_t*>(K_defect);
    const int step_blks   = static_cast<int>(gridDim.x) * BN_K;

    // Issue Tile 0 HBM loads immediately so they overlap Q load + sh_trig sync!
    auto load_tile_codes = [&](int bb, uint32_t& c0, uint32_t& c1) {
        const size_t g0 = static_cast<size_t>(bb >> 5);
        c0 = defect_ldcs_u32(K_u32 + g0 * 256u + warp * 32 + lane);
        c1 = (bb + 32 < nb_eff) ? defect_ldcs_u32(K_u32 + (g0 + 1u) * 256u + warp * 32 + lane) : 0u;
    };
    uint32_t cur_c0 = 0u, cur_c1 = 0u;
    load_tile_codes(blk_base, cur_c0, cur_c1);

    // Load Q_i8 ONCE into sh_Q (coalesced uint4, zero bank conflicts on read!) and pre-fold layer_k_sc into qs0/qs1
    const int tok_a        = wt * 4;
    const int q_rows_valid = T * 4;
    const int qr0          = wt * 16 + g;
    const int qr1          = qr0 + 8;
    const int total_q_u4   = MAX_T * 4 * 8;
    for (int i = tid; i < total_q_u4; i += 256) {
        const int r  = i >> 3;
        const int c4 = i & 7;
        const uint4 v = (r < q_rows_valid)
            ? __ldg(reinterpret_cast<const uint4*>(Q_i8 + static_cast<size_t>(r) * 32 + c4 * 4))
            : make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(sh_Q)[r * 8 + (c4 ^ (r & 7))] = v;
    }
    const float qs0 = (qr0 < q_rows_valid) ? (__ldg(Q_sc + qr0) * desc.layer_k_sc) : 0.0f;
    const float qs1 = (qr1 < q_rows_valid) ? (__ldg(Q_sc + qr1) * desc.layer_k_sc) : 0.0f;
    __syncthreads(); // sh_trig[0..31] & sh_Q ready

    // Precomputed XOR-swizzle column offsets for THIS warp's 4 STS.32 writes (identical for g0 & g1 since 32%8==0!)
    const int l7    = lane & 7;
    const int sw_lo = (((warp >> 2) ^ l7) << 2) + (warp & 3);
    const int sw_hi = (((2 + (warp >> 2)) ^ l7) << 2) + (warp & 3);
    const int sw_n0 = (((4 + (warp >> 1)) ^ l7) << 2) + ((warp & 1) << 1);
    const int sw_n1 = sw_n0 + 1;

    auto unpack_tile = [&](uint32_t c0, uint32_t c1, int bb, uint32_t* dst_k) {
        const bool v0 = (bb + lane < nb_eff);
        const bool v1 = (bb + 32 + lane < nb_eff);

        // 4 NoPE pairs -> 1-cycle SHFL.IDX + 2x STS.32 per 32 blocks (ZERO trig, ZERO F2I!)
        {
            const uint32_t p0 = __shfl_sync(0xffffffffu, n01, (c0 >> 16) & 15u);
            const uint32_t p1 = __shfl_sync(0xffffffffu, n01, 16u + ((c0 >> 20) & 15u));
            const uint32_t p2 = __shfl_sync(0xffffffffu, n23, (c0 >> 24) & 15u);
            const uint32_t p3 = __shfl_sync(0xffffffffu, n23, 16u + ((c0 >> 28) & 15u));
            dst_k[lane * 32 + sw_n0] = v0 ? (p0 | (p1 << 16)) : 0u;
            dst_k[lane * 32 + sw_n1] = v0 ? (p2 | (p3 << 16)) : 0u;
        }
        {
            const uint32_t p0 = __shfl_sync(0xffffffffu, n01, (c1 >> 16) & 15u);
            const uint32_t p1 = __shfl_sync(0xffffffffu, n01, 16u + ((c1 >> 20) & 15u));
            const uint32_t p2 = __shfl_sync(0xffffffffu, n23, (c1 >> 24) & 15u);
            const uint32_t p3 = __shfl_sync(0xffffffffu, n23, 16u + ((c1 >> 28) & 15u));
            dst_k[(32 + lane) * 32 + sw_n0] = v1 ? (p0 | (p1 << 16)) : 0u;
            dst_k[(32 + lane) * 32 + sw_n1] = v1 ? (p2 | (p3 << 16)) : 0u;
        }

        // 4 RoPE pairs -> 1-cycle SHFL.IDX + 4 __sincosf (g0) + 1-step (dc32, ds32) (g1) -> 2x STS.32!
        uint32_t lo0 = 0u, hi0 = 0u, lo1 = 0u, hi1 = 0u;
        const float pos_g0 = static_cast<float>((bb + lane) * 4);
        #pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const uint32_t reg_r = (k < 2) ? r01 : r23;
            const uint32_t off16 = (k & 1) ? 16u : 0u;
            const uint32_t u0 = __shfl_sync(0xffffffffu, reg_r, off16 + ((c0 >> (k * 4)) & 15u));
            const uint32_t u1 = __shfl_sync(0xffffffffu, reg_r, off16 + ((c1 >> (k * 4)) & 15u));
            const float2 cv0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
            const float2 cv1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
            const float3 tr  = sh_trig[warp * 4 + k];
            float s0, cs0;
            __sincosf(pos_g0 * tr.x, &s0, &cs0);
            const int a0 = __float2int_rn(fmaf(cv0.x, cs0, -cv0.y * s0));
            const int b0 = __float2int_rn(fmaf(cv0.y, cs0,  cv0.x * s0));
            lo0 |= (static_cast<uint32_t>(a0 & 0xFF) << (k * 8));
            hi0 |= (static_cast<uint32_t>(b0 & 0xFF) << (k * 8));

            const float cs1 = fmaf(cs0, tr.y, -s0 * tr.z);
            const float s1  = fmaf(s0,  tr.y,  cs0 * tr.z);
            const int a1 = __float2int_rn(fmaf(cv1.x, cs1, -cv1.y * s1));
            const int b1 = __float2int_rn(fmaf(cv1.y, cs1,  cv1.x * s1));
            lo1 |= (static_cast<uint32_t>(a1 & 0xFF) << (k * 8));
            hi1 |= (static_cast<uint32_t>(b1 & 0xFF) << (k * 8));
        }
        dst_k[lane * 32 + sw_lo]        = v0 ? lo0 : 0u;
        dst_k[lane * 32 + sw_hi]        = v0 ? hi0 : 0u;
        dst_k[(32 + lane) * 32 + sw_lo] = v1 ? lo1 : 0u;
        dst_k[(32 + lane) * 32 + sw_hi] = v1 ? hi1 : 0u;
    };

    // Unpack Tile 0 into sh_K[0] and prefetch Tile 1 codes BEFORE Barrier 0!
    unpack_tile(cur_c0, cur_c1, blk_base, sh_K[0]);
    uint32_t nxt_c0 = 0u, nxt_c1 = 0u;
    if (blk_base + step_blks < nb_eff) {
        load_tile_codes(blk_base + step_blks, nxt_c0, nxt_c1);
    }
    __syncthreads();

    auto sum4_tree = [](float v) {
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        return v;
    };

    const int c4_l0 = (t * 2) ^ g;
    const int c4_l1 = (t * 2 + 1) ^ g;

    for (int cur = 0; blk_base < nb_eff; blk_base += step_blks, cur ^= 1) {
        const int next_blk  = blk_base + step_blks;
        const bool has_next = (next_blk < nb_eff);
        const int next2_blk = next_blk + step_blks;
        uint32_t pf_c0 = 0u, pf_c1 = 0u;
        if (next2_blk < nb_eff) {
            load_tile_codes(next2_blk, pf_c0, pf_c1);
        }

        const uint4* sh_K_u4 = reinterpret_cast<const uint4*>(sh_K[cur]);

        if (tok_a < T) {
            uint32_t out0 = 0u, out1 = 0u, out2 = 0u, out3 = 0u;
            float2 f0 = make_float2(0.0f, 0.0f), f1 = make_float2(0.0f, 0.0f);
            float2 f2 = make_float2(0.0f, 0.0f), f3 = make_float2(0.0f, 0.0f);

            auto epilogue_one = [&](int ni, int c0, int c1, int c2, int c3) {
                if constexpr (IS_FP16) {
                    const float v0  = sum4_tree(static_cast<float>(max(c0, 0)) * qs0);
                    const float v1  = sum4_tree(static_cast<float>(max(c1, 0)) * qs0);
                    const __half2 p0 = __floats2half2_rn(fminf(v0, 65504.0f), fminf(v1, 65504.0f));
                    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&p0);
                    const uint32_t va = __shfl_sync(0xffffffffu, u0, t);
                    const uint32_t vb = __shfl_sync(0xffffffffu, u0, 16 + t);
                    if (g == ni) { out0 = va; out1 = vb; }

                    if (tok_a + 2 < T) {
                        const float v2  = sum4_tree(static_cast<float>(max(c2, 0)) * qs1);
                        const float v3  = sum4_tree(static_cast<float>(max(c3, 0)) * qs1);
                        const __half2 p1 = __floats2half2_rn(fminf(v2, 65504.0f), fminf(v3, 65504.0f));
                        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&p1);
                        const uint32_t vc = __shfl_sync(0xffffffffu, u1, t);
                        const uint32_t vd = __shfl_sync(0xffffffffu, u1, 16 + t);
                        if (g == ni) { out2 = vc; out3 = vd; }
                    }
                } else {
                    const float s00 = sum4_tree(static_cast<float>(max(c0, 0)) * qs0);
                    const float s01 = sum4_tree(static_cast<float>(max(c1, 0)) * qs0);
                    const float vax = __shfl_sync(0xffffffffu, s00, t);
                    const float vay = __shfl_sync(0xffffffffu, s01, t);
                    const float vbx = __shfl_sync(0xffffffffu, s00, 16 + t);
                    const float vby = __shfl_sync(0xffffffffu, s01, 16 + t);
                    if (g == ni) { f0 = make_float2(vax, vay); f1 = make_float2(vbx, vby); }

                    if (tok_a + 2 < T) {
                        const float s10 = sum4_tree(static_cast<float>(max(c2, 0)) * qs1);
                        const float s11 = sum4_tree(static_cast<float>(max(c3, 0)) * qs1);
                        const float vcx = __shfl_sync(0xffffffffu, s10, t);
                        const float vcy = __shfl_sync(0xffffffffu, s11, t);
                        const float vdx = __shfl_sync(0xffffffffu, s10, 16 + t);
                        const float vdy = __shfl_sync(0xffffffffu, s11, 16 + t);
                        if (g == ni) { f2 = make_float2(vcx, vcy); f3 = make_float2(vdx, vdy); }
                    }
                }
            };

            const uint4* sh_Q_u4 = reinterpret_cast<const uint4*>(sh_Q);
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int kr = wn * (N_TILES * 8) + ni * 8 + g;
                int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                {
                    const uint4 a0_01 = sh_Q_u4[qr0 * 8 + c4_l0];
                    const uint4 a1_01 = sh_Q_u4[qr1 * 8 + c4_l0];
                    const uint4 b_01  = sh_K_u4[kr * 8 + c4_l0];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
                                 : "r"(a0_01.x), "r"(a1_01.x), "r"(a0_01.y), "r"(a1_01.y), "r"(b_01.x), "r"(b_01.y));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
                                 : "r"(a0_01.z), "r"(a1_01.z), "r"(a0_01.w), "r"(a1_01.w), "r"(b_01.z), "r"(b_01.w));
                }
                {
                    const uint4 a0_23 = sh_Q_u4[qr0 * 8 + c4_l1];
                    const uint4 a1_23 = sh_Q_u4[qr1 * 8 + c4_l1];
                    const uint4 b_23  = sh_K_u4[kr * 8 + c4_l1];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
                                 : "r"(a0_23.x), "r"(a1_23.x), "r"(a0_23.y), "r"(a1_23.y), "r"(b_23.x), "r"(b_23.y));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
                                 : "r"(a0_23.z), "r"(a1_23.z), "r"(a0_23.w), "r"(a1_23.w), "r"(b_23.z), "r"(b_23.w));
                }
                epilogue_one(ni, a0, a1, a2, a3);
            }

            if (g < N_TILES) {
                const int gb0 = blk_base + wn * (N_TILES * 8) + lane * 2;
                const bool fast_even = (gb0 + 1 < nb_eff) && ((NB & 1) == 0);
                if constexpr (IS_FP16) {
                    __half* S_h = reinterpret_cast<__half*>(S_out);
                    auto st_h2 = [&](int tok, uint32_t val) {
                        if (tok >= T) return;
                        const size_t off = static_cast<size_t>(tok) * NB + gb0;
                        if (fast_even || (gb0 + 1 < nb_eff && ((off & 1u) == 0u))) {
                            *reinterpret_cast<uint32_t*>(&S_h[off]) = val;
                        } else {
                            const __half2 h2 = *reinterpret_cast<const __half2*>(&val);
                            if (gb0 < nb_eff)     S_h[off]     = __low2half(h2);
                            if (gb0 + 1 < nb_eff) S_h[off + 1] = __high2half(h2);
                        }
                    };
                    st_h2(tok_a + 0, out0);
                    st_h2(tok_a + 1, out1);
                    if (tok_a + 2 < T) { st_h2(tok_a + 2, out2); st_h2(tok_a + 3, out3); }
                } else {
                    float* S_f = reinterpret_cast<float*>(S_out);
                    auto st_f2 = [&](int tok, float2 val) {
                        if (tok >= T) return;
                        const size_t off = static_cast<size_t>(tok) * NB + gb0;
                        if (fast_even || (gb0 + 1 < nb_eff && ((off & 1u) == 0u))) {
                            *reinterpret_cast<float2*>(&S_f[off]) = val;
                        } else {
                            if (gb0 < nb_eff)     S_f[off]     = val.x;
                            if (gb0 + 1 < nb_eff) S_f[off + 1] = val.y;
                        }
                    };
                    st_f2(tok_a + 0, f0);
                    st_f2(tok_a + 1, f1);
                    if (tok_a + 2 < T) { st_f2(tok_a + 2, f2); st_f2(tok_a + 3, f3); }
                }
            }
        }

        // Unpack next tile into sh_K[cur ^ 1] and sync ONCE!
        if (has_next) {
            unpack_tile(nxt_c0, nxt_c1, next_blk, sh_K[cur ^ 1]);
            nxt_c0 = pf_c0;
            nxt_c1 = pf_c1;
            __syncthreads();
        }
    }
}

// Wide-T Prefill V5 Uniform-4b DEFECT-K_idx Scorer (`BM = 16 * M_STEPS = 128`, `BN = 64`):
//   - ZERO `sh_cb` in SMEM! Unpacks 64 K-blocks via 4 centroid regs + 2 coalesced LDGs + 8 STS.32 -> `sh_K[64][32]` (`8 KB`)!
//   - Phase B double-buffers `sh_Q[2][64][32]` + `sh_Qsc[2][64]` (`16.9 KB`) -> total fixed SMEM `25.5 KB` (`3-4 CTAs/SM`)!
template <int M_STEPS = 8, bool IS_FP16 = true>
__global__ void __launch_bounds__(256, 3)
qsa_rows_defect_prefill_z2_kernel(
    const int32_t* __restrict__ Q_i8,    // [T, 4, 32]
    const float* __restrict__ Q_sc,      // [T, 4]
    const uint8_t* __restrict__ K_defect,// [N_GRP32, 8, 32] uint32_t
    DefectKidxLayerDesc desc,
    void* __restrict__ S_out,            // [T, NB] __half or float
    int T, int NB,
    const int32_t* __restrict__ d_pos_last = nullptr
) {
    constexpr int BM_CTA = 16 * M_STEPS;
    constexpr int BN_K   = 64;
    const int nb_eff   = (d_pos_last != nullptr) ? min(NB, (*d_pos_last >> 2) + 1) : NB;
    const int blk_base = static_cast<int>(blockIdx.x) * BN_K;
    const int tok_base = static_cast<int>(blockIdx.y) * BM_CTA;
    if (blk_base >= nb_eff || tok_base >= T) return;

    __shared__ __align__(16) uint32_t sh_K[64 * 32];      // 8,192 B
    __shared__ __align__(16) int32_t  sh_Q[2][64 * 32];   // 16,384 B
    __shared__ float                  sh_Qsc[2][64];      // 512 B
    __shared__ float3                 sh_trig[32];        // 384 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wt   = warp >> 1; // 0..3 -> 4 tokens (16 Q-rows)
    const int wn   = warp & 1;  // 0..1 -> 32 K-blocks (4 N=8 tiles)
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    // Phase A: Load 4 centroid regs + 2 coalesced LDGs -> unpack 64 K-blocks into sh_K[64][32]!
    {
        if (tid < 32) {
            const float w = powf(desc.rope_theta, -static_cast<float>(2 * tid) * (1.0f / 64.0f));
            float ds32, dc32;
            __sincosf(128.0f * w, &ds32, &dc32);
            sh_trig[tid] = make_float3(w, dc32, ds32);
        }
        const uint32_t r01 = __ldg(reinterpret_cast<const uint32_t*>(desc.cb_rope_s_f16) + (warp * 4 + 0) * 16 + lane);
        const uint32_t r23 = __ldg(reinterpret_cast<const uint32_t*>(desc.cb_rope_s_f16) + (warp * 4 + 2) * 16 + lane);
        const uint32_t n01 = static_cast<uint32_t>(__ldg(desc.cb_nope_i8x2 + (warp * 4 + 0) * 16 + lane));
        const uint32_t n23 = static_cast<uint32_t>(__ldg(desc.cb_nope_i8x2 + (warp * 4 + 2) * 16 + lane));
        const uint32_t* K_u32 = reinterpret_cast<const uint32_t*>(K_defect);
        const size_t g0 = static_cast<size_t>(blk_base >> 5);
        const uint32_t c0 = defect_ldcs_u32(K_u32 + g0 * 256u + warp * 32 + lane);
        const uint32_t c1 = (blk_base + 32 < nb_eff) ? defect_ldcs_u32(K_u32 + (g0 + 1u) * 256u + warp * 32 + lane) : 0u;
        __syncthreads();

        const bool v0 = (blk_base + lane < nb_eff);
        const bool v1 = (blk_base + 32 + lane < nb_eff);
        const int l7    = lane & 7;
        const int sw_lo = (((warp >> 2) ^ l7) << 2) + (warp & 3);
        const int sw_hi = (((2 + (warp >> 2)) ^ l7) << 2) + (warp & 3);
        const int sw_n0 = (((4 + (warp >> 1)) ^ l7) << 2) + ((warp & 1) << 1);
        const int sw_n1 = sw_n0 + 1;

        {
            const uint32_t p0 = __shfl_sync(0xffffffffu, n01, (c0 >> 16) & 15u);
            const uint32_t p1 = __shfl_sync(0xffffffffu, n01, 16u + ((c0 >> 20) & 15u));
            const uint32_t p2 = __shfl_sync(0xffffffffu, n23, (c0 >> 24) & 15u);
            const uint32_t p3 = __shfl_sync(0xffffffffu, n23, 16u + ((c0 >> 28) & 15u));
            sh_K[lane * 32 + sw_n0] = v0 ? (p0 | (p1 << 16)) : 0u;
            sh_K[lane * 32 + sw_n1] = v0 ? (p2 | (p3 << 16)) : 0u;
        }
        {
            const uint32_t p0 = __shfl_sync(0xffffffffu, n01, (c1 >> 16) & 15u);
            const uint32_t p1 = __shfl_sync(0xffffffffu, n01, 16u + ((c1 >> 20) & 15u));
            const uint32_t p2 = __shfl_sync(0xffffffffu, n23, (c1 >> 24) & 15u);
            const uint32_t p3 = __shfl_sync(0xffffffffu, n23, 16u + ((c1 >> 28) & 15u));
            sh_K[(32 + lane) * 32 + sw_n0] = v1 ? (p0 | (p1 << 16)) : 0u;
            sh_K[(32 + lane) * 32 + sw_n1] = v1 ? (p2 | (p3 << 16)) : 0u;
        }

        uint32_t lo0 = 0u, hi0 = 0u, lo1 = 0u, hi1 = 0u;
        const float pos_g0 = static_cast<float>((blk_base + lane) * 4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t reg_r = (k < 2) ? r01 : r23;
            const uint32_t off16 = (k & 1) ? 16u : 0u;
            const uint32_t u0 = __shfl_sync(0xffffffffu, reg_r, off16 + ((c0 >> (k * 4)) & 15u));
            const uint32_t u1 = __shfl_sync(0xffffffffu, reg_r, off16 + ((c1 >> (k * 4)) & 15u));
            const float2 cv0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
            const float2 cv1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
            const float3 tr  = sh_trig[warp * 4 + k];
            float s0, cs0;
            __sincosf(pos_g0 * tr.x, &s0, &cs0);
            const int a0 = __float2int_rn(fmaf(cv0.x, cs0, -cv0.y * s0));
            const int b0 = __float2int_rn(fmaf(cv0.y, cs0,  cv0.x * s0));
            lo0 |= (static_cast<uint32_t>(a0 & 0xFF) << (k * 8));
            hi0 |= (static_cast<uint32_t>(b0 & 0xFF) << (k * 8));

            const float cs1 = fmaf(cs0, tr.y, -s0 * tr.z);
            const float s1  = fmaf(s0,  tr.y,  cs0 * tr.z);
            const int a1 = __float2int_rn(fmaf(cv1.x, cs1, -cv1.y * s1));
            const int b1 = __float2int_rn(fmaf(cv1.y, cs1,  cv1.x * s1));
            lo1 |= (static_cast<uint32_t>(a1 & 0xFF) << (k * 8));
            hi1 |= (static_cast<uint32_t>(b1 & 0xFF) << (k * 8));
        }
        sh_K[lane * 32 + sw_lo]        = v0 ? lo0 : 0u;
        sh_K[lane * 32 + sw_hi]        = v0 ? hi0 : 0u;
        sh_K[(32 + lane) * 32 + sw_lo] = v1 ? lo1 : 0u;
        sh_K[(32 + lane) * 32 + sw_hi] = v1 ? hi1 : 0u;
    }

    auto issue_q_tile = [&](int buf, int tok_step) {
        const int q_rows_valid = min(64, (T - tok_step) * 4);
        int32_t* sq_buf = sh_Q[buf];
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx   = tid + iter * 256;
            const int r     = idx >> 3;
            const int c4    = idx & 7;
            const int c4_sw = c4 ^ (r & 7);
            const uint32_t sq = static_cast<uint32_t>(__cvta_generic_to_shared(sq_buf + r * 32 + c4_sw * 4));
            const int qb = (r < q_rows_valid) ? 16 : 0;
            const int rq = (r < q_rows_valid) ? r : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sq), "l"(Q_i8 + static_cast<size_t>(tok_step * 4 + rq) * 32 + c4 * 4), "r"(qb));
        }
        asm volatile("cp.async.commit_group;\n");
        if (tid < 64) {
            sh_Qsc[buf][tid] = (tid < q_rows_valid)
                ? (__ldg(Q_sc + static_cast<size_t>(tok_step) * 4 + tid) * desc.layer_k_sc)
                : 0.0f;
        }
    };

    // Overlap Tile 0 Q cp.async right behind Phase A!
    issue_q_tile(0, tok_base);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    auto sum4_tree = [](float v) {
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        return v;
    };

    const uint4* sh_K_u4 = reinterpret_cast<const uint4*>(sh_K);
    const int qr0   = wt * 16 + g;
    const int qr1   = qr0 + 8;
    const int c4_l0 = (t * 2) ^ g;
    const int c4_l1 = (t * 2 + 1) ^ g;

    #pragma unroll 1
    for (int ms = 0; ms < M_STEPS; ++ms) {
        const int tok_step = tok_base + ms * 16;
        if (tok_step >= T) break;
        const int cur = ms & 1;
        const int nxt = cur ^ 1;
        const int next_tok_step = tok_step + 16;
        const bool has_next = (ms + 1 < M_STEPS) && (next_tok_step < T);
        if (has_next) issue_q_tile(nxt, next_tok_step);

        const uint4* sh_Q_u4 = reinterpret_cast<const uint4*>(sh_Q[cur]);
        const uint4 a0_01 = sh_Q_u4[qr0 * 8 + c4_l0];
        const uint4 a1_01 = sh_Q_u4[qr1 * 8 + c4_l0];
        const uint4 a0_23 = sh_Q_u4[qr0 * 8 + c4_l1];
        const uint4 a1_23 = sh_Q_u4[qr1 * 8 + c4_l1];
        const float qs0 = sh_Qsc[cur][qr0];
        const float qs1 = sh_Qsc[cur][qr1];
        const int tok_a = tok_step + wt * 4;

        if (tok_a < T) {
            uint32_t out0 = 0u, out1 = 0u, out2 = 0u, out3 = 0u;
            float2 f0 = make_float2(0.0f, 0.0f), f1 = make_float2(0.0f, 0.0f);
            float2 f2 = make_float2(0.0f, 0.0f), f3 = make_float2(0.0f, 0.0f);

            #pragma unroll
            for (int ni0 = 0; ni0 < 4; ni0 += 2) {
                const int kr0 = wn * 32 + ni0 * 8 + g;
                const int kr1 = kr0 + 8;
                const uint4 b0_01 = sh_K_u4[kr0 * 8 + c4_l0];
                const uint4 b1_01 = sh_K_u4[kr1 * 8 + c4_l0];
                const uint4 b0_23 = sh_K_u4[kr0 * 8 + c4_l1];
                const uint4 b1_23 = sh_K_u4[kr1 * 8 + c4_l1];

                int acc0[4] = {0, 0, 0, 0};
                int acc1[4] = {0, 0, 0, 0};

                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+r"(acc0[0]), "+r"(acc0[1]), "+r"(acc0[2]), "+r"(acc0[3])
                             : "r"(a0_01.x), "r"(a1_01.x), "r"(a0_01.y), "r"(a1_01.y), "r"(b0_01.x), "r"(b0_01.y));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+r"(acc1[0]), "+r"(acc1[1]), "+r"(acc1[2]), "+r"(acc1[3])
                             : "r"(a0_01.x), "r"(a1_01.x), "r"(a0_01.y), "r"(a1_01.y), "r"(b1_01.x), "r"(b1_01.y));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+r"(acc0[0]), "+r"(acc0[1]), "+r"(acc0[2]), "+r"(acc0[3])
                             : "r"(a0_01.z), "r"(a1_01.z), "r"(a0_01.w), "r"(a1_01.w), "r"(b0_01.z), "r"(b0_01.w));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+r"(acc1[0]), "+r"(acc1[1]), "+r"(acc1[2]), "+r"(acc1[3])
                             : "r"(a0_01.z), "r"(a1_01.z), "r"(a0_01.w), "r"(a1_01.w), "r"(b1_01.z), "r"(b1_01.w));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+r"(acc0[0]), "+r"(acc0[1]), "+r"(acc0[2]), "+r"(acc0[3])
                             : "r"(a0_23.x), "r"(a1_23.x), "r"(a0_23.y), "r"(a1_23.y), "r"(b0_23.x), "r"(b0_23.y));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+r"(acc1[0]), "+r"(acc1[1]), "+r"(acc1[2]), "+r"(acc1[3])
                             : "r"(a0_23.x), "r"(a1_23.x), "r"(a0_23.y), "r"(a1_23.y), "r"(b1_23.x), "r"(b1_23.y));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+r"(acc0[0]), "+r"(acc0[1]), "+r"(acc0[2]), "+r"(acc0[3])
                             : "r"(a0_23.z), "r"(a1_23.z), "r"(a0_23.w), "r"(a1_23.w), "r"(b0_23.z), "r"(b0_23.w));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+r"(acc1[0]), "+r"(acc1[1]), "+r"(acc1[2]), "+r"(acc1[3])
                             : "r"(a0_23.z), "r"(a1_23.z), "r"(a0_23.w), "r"(a1_23.w), "r"(b1_23.z), "r"(b1_23.w));

                auto ep_one = [&](int ni, const int (&c)[4]) {
                    if constexpr (IS_FP16) {
                        const float v0 = sum4_tree(static_cast<float>(max(c[0], 0)) * qs0);
                        const float v1 = sum4_tree(static_cast<float>(max(c[1], 0)) * qs0);
                        const __half2 p0 = __floats2half2_rn(fminf(v0, 65504.0f), fminf(v1, 65504.0f));
                        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&p0);
                        const uint32_t va = __shfl_sync(0xffffffffu, u0, t);
                        const uint32_t vb = __shfl_sync(0xffffffffu, u0, 16 + t);
                        if (g == ni) { out0 = va; out1 = vb; }
                        if (tok_a + 2 < T) {
                            const float v2 = sum4_tree(static_cast<float>(max(c[2], 0)) * qs1);
                            const float v3 = sum4_tree(static_cast<float>(max(c[3], 0)) * qs1);
                            const __half2 p1 = __floats2half2_rn(fminf(v2, 65504.0f), fminf(v3, 65504.0f));
                            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&p1);
                            const uint32_t vc = __shfl_sync(0xffffffffu, u1, t);
                            const uint32_t vd = __shfl_sync(0xffffffffu, u1, 16 + t);
                            if (g == ni) { out2 = vc; out3 = vd; }
                        }
                    } else {
                        const float s00 = sum4_tree(static_cast<float>(max(c[0], 0)) * qs0);
                        const float s01 = sum4_tree(static_cast<float>(max(c[1], 0)) * qs0);
                        const float vax = __shfl_sync(0xffffffffu, s00, t);
                        const float vay = __shfl_sync(0xffffffffu, s01, t);
                        const float vbx = __shfl_sync(0xffffffffu, s00, 16 + t);
                        const float vby = __shfl_sync(0xffffffffu, s01, 16 + t);
                        if (g == ni) { f0 = make_float2(vax, vay); f1 = make_float2(vbx, vby); }
                        if (tok_a + 2 < T) {
                            const float s10 = sum4_tree(static_cast<float>(max(c[2], 0)) * qs1);
                            const float s11 = sum4_tree(static_cast<float>(max(c[3], 0)) * qs1);
                            const float vcx = __shfl_sync(0xffffffffu, s10, t);
                            const float vcy = __shfl_sync(0xffffffffu, s11, t);
                            const float vdx = __shfl_sync(0xffffffffu, s10, 16 + t);
                            const float vdy = __shfl_sync(0xffffffffu, s11, 16 + t);
                            if (g == ni) { f2 = make_float2(vcx, vcy); f3 = make_float2(vdx, vdy); }
                        }
                    }
                };
                ep_one(ni0, acc0);
                ep_one(ni0 + 1, acc1);
            }

            if (g < 4) {
                const int gb0 = blk_base + wn * 32 + lane * 2;
                const bool fast_even = (gb0 + 1 < nb_eff) && ((NB & 1) == 0);
                if constexpr (IS_FP16) {
                    __half* S_h = reinterpret_cast<__half*>(S_out);
                    auto st_h2 = [&](int tok, uint32_t val) {
                        if (tok >= T) return;
                        const size_t off = static_cast<size_t>(tok) * NB + gb0;
                        if (fast_even || (gb0 + 1 < nb_eff && ((off & 1u) == 0u))) {
                            *reinterpret_cast<uint32_t*>(&S_h[off]) = val;
                        } else {
                            const __half2 h2 = *reinterpret_cast<const __half2*>(&val);
                            if (gb0 < nb_eff)     S_h[off]     = __low2half(h2);
                            if (gb0 + 1 < nb_eff) S_h[off + 1] = __high2half(h2);
                        }
                    };
                    st_h2(tok_a + 0, out0);
                    st_h2(tok_a + 1, out1);
                    if (tok_a + 2 < T) { st_h2(tok_a + 2, out2); st_h2(tok_a + 3, out3); }
                } else {
                    float* S_f = reinterpret_cast<float*>(S_out);
                    auto st_f2 = [&](int tok, float2 val) {
                        if (tok >= T) return;
                        const size_t off = static_cast<size_t>(tok) * NB + gb0;
                        if (fast_even || (gb0 + 1 < nb_eff && ((off & 1u) == 0u))) {
                            *reinterpret_cast<float2*>(&S_f[off]) = val;
                        } else {
                            if (gb0 < nb_eff)     S_f[off]     = val.x;
                            if (gb0 + 1 < nb_eff) S_f[off + 1] = val.y;
                        }
                    };
                    st_f2(tok_a + 0, f0);
                    st_f2(tok_a + 1, f1);
                    if (tok_a + 2 < T) { st_f2(tok_a + 2, f2); st_f2(tok_a + 3, f3); }
                }
            }
        }
        if (has_next) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }
}

inline void launch_qsa_indexer_pack_defect_z2(
    const float* K_ring_raw, const float* k_norm_w, const int32_t* pos_ids,
    uint8_t* K_defect, const DefectKidxLayerDesc& desc, int T,
    float eps = 1e-6f, int raw_ring_mask = 0x7fffffff, cudaStream_t stream = nullptr
) {
    if (T <= 0) return;
    const int max_touched_blks = (T + 3) / 4 + 1;
    if (T <= 16 && optc_defect_pack_dec_z3()) {
        qsa_indexer_pack_defect_dec_z3_kernel<<<max_touched_blks, 256, 0, stream>>>(
            K_ring_raw, k_norm_w, pos_ids, K_defect, desc, T, eps, raw_ring_mask);
        return;
    }
    const int grid = (max_touched_blks + 3) / 4; // 4 blocks per CTA
    qsa_indexer_pack_defect_z2_kernel<<<grid, 256, 0, stream>>>(
        K_ring_raw, k_norm_w, pos_ids, K_defect, desc, T, eps, raw_ring_mask);
}

template <bool IS_FP16>
inline void launch_qsa_rows_defect_z2(
    const int32_t* Q_i8, const float* Q_sc,
    const uint8_t* K_defect, const DefectKidxLayerDesc& desc,
    void* S_out, int T, int NB, int num_sms = 170, cudaStream_t stream = nullptr,
    const int32_t* d_pos_last = nullptr
) {
    if (T <= 0 || NB <= 0) return;
    if (T >= 32) {
        dim3 grid((NB + 63) / 64, (T + 127) / 128);
        qsa_rows_defect_prefill_z2_kernel<8, IS_FP16><<<grid, 256, 0, stream>>>(
            Q_i8, Q_sc, K_defect, desc, S_out, T, NB, d_pos_last);
        return;
    }
    const int n_tiles = (NB + 63) / 64;
    for (int off = 0; off < T; off += 16) {
        const int tc = ((T - off) > 16) ? 16 : (T - off);
        const int ctas_per_sm = ((tc <= 4) || (tc <= 8 && IS_FP16)) ? 4 : 3;
        const int grid = (n_tiles < num_sms * ctas_per_sm) ? n_tiles : (num_sms * ctas_per_sm);
        const int32_t* qp  = Q_i8 + static_cast<size_t>(off) * 4 * 32;
        const float*   qsp = Q_sc + static_cast<size_t>(off) * 4;
        void* sp = IS_FP16
            ? static_cast<void*>(reinterpret_cast<__half*>(S_out) + static_cast<size_t>(off) * NB)
            : static_cast<void*>(reinterpret_cast<float*>(S_out)  + static_cast<size_t>(off) * NB);
        if (tc <= 4) {
            qsa_rows_defect_dec_z2_kernel<4, IS_FP16><<<grid, 256, 0, stream>>>(
                qp, qsp, K_defect, desc, sp, tc, NB, d_pos_last);
        } else if (tc <= 8) {
            qsa_rows_defect_dec_z2_kernel<8, IS_FP16><<<grid, 256, 0, stream>>>(
                qp, qsp, K_defect, desc, sp, tc, NB, d_pos_last);
        } else {
            qsa_rows_defect_dec_z2_kernel<16, IS_FP16><<<grid, 256, 0, stream>>>(
                qp, qsp, K_defect, desc, sp, tc, NB, d_pos_last);
        }
    }
}

} // namespace optc::kernels
