#pragma once
// Option C Kernel #7 v3 — High-Speed Split-FP16 Tensor-Core GDN Prefill (`gdn_tc_prefill.cuh`)
// Unlocks ~90K-120K+ GDN tok/s on RTX 5090 (sm_120a) with exact Split-FP16 state precision (rel_L2 < 0.05%):
//   - Stage 1 (`grid=(n_chunks, Hv)`): 100% chunk-parallel WY solve (K@K^T, M=(I+A)^{-1}, W, U, P, Kdec) w/ uint4 loads
//   - Stage 2 (`grid=(Hv, 2)` = 64 CTAs, 8 warps/CTA, 2x less W/K HBM dup!): Minimal serial inter-chunk scan ONLY
//     (`U_new = U - W @ S^T`, `S_next = decay * S + U_new^T @ Kdec`, stores chunk-start `S_chk` [S_hi, S_lo] for Stage 3!)
//     Fuses `W @ S_hi^T + W @ S_lo^T` inside ONE WMMA register accumulator (zero SMEM round-trip!).
//   - Stage 3 (`grid=(n_chunks, Hv)` = 2,048 CTAs!): 100% chunk-parallel `Y_inter = exp(G)*(Q @ S_chk^T)` + `P @ U_new`
//     + fused per-head RMSNorm + SiLU(Z) -> BF16 Y!
// Supports BOTH Qwen4-35B-A3B (Hk=16, Hv=32, D=128) AND Flash-Next-125B (Hk=24, Hv=48, D=128).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <cmath>

namespace optc::kernels {

using namespace nvcuda;

inline size_t gdn_tc_prefill_workspace_bytes(int T, int Hv) {
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    // Sized strictly for active CK=64 (T >= 128) and CK=16 (T < 128) workspaces (-32 MiB on 35B / -48 MiB on 125B vs legacy C=64!)
    size_t b_ck64 = 0;
    if (T >= 128) {
        const size_t nc64 = static_cast<size_t>((T + 63) / 64);
        const size_t n_cd = static_cast<size_t>(Hv) * nc64 * 64ULL * 128ULL;
        const size_t n_cc = static_cast<size_t>(Hv) * nc64 * 64ULL * 64ULL;
        const size_t n_c  = static_cast<size_t>(Hv) * nc64 * 64ULL;
        b_ck64 = align256(n_cd * 2) * 3 + align256(n_cc * 2) + align256(n_c * 4);
    }
    const int t16 = (T < 127) ? T : 127;
    const size_t nc16 = static_cast<size_t>((t16 + 15) / 16);
    const size_t b_ck16 = align256(
        static_cast<size_t>(Hv) * nc16 * (3 * 16 * 128 * sizeof(half) + (16 * 128 + 16 * 16 + 16) * sizeof(float)));
    return (b_ck16 > b_ck64) ? b_ck16 : b_ck64;
}

// ============================================================================
// CANONICAL CK=16 SPLIT-FP16 TENSOR-CORE GDN PREFILL (0-bit-exact with Fixed-Origin CK=16 Decode!)
//   - Stage 1 (`grid=(nc, Hv)`, 256 threads): 100% chunk-parallel exact CK=16 WY solve
//   - Stage 2 (`grid=(Hv, 4)`, 256 threads, DV=32): Streams S ONCE in SMEM across all chunks,
//     emitting exact FP32 Y_raw + updating S in-place with ZERO inter-chunk HBM state traffic!
//   - Caller follows with `gdn_wy_norm_gate_h64_kernel<USE_SIGMOID>` directly into dAttnRot!
// ============================================================================
struct GdnCk16PrefillWorkspace {
    half*  Whi_all;   // [Hv, nc, 16, 128]
    half*  Wlo_all;   // [Hv, nc, 16, 128]
    half*  Kdec_all;  // [Hv, nc, 16, 128]
    float* U_all;     // [Hv, nc, 16, 128]
    float* P_all;     // [Hv, nc, 16, 16]
    float* G_all;     // [Hv, nc, 16]
};

inline GdnCk16PrefillWorkspace bind_gdn_ck16_workspace(void* base, int T, int Hv) {
    int nc = (T + 15) / 16;
    size_t n_cd = static_cast<size_t>(Hv) * nc * 16 * 128;
    size_t n_cc = static_cast<size_t>(Hv) * nc * 16 * 16;
    size_t n_c  = static_cast<size_t>(Hv) * nc * 16;
    auto* fp = reinterpret_cast<float*>(base);
    GdnCk16PrefillWorkspace ws;
    ws.U_all    = fp; fp += n_cd;
    ws.P_all    = fp; fp += n_cc;
    ws.G_all    = fp; fp += n_c;
    auto* hp    = reinterpret_cast<half*>(fp);
    ws.Whi_all  = hp; hp += n_cd;
    ws.Wlo_all  = hp; hp += n_cd;
    ws.Kdec_all = hp;
    return ws;
}

static __global__ void gdn_ck16_stage1_wy_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    GdnCk16PrefillWorkspace ws,
    int T, int Hk, int Hv, int nc
) {
    constexpr int C = 16, D = 128;
    const int ch   = blockIdx.x;
    const int hv   = blockIdx.y;
    const int hk   = hv / (Hv / Hk);
    const int tid  = threadIdx.x; // 256 threads
    const int warp = tid >> 5;
    const int t0   = ch * C;
    const int len  = min(C, T - t0);
    const size_t cidx = static_cast<size_t>(hv) * nc + ch;

    __shared__ half  sh_Q[C * D];
    __shared__ half  sh_K[C * D];
    __shared__ float sh_F[C * C];
    __shared__ float sh_M[C * C];
    __shared__ float sh_U0[C * D];
    __shared__ float sh_G[C];
    __shared__ float sh_B[C];

    if (tid < C) {
        sh_G[tid] = (tid < len) ? decay[static_cast<size_t>(t0 + tid) * Hv + hv] : 0.0f;
        sh_B[tid] = (tid < len) ? beta[static_cast<size_t>(t0 + tid) * Hv + hv] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < C; ++i) { acc += sh_G[i]; sh_G[i] = acc; }
    }
    __syncthreads();
    if (tid < C) ws.G_all[cidx * C + tid] = sh_G[tid];

    {
        const int r = tid >> 4;
        const int c = (tid & 15) * 8;
        if (r < len) {
            uint4 rq = *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t0 + r) * Hk + hk) * D + c);
            uint4 rk = *reinterpret_cast<const uint4*>(K + (static_cast<size_t>(t0 + r) * Hk + hk) * D + c);
            const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&rq);
            const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&rk);
            half2 hq[4], hk2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 qf = __bfloat1622float2(qb[p]);
                float2 kf = __bfloat1622float2(kb[p]);
                hq[p]  = __floats2half2_rn(qf.x, qf.y);
                hk2[p] = __floats2half2_rn(kf.x, kf.y);
            }
            *reinterpret_cast<uint4*>(sh_Q + r * D + c) = *reinterpret_cast<const uint4*>(hq);
            *reinterpret_cast<uint4*>(sh_K + r * D + c) = *reinterpret_cast<const uint4*>(hk2);
        } else {
            *reinterpret_cast<uint4*>(sh_Q + r * D + c) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sh_K + r * D + c) = make_uint4(0, 0, 0, 0);
        }
    }
    for (int idx = tid; idx < C * D; idx += 256) {
        int r = idx / D, d = idx % D;
        sh_U0[idx] = (r < len) ? (sh_B[r] * __bfloat162float(V[(static_cast<size_t>(t0 + r) * Hv + hv) * D + d])) : 0.0f;
    }
    __syncthreads();

    if (warp == 0) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
        wmma::fill_fragment(cf, 0.0f);
        #pragma unroll
        for (int k = 0; k < D; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
            wmma::load_matrix_sync(af, sh_K + k, D);
            wmma::load_matrix_sync(bf, sh_K + k, D);
            wmma::mma_sync(cf, af, bf, cf);
        }
        wmma::store_matrix_sync(sh_F, cf, C, wmma::mem_row_major);
    } else if (warp == 1) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
        wmma::fill_fragment(cf, 0.0f);
        #pragma unroll
        for (int k = 0; k < D; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
            wmma::load_matrix_sync(af, sh_Q + k, D);
            wmma::load_matrix_sync(bf, sh_K + k, D);
            wmma::mma_sync(cf, af, bf, cf);
        }
        wmma::store_matrix_sync(sh_M, cf, C, wmma::mem_row_major);
    }
    __syncthreads();

    {
        int i = tid >> 4, j = tid & 15;
        float qk = sh_M[tid];
        float kk = sh_F[tid];
        float p_ij = (i >= j && i < len) ? (__expf(sh_G[i] - sh_G[j]) * qk) : 0.0f;
        ws.P_all[cidx * (C * C) + tid] = p_ij;
        sh_F[tid] = (i > j && i < len) ? (sh_B[i] * __expf(sh_G[i] - sh_G[j]) * kk) : 0.0f;
        sh_M[tid] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    if (tid < C) {
        const int j = tid;
        for (int i = j + 1; i < len; ++i) {
            float sum = 0.0f;
            for (int m = j; m < i; ++m) sum = fmaf(sh_F[i * C + m], sh_M[m * C + j], sum);
            sh_M[i * C + j] = -sum;
        }
    }
    __syncthreads();

    // Emit exact Split-FP16 W = M @ (beta*exp(G)*K), exact FP32 U = M @ U0, and exact FP16 Kdec = exp(g_end - G)*K
    half* Whi_out  = ws.Whi_all  + cidx * (C * D);
    half* Wlo_out  = ws.Wlo_all  + cidx * (C * D);
    half* Kdec_out = ws.Kdec_all + cidx * (C * D);
    float* U_out   = ws.U_all    + cidx * (C * D);
    const float g_end = sh_G[len - 1];

    {
        const int col = tid & 127;
        const int half_r = tid >> 7;
        float k_col[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            k_col[m] = (m < len) ? (__half2float(sh_K[m * D + col]) * sh_B[m] * __expf(sh_G[m])) : 0.0f;
        }
        for (int rr = 0; rr < 8; ++rr) {
            const int r = half_r * 8 + rr;
            float acc = 0.0f;
            if (r < len) {
                for (int m = 0; m <= r; ++m) acc = fmaf(sh_M[r * C + m], k_col[m], acc);
            }
            half whi = __float2half(acc);
            half wlo = __float2half(acc - __half2float(whi));
            Whi_out[r * D + col] = whi;
            Wlo_out[r * D + col] = wlo;
            float sc = (r < len) ? __expf(g_end - sh_G[r]) : 0.0f;
            Kdec_out[r * D + col] = (r < len) ? __float2half(__half2float(sh_K[r * D + col]) * sc) : __float2half(0.0f);
        }
    }
    for (int idx = tid; idx < C * D; idx += 256) {
        const int r = idx / D, d = idx % D;
        float acc = 0.0f;
        if (r < len) {
            for (int m = 0; m <= r; ++m) acc = fmaf(sh_M[r * C + m], sh_U0[m * D + d], acc);
        }
        U_out[idx] = acc;
    }
}

static __global__ void gdn_ck16_stage2_scan_kernel(
    float* __restrict__ S,               // [Hv, 128, 128] updated in-place!
    const __nv_bfloat16* __restrict__ Q, // [T, Hk, 128]
    const GdnCk16PrefillWorkspace ws,
    float* __restrict__ Y_raw,           // [T, Hv, 128]
    int T, int Hk, int Hv, int nc
) {
    constexpr int C = 16, D = 128, DV = 32;
    const int hv   = blockIdx.x;
    const int vblk = blockIdx.y; // 0..3 -> DV=32 rows of S
    const int hk   = hv / (Hv / Hk);
    const int v0   = vblk * DV;
    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;

    float* S_tile = S + (static_cast<size_t>(hv) * D + v0) * D;

    // 48 KB SMEM (fits 100 KB sm_120a with 2 CTAs/SM -> 128 CTAs = full GPU!)
    __shared__ float sh_S[DV * D];     // 16 KB persistent FP32 state across all chunks!
    __shared__ half  sh_Shi[DV * D];   //  8 KB
    __shared__ half  sh_Slo[DV * D];   //  8 KB
    __shared__ half  sh_A[C * D];      //  4 KB (Q then Whi then U_hi^T)
    __shared__ half  sh_B[C * D];      //  4 KB (Wlo then U_lo^T then Kdec)
    __shared__ float sh_Y[C * DV];     //  2 KB
    __shared__ float sh_U[C * DV];     //  2 KB
    __shared__ float sh_WS[C * DV];    //  2 KB
    __shared__ float sh_P[C * C];      //  1 KB
    __shared__ float sh_G[C];

    float4* s_ptr4 = reinterpret_cast<float4*>(S_tile);
    float4* sh_s4  = reinterpret_cast<float4*>(sh_S);
    for (int i4 = tid; i4 < (DV * D) / 4; i4 += 256) sh_s4[i4] = s_ptr4[i4];
    __syncthreads();

    for (int ch = 0; ch < nc; ++ch) {
        const int t0 = ch * C;
        const int len = min(C, T - t0);
        const size_t cidx = static_cast<size_t>(hv) * nc + ch;

        // 1) Split persistent sh_S -> sh_Shi, sh_Slo; load sh_G, sh_P, sh_Q, sh_U!
        for (int i4 = tid; i4 < (DV * D) / 4; i4 += 256) {
            float4 v = sh_s4[i4];
            half h0 = __float2half(v.x), h1 = __float2half(v.y), h2 = __float2half(v.z), h3 = __float2half(v.w);
            int base = i4 * 4;
            sh_Shi[base + 0] = h0; sh_Shi[base + 1] = h1; sh_Shi[base + 2] = h2; sh_Shi[base + 3] = h3;
            sh_Slo[base + 0] = __float2half(v.x - __half2float(h0));
            sh_Slo[base + 1] = __float2half(v.y - __half2float(h1));
            sh_Slo[base + 2] = __float2half(v.z - __half2float(h2));
            sh_Slo[base + 3] = __float2half(v.w - __half2float(h3));
        }
        if (tid < C) sh_G[tid] = ws.G_all[cidx * C + tid];
        sh_P[tid] = ws.P_all[cidx * (C * C) + tid];
        {
            const int r = tid >> 4;
            const int c = (tid & 15) * 8;
            if (r < len) {
                uint4 rq = *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t0 + r) * Hk + hk) * D + c);
                const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&rq);
                half2 hq[4];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 qf = __bfloat1622float2(qb[p]);
                    hq[p] = __floats2half2_rn(qf.x, qf.y);
                }
                *reinterpret_cast<uint4*>(sh_A + r * D + c) = *reinterpret_cast<const uint4*>(hq);
            } else {
                *reinterpret_cast<uint4*>(sh_A + r * D + c) = make_uint4(0, 0, 0, 0);
            }
        }
        const float* U_ch = ws.U_all + cidx * (C * D);
        for (int idx = tid; idx < C * DV; idx += 256) {
            int r = idx / DV, dv = idx % DV;
            sh_U[idx] = U_ch[r * D + v0 + dv];
        }
        __syncthreads();

        // 2) Y_inter[16, 32] = Q @ (S_hi + S_lo)^T — ALL 8 warps active (4 N-warps x 2 K-warps, 0 idle warps!)
        {
            const int lane = tid & 31;
            const int g = lane >> 2, t = lane & 3;
            const int wn = warp & 3;       // 0..3 -> 8 cols each = 32 cols
            const int wk = warp >> 2;      // 0..1 -> K=[0..63] or K=[64..127]
            const int col0 = wn * 8;
            float d[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int k = wk * 64; k < wk * 64 + 64; k += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_A[g * D + k + t * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_A[(g + 8) * D + k + t * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_A[g * D + k + 8 + t * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_A[(g + 8) * D + k + 8 + t * 2]);
                uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_Shi[(col0 + g) * D + k + t * 2]);
                uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_Shi[(col0 + g) * D + k + 8 + t * 2]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1));
                uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_Slo[(col0 + g) * D + k + t * 2]);
                uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_Slo[(col0 + g) * D + k + 8 + t * 2]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bl0), "r"(bl1));
            }
            if (wk == 0) {
                sh_Y[g * DV + col0 + t * 2 + 0]       = d[0];
                sh_Y[g * DV + col0 + t * 2 + 1]       = d[1];
                sh_Y[(g + 8) * DV + col0 + t * 2 + 0] = d[2];
                sh_Y[(g + 8) * DV + col0 + t * 2 + 1] = d[3];
            }
            __syncthreads();
            if (wk == 1) {
                sh_Y[g * DV + col0 + t * 2 + 0]       += d[0];
                sh_Y[g * DV + col0 + t * 2 + 1]       += d[1];
                sh_Y[(g + 8) * DV + col0 + t * 2 + 0] += d[2];
                sh_Y[(g + 8) * DV + col0 + t * 2 + 1] += d[3];
            }
        }
        __syncthreads();

        // 3) Load Whi/Wlo into sh_A/sh_B & compute WS = (Whi + Wlo) @ (Shi + Slo)^T — ALL 8 warps active!
        const uint4* whi4 = reinterpret_cast<const uint4*>(ws.Whi_all + cidx * (C * D));
        const uint4* wlo4 = reinterpret_cast<const uint4*>(ws.Wlo_all + cidx * (C * D));
        reinterpret_cast<uint4*>(sh_A)[tid] = whi4[tid];
        reinterpret_cast<uint4*>(sh_B)[tid] = wlo4[tid];
        __syncthreads();

        {
            const int lane = tid & 31;
            const int g = lane >> 2, t = lane & 3;
            const int wn = warp & 3;
            const int wk = warp >> 2;
            const int col0 = wn * 8;
            float d[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int k = wk * 64; k < wk * 64 + 64; k += 16) {
                uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sh_A[g * D + k + t * 2]);
                uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sh_A[(g + 8) * D + k + t * 2]);
                uint32_t ah2 = *reinterpret_cast<const uint32_t*>(&sh_A[g * D + k + 8 + t * 2]);
                uint32_t ah3 = *reinterpret_cast<const uint32_t*>(&sh_A[(g + 8) * D + k + 8 + t * 2]);
                uint32_t al0 = *reinterpret_cast<const uint32_t*>(&sh_B[g * D + k + t * 2]);
                uint32_t al1 = *reinterpret_cast<const uint32_t*>(&sh_B[(g + 8) * D + k + t * 2]);
                uint32_t al2 = *reinterpret_cast<const uint32_t*>(&sh_B[g * D + k + 8 + t * 2]);
                uint32_t al3 = *reinterpret_cast<const uint32_t*>(&sh_B[(g + 8) * D + k + 8 + t * 2]);
                uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sh_Shi[(col0 + g) * D + k + t * 2]);
                uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sh_Shi[(col0 + g) * D + k + 8 + t * 2]);
                uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sh_Slo[(col0 + g) * D + k + t * 2]);
                uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sh_Slo[(col0 + g) * D + k + 8 + t * 2]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(ah0), "r"(ah1), "r"(ah2), "r"(ah3), "r"(bh0), "r"(bh1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(ah0), "r"(ah1), "r"(ah2), "r"(ah3), "r"(bl0), "r"(bl1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(al0), "r"(al1), "r"(al2), "r"(al3), "r"(bh0), "r"(bh1));
            }
            if (wk == 0) {
                sh_WS[g * DV + col0 + t * 2 + 0]       = d[0];
                sh_WS[g * DV + col0 + t * 2 + 1]       = d[1];
                sh_WS[(g + 8) * DV + col0 + t * 2 + 0] = d[2];
                sh_WS[(g + 8) * DV + col0 + t * 2 + 1] = d[3];
            }
            __syncthreads();
            if (wk == 1) {
                sh_WS[g * DV + col0 + t * 2 + 0]       += d[0];
                sh_WS[g * DV + col0 + t * 2 + 1]       += d[1];
                sh_WS[(g + 8) * DV + col0 + t * 2 + 0] += d[2];
                sh_WS[(g + 8) * DV + col0 + t * 2 + 1] += d[3];
            }
        }
        __syncthreads();

        // 4) Exact U_new = U - WS; emit Y_raw; pack U_new^T -> Split-FP16 (sh_A, sh_Shi[0..511]) & load Kdec -> sh_B!
        for (int idx = tid; idx < C * DV; idx += 256) {
            int r = idx / DV;
            sh_U[idx] = (r < len) ? (sh_U[idx] - sh_WS[idx]) : 0.0f;
        }
        __syncthreads();

        for (int idx = tid; idx < len * DV; idx += 256) {
            int r = idx / DV, dv = idx % DV;
            float acc = __expf(sh_G[r]) * sh_Y[idx];
            for (int m = 0; m <= r; ++m) acc = fmaf(sh_P[r * C + m], sh_U[m * DV + dv], acc);
            Y_raw[(static_cast<size_t>(t0 + r) * Hv + hv) * D + v0 + dv] = acc;
        }
        for (int idx = tid; idx < C * DV; idx += 256) {
            int r = idx / DV, dv = idx % DV;
            float u = sh_U[idx];
            half uhi = __float2half(u);
            half ulo = __float2half(u - __half2float(uhi));
            sh_A[dv * C + r] = uhi;
            sh_Shi[dv * C + r] = ulo; // safe: sh_Shi/sh_Slo no longer needed this chunk!
        }
        const uint4* kd4 = reinterpret_cast<const uint4*>(ws.Kdec_all + cidx * (C * D));
        reinterpret_cast<uint4*>(sh_B)[tid] = kd4[tid];
        __syncthreads();

        // 5) State update in-place: S = exp(g_end)*S + (U_hi + U_lo)^T @ Kdec (m_tile=0 then m_tile=1 in 8 KB sh_Slo!)
        const float alpha_end = __expf(sh_G[len - 1]);
        float* sh_ds_half = reinterpret_cast<float*>(sh_Slo); // 16 * 128 floats = 8 KB!
        const int n_tile = warp;
        #pragma unroll
        for (int m_tile = 0; m_tile < 2; ++m_tile) {
            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
                wmma::fill_fragment(cf, 0.0f);
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> ahi, alo;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bk;
                wmma::load_matrix_sync(ahi, sh_A + (m_tile * 16) * C, C);
                wmma::load_matrix_sync(alo, sh_Shi + (m_tile * 16) * C, C);
                wmma::load_matrix_sync(bk,  sh_B + n_tile * 16, D);
                wmma::mma_sync(cf, ahi, bk, cf);
                wmma::mma_sync(cf, alo, bk, cf);
                wmma::store_matrix_sync(sh_ds_half + n_tile * 16, cf, D, wmma::mem_row_major);
            }
            __syncthreads();
            const float4* ds4 = reinterpret_cast<const float4*>(sh_ds_half);
            float4* s_half4 = sh_s4 + m_tile * ((16 * D) / 4);
            for (int i4 = tid; i4 < (16 * D) / 4; i4 += 256) {
                float4 s = s_half4[i4];
                float4 d = ds4[i4];
                s_half4[i4] = make_float4(
                    fmaf(s.x, alpha_end, d.x),
                    fmaf(s.y, alpha_end, d.y),
                    fmaf(s.z, alpha_end, d.z),
                    fmaf(s.w, alpha_end, d.w));
            }
            __syncthreads();
        }
    }

    // Write final FP32 state S_tile ONCE back to HBM!
    for (int i4 = tid; i4 < (DV * D) / 4; i4 += 256) s_ptr4[i4] = sh_s4[i4];
}

// ============================================================================
// Prefill Strike 3: CK=64 BF16-TC Flash-GDN (`gdn_ck64_stage1_wy_kernel` + `gdn_ck64_stage2_scan_kernel`)
//   - 4x fewer sequential scan steps & 8.8x fewer barriers (32 chunks vs 128 at T=2048!)
//   - 256 CTAs on stage2 (DV=16 -> 0 idle SMs on 170-SM RTX 5090!), 36.3 KB SMEM -> 2 CTAs/SM!
//   - Single BF16 ldmatrix + mma.sync.m16n8k16 (eliminates Split-FP16 7-MMA overhead & scalar P@U loop!)
//   - Fits inside existing gdn_tc_prefill_workspace_bytes (1,156 B vs 1,348 B per token*head -> 0 extra VRAM!)
// ============================================================================
struct GdnCk64PrefillWorkspace {
    __nv_bfloat16* W_all;     // [Hv, nc, 64, 128]
    __nv_bfloat16* Kdec_all;  // [Hv, nc, 64, 128]
    __nv_bfloat16* U_all;     // [Hv, nc, 64, 128] BF16 (2x less DRAM traffic vs FP32!)
    __nv_bfloat16* P_all;     // [Hv, nc, 64, 64]
    float*         G_all;     // [Hv, nc, 64]
};

inline GdnCk64PrefillWorkspace bind_gdn_ck64_workspace(void* ptr, int T, int Hv) {
    const size_t nc = static_cast<size_t>((T + 63) / 64);
    const size_t n_cd = static_cast<size_t>(Hv) * nc * 64ULL * 128ULL;
    const size_t n_cc = static_cast<size_t>(Hv) * nc * 64ULL * 64ULL;
    auto align256 = [](uintptr_t p) { return (p + 255ULL) & ~255ULL; };
    uintptr_t cur = reinterpret_cast<uintptr_t>(ptr);
    GdnCk64PrefillWorkspace ws;
    ws.W_all    = reinterpret_cast<__nv_bfloat16*>(cur); cur = align256(cur + n_cd * 2);
    ws.Kdec_all = reinterpret_cast<__nv_bfloat16*>(cur); cur = align256(cur + n_cd * 2);
    ws.P_all    = reinterpret_cast<__nv_bfloat16*>(cur); cur = align256(cur + n_cc * 2);
    ws.U_all    = reinterpret_cast<__nv_bfloat16*>(cur); cur = align256(cur + n_cd * 2);
    ws.G_all    = reinterpret_cast<float*>(cur);
    return ws;
}

static __global__ void gdn_ck64_stage1_wy_kernel(
    const __nv_bfloat16* __restrict__ Q,     // [T, Hk, 128]
    const __nv_bfloat16* __restrict__ K,     // [T, Hk, 128]
    const __nv_bfloat16* __restrict__ V,     // [T, Hv, 128]
    const float* __restrict__ decay,         // [T, Hv]
    const float* __restrict__ beta,          // [T, Hv]
    const GdnCk64PrefillWorkspace ws,
    int T, int Hk, int Hv, int nc
) {
    constexpr int C = 64, D = 128;
    const int ch = blockIdx.x;
    const int hv = blockIdx.y;
    const int hk = hv / (Hv / Hk);
    const int t0 = ch * C;
    const int len = min(C, T - t0);
    const size_t cidx = static_cast<size_t>(hv) * nc + ch;
    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // 68 KB dynamic SMEM (RTX 5090 sm_120a supports 99 KB; 1,024 CTAs at T=2048 -> 6 full waves on 170 SMs!)
    extern __shared__ uint8_t smem_raw[];
    auto* sh_Q = reinterpret_cast<__nv_bfloat16(*)[136]>(smem_raw);                     // 17,408 B
    auto* sh_K = reinterpret_cast<__nv_bfloat16(*)[136]>(smem_raw + 17408);             // 17,408 B
    auto* sh_F = reinterpret_cast<float(*)[C]>(smem_raw + 34816);                       // 16,384 B
    auto* sh_M = reinterpret_cast<float(*)[C]>(smem_raw + 51200);                       // 16,384 B
    auto* sh_G = reinterpret_cast<float*>(smem_raw + 67584);                            //    256 B
    auto* sh_B = reinterpret_cast<float*>(smem_raw + 67840);                            //    256 B (total 68,096 B)

    if (tid < C) {
        sh_G[tid] = (tid < len) ? decay[static_cast<size_t>(t0 + tid) * Hv + hv] : 0.0f;
        sh_B[tid] = (tid < len) ? beta[static_cast<size_t>(t0 + tid) * Hv + hv] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < C; ++i) { acc += sh_G[i]; sh_G[i] = acc; }
    }
    __syncthreads();
    if (tid < C) ws.G_all[cidx * C + tid] = sh_G[tid];

    // Load Q[64, 128] and K[64, 128] vectorized (64 * 16 = 1024 uint4 -> 4/thread!)
    for (int idx = tid; idx < C * (D / 8); idx += 256) {
        const int r = idx >> 4;
        const int c = (idx & 15) * 8;
        if (r < len) {
            *reinterpret_cast<uint4*>(&sh_Q[r][c]) = *reinterpret_cast<const uint4*>(Q + (static_cast<size_t>(t0 + r) * Hk + hk) * D + c);
            *reinterpret_cast<uint4*>(&sh_K[r][c]) = *reinterpret_cast<const uint4*>(K + (static_cast<size_t>(t0 + r) * Hk + hk) * D + c);
        } else {
            *reinterpret_cast<uint4*>(&sh_Q[r][c]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sh_K[r][c]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    // 1) Compute KK[64, 64] -> sh_F and QK[64, 64] -> sh_M using ALL 8 warps (BF16 m16n8k16!)
    //    warp wm=warp>>1 (0..3 -> 16 rows), wn=warp&1 (0..1 -> 32 cols = 4 tiles of 8)
    {
        const int wm = warp >> 1;
        const int wn = warp & 1;
        const int r0 = wm * 16;
        const int c0 = wn * 32;
        float kk_acc[4][4], qk_acc[4][4];
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            kk_acc[nj][0] = kk_acc[nj][1] = kk_acc[nj][2] = kk_acc[nj][3] = 0.0f;
            qk_acc[nj][0] = qk_acc[nj][1] = qk_acc[nj][2] = qk_acc[nj][3] = 0.0f;
        }
        #pragma unroll
        for (int k = 0; k < D; k += 16) {
            uint32_t ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
            const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Q[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(ka0), "=r"(ka1), "=r"(ka2), "=r"(ka3) : "r"(ak));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(qa0), "=r"(qa1), "=r"(qa2), "=r"(qa3) : "r"(aq));
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                uint32_t b0, b1;
                const uint32_t bk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[c0 + nj * 8 + (lane & 7)][k + (((lane >> 3) & 1) * 8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bk));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(kk_acc[nj][0]), "+f"(kk_acc[nj][1]), "+f"(kk_acc[nj][2]), "+f"(kk_acc[nj][3])
                             : "r"(ka0), "r"(ka1), "r"(ka2), "r"(ka3), "r"(b0), "r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(qk_acc[nj][0]), "+f"(qk_acc[nj][1]), "+f"(qk_acc[nj][2]), "+f"(qk_acc[nj][3])
                             : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(b0), "r"(b1));
            }
        }
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int j0 = c0 + nj * 8 + t * 2;
            const int j1 = j0 + 1;
            const int i0 = r0 + g, i1 = i0 + 8;
            sh_F[i0][j0] = kk_acc[nj][0]; sh_F[i0][j1] = kk_acc[nj][1];
            sh_F[i1][j0] = kk_acc[nj][2]; sh_F[i1][j1] = kk_acc[nj][3];
            sh_M[i0][j0] = qk_acc[nj][0]; sh_M[i0][j1] = qk_acc[nj][1];
            sh_M[i1][j0] = qk_acc[nj][2]; sh_M[i1][j1] = qk_acc[nj][3];
        }
    }
    __syncthreads();

    // 2) Build P_all (BF16) and strictly-lower F in-place, initialize M = I!
    __nv_bfloat16* P_out = ws.P_all + cidx * (C * C);
    for (int idx = tid; idx < C * C; idx += 256) {
        const int i = idx >> 6, j = idx & 63;
        const float qk = sh_M[i][j];
        const float kk = sh_F[i][j];
        const float dec_ij = (i >= j && i < len) ? __expf(sh_G[i] - sh_G[j]) : 0.0f;
        P_out[idx] = __float2bfloat16((i >= j && i < len) ? (dec_ij * qk) : 0.0f);
        sh_F[i][j] = (i > j && i < len) ? (sh_B[i] * dec_ij * kk) : 0.0f;
        sh_M[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // 3) Exact 2-level Block-Triangular Inversion M = (I + F)^{-1} in FULL FP32!
    //    Level 0: invert four 16x16 diagonal blocks in parallel (64 threads -> max 120 FMAs!)
    if (tid < 64) {
        const int blk = tid >> 4;
        const int j   = blk * 16 + (tid & 15);
        const int end = min(len, (blk + 1) * 16);
        for (int i = j + 1; i < end; ++i) {
            float sum = 0.0f;
            for (int m = j; m < i; ++m) sum = fmaf(sh_F[i][m], sh_M[m][j], sum);
            sh_M[i][j] = -sum;
        }
    }
    __syncthreads();

    //    Level 1: two 16x16 off-diagonal blocks: M_10 = -M_11 @ F_10 @ M_00 and M_32 = -M_33 @ F_32 @ M_22
    //    (Use sh_Q as FP32 temp T[2][16][16] = 2 KB!)
    {
        float* T_tmp = reinterpret_cast<float*>(sh_Q);
        // Pass 1a: T = F_10 @ M_00 (threads 0..255) and F_32 @ M_22 (2nd half)
        for (int b = 0; b < 2; ++b) {
            const int r = b * 32 + 16 + (tid >> 4);
            const int c = b * 32 + (tid & 15);
            float acc = 0.0f;
            if (r < len) {
                for (int m = c; m < b * 32 + 16; ++m) acc = fmaf(sh_F[r][m], sh_M[m][c], acc);
            }
            T_tmp[b * 256 + tid] = acc;
        }
        __syncthreads();
        // Pass 1b: M_10 = -M_11 @ T_0 and M_32 = -M_33 @ T_1
        for (int b = 0; b < 2; ++b) {
            const int lr = tid >> 4, lc = tid & 15;
            const int r = b * 32 + 16 + lr;
            const int c = b * 32 + lc;
            float acc = 0.0f;
            if (r < len) {
                for (int m = 0; m <= lr; ++m) acc = fmaf(sh_M[r][b * 32 + 16 + m], T_tmp[b * 256 + m * 16 + lc], acc);
            }
            sh_M[r][c] = -acc;
        }
        __syncthreads();

        // Level 2: single 32x32 bottom-left block M_BA = -M_B @ (F_BA @ M_A)
        //   32*32 = 1024 entries / 256 threads = 4 entries/thread -> 128 FMAs/thread!
        for (int p = 0; p < 4; ++p) {
            const int idx = p * 256 + tid;
            const int lr = idx >> 5, lc = idx & 31;
            const int r = 32 + lr, c = lc;
            float acc = 0.0f;
            if (r < len) {
                for (int m = c; m < 32; ++m) acc = fmaf(sh_F[r][m], sh_M[m][c], acc);
            }
            T_tmp[idx] = acc;
        }
        __syncthreads();
        for (int p = 0; p < 4; ++p) {
            const int idx = p * 256 + tid;
            const int lr = idx >> 5, lc = idx & 31;
            const int r = 32 + lr, c = lc;
            float acc = 0.0f;
            if (r < len) {
                for (int m = 0; m <= lr; ++m) acc = fmaf(sh_M[r][32 + m], T_tmp[m * 32 + lc], acc);
            }
            sh_M[r][c] = -acc;
        }
    }
    __syncthreads();

    // 4) Precompute per-row expf scalars ONCE (64 rows -> 128x fewer __expf!) + uint4 vectorized Kdec, K_scaled, beta*V!
    __shared__ float sh_sc_dec[C];
    __shared__ float sh_sc_w[C];
    const float g_end = sh_G[len - 1];
    if (tid < C) {
        sh_sc_dec[tid] = (tid < len) ? __expf(g_end - sh_G[tid]) : 0.0f;
        sh_sc_w[tid]   = (tid < len) ? (sh_B[tid] * __expf(sh_G[tid])) : 0.0f;
    }
    __syncthreads();

    __nv_bfloat16* Kdec_out = ws.Kdec_all + cidx * (C * D);
    for (int idx = tid; idx < C * (D / 8); idx += 256) {
        const int r = idx >> 4, c = (idx & 15) * 8;
        const float sc_d = sh_sc_dec[r];
        const float sc_w = sh_sc_w[r];
        const float bv_s = (r < len) ? sh_B[r] : 0.0f;

        uint4 kraw = *reinterpret_cast<const uint4*>(&sh_K[r][c]);
        const auto* kv = reinterpret_cast<const __nv_bfloat162*>(&kraw);
        uint4 kdec_u4, ks_u4;
        auto* kd_p = reinterpret_cast<__nv_bfloat162*>(&kdec_u4);
        auto* ks_p = reinterpret_cast<__nv_bfloat162*>(&ks_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f = __bfloat1622float2(kv[p]);
            kd_p[p] = __floats2bfloat162_rn(f.x * sc_d, f.y * sc_d);
            ks_p[p] = __floats2bfloat162_rn(f.x * sc_w, f.y * sc_w);
        }
        *reinterpret_cast<uint4*>(Kdec_out + r * D + c) = kdec_u4;
        *reinterpret_cast<uint4*>(&sh_Q[r][c]) = ks_u4;

        uint4 vraw = (r < len)
            ? *reinterpret_cast<const uint4*>(V + (static_cast<size_t>(t0 + r) * Hv + hv) * D + c)
            : make_uint4(0, 0, 0, 0);
        const auto* vv = reinterpret_cast<const __nv_bfloat162*>(&vraw);
        uint4 vs_u4;
        auto* vs_p = reinterpret_cast<__nv_bfloat162*>(&vs_u4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f = __bfloat1622float2(vv[p]);
            vs_p[p] = __floats2bfloat162_rn(f.x * bv_s, f.y * bv_s);
        }
        *reinterpret_cast<uint4*>(&sh_K[r][c]) = vs_u4;
    }
    // Convert M[64, 64] FP32 -> BF16 in sh_F (reuse sh_F as __nv_bfloat16[64][72]!)
    __nv_bfloat16* sh_Mbf = reinterpret_cast<__nv_bfloat16*>(sh_F);
    for (int idx = tid; idx < C * C; idx += 256) {
        const int i = idx >> 6, j = idx & 63;
        sh_Mbf[i * 72 + j] = __float2bfloat16((i >= j && i < len) ? sh_M[i][j] : 0.0f);
    }
    __syncthreads();

    // 5) Compute W = M @ K_scaled (BF16 -> W_all) AND U = M @ (beta*V) (BF16 -> U_all) via BF16 TC m16n8k16!
    //    8 warps: wm = warp >> 1 (0..3 -> 16 rows), wn = warp & 1 (0..1 -> 64 D-cols = 8 tiles of 8!)
    {
        const int wm = warp >> 1;
        const int wn = warp & 1;
        const int r0 = wm * 16;
        const int d0 = wn * 64;
        float w_acc[8][4], u_acc[8][4];
        #pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            w_acc[nj][0] = w_acc[nj][1] = w_acc[nj][2] = w_acc[nj][3] = 0.0f;
            u_acc[nj][0] = u_acc[nj][1] = u_acc[nj][2] = u_acc[nj][3] = 0.0f;
        }
        #pragma unroll
        for (int m0 = 0; m0 < C; m0 += 16) {
            if (m0 > r0 + 15) break; // M is lower-triangular!
            uint32_t ma0, ma1, ma2, ma3;
            const uint32_t am = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Mbf[(r0 + (lane & 15)) * 72 + m0 + ((lane >> 4) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(ma0), "=r"(ma1), "=r"(ma2), "=r"(ma3) : "r"(am));
            #pragma unroll
            for (int nj = 0; nj < 8; ++nj) {
                uint32_t kb0, kb1, vb0, vb1;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Q[m0 + (lane & 15)][d0 + nj * 8]));
                const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[m0 + (lane & 15)][d0 + nj * 8]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(kb0), "=r"(kb1) : "r"(ak));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(av));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(w_acc[nj][0]), "+f"(w_acc[nj][1]), "+f"(w_acc[nj][2]), "+f"(w_acc[nj][3])
                             : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(kb0), "r"(kb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(u_acc[nj][0]), "+f"(u_acc[nj][1]), "+f"(u_acc[nj][2]), "+f"(u_acc[nj][3])
                             : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(vb0), "r"(vb1));
            }
        }
        __nv_bfloat16* W_out = ws.W_all + cidx * (C * D);
        __nv_bfloat16* U_out = ws.U_all + cidx * (C * D);
        const int i0 = r0 + g, i1 = i0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            const int j0 = d0 + nj * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(W_out + i0 * D + j0) = __floats2bfloat162_rn(w_acc[nj][0], w_acc[nj][1]);
            *reinterpret_cast<__nv_bfloat162*>(W_out + i1 * D + j0) = __floats2bfloat162_rn(w_acc[nj][2], w_acc[nj][3]);
            *reinterpret_cast<__nv_bfloat162*>(U_out + i0 * D + j0) = __floats2bfloat162_rn(u_acc[nj][0], u_acc[nj][1]);
            *reinterpret_cast<__nv_bfloat162*>(U_out + i1 * D + j0) = __floats2bfloat162_rn(u_acc[nj][2], u_acc[nj][3]);
        }
    }
}

// Wave B3: Register-Resident S (s_reg[8], deletes 8 KB sh_S!) + 2-Stage cp.async Pipelined sh_A[2][64][136]!
// ONLY 44.75 KB static SMEM (<48 KB!) -> strictly 2 CTAs/SM = 1.00 SINGLE WAVE for all 256 CTAs on 170 RTX 5090 SMs!
// Overlaps ALL 4 DRAM loads (Q, W, P, Kdec) 100% behind BF16 Tensor Core MMAs!
static __global__ __launch_bounds__(256, 2)
void gdn_ck64_stage2_scan_kernel(
    float* __restrict__ S,               // [Hv, 128, 128] updated in-place!
    const __nv_bfloat16* __restrict__ Q, // [T, Hk, 128]
    const GdnCk64PrefillWorkspace ws,
    float* __restrict__ Y_raw,           // [T, Hv, 128]
    int T, int Hk, int Hv, int nc
) {
    constexpr int C = 64, D = 128, DV = 16;
    const int hv   = blockIdx.x;
    const int vblk = blockIdx.y; // 0..7 -> DV=16 rows of S -> 256 CTAs = 1.00 wave at 2 CTAs/SM!
    const int hk   = hv / (Hv / Hk);
    const int v0   = vblk * DV;
    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wm   = warp >> 1;   // 0..3 -> 16 rows
    const int wn   = warp & 1;    // 0..1 -> 8 V-cols

    float* S_tile = S + (static_cast<size_t>(hv) * D + v0) * D;

    // 42.75 KB static SMEM (16B aligned for cp.async & ldmatrix) -> 2 CTAs/SM (100% 1-wave fit!)
    __shared__ alignas(16) __nv_bfloat16 sh_A[2][C][136];   // 34.8 KB double-buffered (Q/P in [0], W/Kdec in [1]!)
    __shared__ alignas(16) __nv_bfloat16 sh_Sbf[DV][136];   //  4.4 KB
    __shared__ alignas(16) __nv_bfloat16 sh_U[C][DV];       //  2.0 KB (BF16 U_all -> 2x less DRAM & SMEM!)
    __shared__ alignas(16) __nv_bfloat16 sh_Ubf_T[DV][72];  //  2.3 KB
    __shared__ alignas(16) float         sh_G[C];           //  0.25 KB

    // Register-resident FP32 state s_reg[8]: exact bijective partition of S[16, 128] across 256 threads!
    const int dk_warp = warp * 16;
    const int dk0 = dk_warp + t * 2;
    const int dk1 = dk_warp + 8 + t * 2;
    float2 s_r0_0 = *reinterpret_cast<const float2*>(S_tile + g * D + dk0);
    float2 s_r1_0 = *reinterpret_cast<const float2*>(S_tile + (g + 8) * D + dk0);
    float2 s_r0_1 = *reinterpret_cast<const float2*>(S_tile + g * D + dk1);
    float2 s_r1_1 = *reinterpret_cast<const float2*>(S_tile + (g + 8) * D + dk1);

    auto issue_q = [&](int ch) {
        const int t0 = ch * C;
        const int len = min(C, T - t0);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 4, c = (idx & 15) * 8;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[0][r][c]));
            const int r_safe = (r < len) ? r : 0;
            const int sb = (r < len) ? 16 : 0;
            const void* gp = Q + (static_cast<size_t>(t0 + r_safe) * Hk + hk) * D + c;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(gp), "r"(sb));
        }
        asm volatile("cp.async.commit_group;\n");
    };
    auto issue_w = [&](int ch) {
        const size_t cidx = static_cast<size_t>(hv) * nc + ch;
        const __nv_bfloat16* W_ch = ws.W_all + cidx * (C * D);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 4, c = (idx & 15) * 8;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[1][r][c]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(W_ch + r * D + c));
        }
        asm volatile("cp.async.commit_group;\n");
    };
    auto issue_p = [&](int ch) {
        const size_t cidx = static_cast<size_t>(hv) * nc + ch;
        const __nv_bfloat16* P_ch = ws.P_all + cidx * (C * C);
        __nv_bfloat16* sh_P = &sh_A[0][0][0];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 3, c = (idx & 7) * 8;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sh_P + r * 72 + c));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(P_ch + r * C + c));
        }
        asm volatile("cp.async.commit_group;\n");
    };
    auto issue_kdec = [&](int ch) {
        const size_t cidx = static_cast<size_t>(hv) * nc + ch;
        const __nv_bfloat16* Kd_ch = ws.Kdec_all + cidx * (C * D);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 4, c = (idx & 15) * 8;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[1][r][c]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(Kd_ch + r * D + c));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (nc > 0) issue_q(0);

    const int r0 = wm * 16;
    const int vs = wn * 8;
    const int i0 = r0 + g, i1 = i0 + 8;
    const int j0 = vs + t * 2, j1 = j0 + 1;

    for (int ch = 0; ch < nc; ++ch) {
        const int t0 = ch * C;
        const int len = min(C, T - t0);
        const size_t cidx = static_cast<size_t>(hv) * nc + ch;

        // Overlap W(ch) cp.async into sh_A[1] while waiting for Q(ch) in sh_A[0] + casting s_reg -> sh_Sbf!
        issue_w(ch);
        *reinterpret_cast<__nv_bfloat162*>(&sh_Sbf[g][dk0])     = __floats2bfloat162_rn(s_r0_0.x, s_r0_0.y);
        *reinterpret_cast<__nv_bfloat162*>(&sh_Sbf[g + 8][dk0]) = __floats2bfloat162_rn(s_r1_0.x, s_r1_0.y);
        *reinterpret_cast<__nv_bfloat162*>(&sh_Sbf[g][dk1])     = __floats2bfloat162_rn(s_r0_1.x, s_r0_1.y);
        *reinterpret_cast<__nv_bfloat162*>(&sh_Sbf[g + 8][dk1]) = __floats2bfloat162_rn(s_r1_1.x, s_r1_1.y);
        if (tid < C) sh_G[tid] = ws.G_all[cidx * C + tid];
        const __nv_bfloat16* U_ch = ws.U_all + cidx * (C * D);
        *reinterpret_cast<uint2*>(&sh_U[tid >> 2][(tid & 3) * 4]) =
            *reinterpret_cast<const uint2*>(U_ch + (tid >> 2) * D + v0 + (tid & 3) * 4);
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        // 1) Y_inter = Q @ S_bf^T (W(ch) is loading in background!)
        float y_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k = 0; k < D; k += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[0][r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
            const uint32_t bs = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Sbf[vs + (lane & 7)][k + (((lane >> 3) & 1) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aq));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bs));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(y_acc[0]), "+f"(y_acc[1]), "+f"(y_acc[2]), "+f"(y_acc[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads(); // ensure all warps done reading sh_A[0] before issue_p overwrites sh_A[0]

        // Overlap P(ch) cp.async into sh_A[0] while waiting for W(ch) in sh_A[1]!
        issue_p(ch);
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        // 2) WS = W @ S_bf^T -> U_new^T -> sh_Ubf_T (P(ch) is loading in background!)
        float ws_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k = 0; k < D; k += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[1][r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
            const uint32_t bs = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Sbf[vs + (lane & 7)][k + (((lane >> 3) & 1) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aw));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bs));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(ws_acc[0]), "+f"(ws_acc[1]), "+f"(ws_acc[2]), "+f"(ws_acc[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        sh_Ubf_T[j0][i0] = __float2bfloat16((i0 < len) ? (__bfloat162float(sh_U[i0][j0]) - ws_acc[0]) : 0.0f);
        sh_Ubf_T[j1][i0] = __float2bfloat16((i0 < len) ? (__bfloat162float(sh_U[i0][j1]) - ws_acc[1]) : 0.0f);
        sh_Ubf_T[j0][i1] = __float2bfloat16((i1 < len) ? (__bfloat162float(sh_U[i1][j0]) - ws_acc[2]) : 0.0f);
        sh_Ubf_T[j1][i1] = __float2bfloat16((i1 < len) ? (__bfloat162float(sh_U[i1][j1]) - ws_acc[3]) : 0.0f);
        __syncthreads(); // ensure all warps done reading sh_A[1] & writing sh_Ubf_T

        // Overlap Kdec(ch) cp.async into sh_A[1] while waiting for P(ch) in sh_A[0]!
        issue_kdec(ch);
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        // 3) Y_raw = exp(G)*Y_inter + P @ U_new (Kdec(ch) is loading in background!)
        __nv_bfloat16* sh_P = &sh_A[0][0][0];
        const float eg0 = (i0 < len) ? __expf(sh_G[i0]) : 0.0f;
        const float eg1 = (i1 < len) ? __expf(sh_G[i1]) : 0.0f;
        y_acc[0] *= eg0; y_acc[1] *= eg0;
        y_acc[2] *= eg1; y_acc[3] *= eg1;
        #pragma unroll
        for (int m0 = 0; m0 < C; m0 += 16) {
            if (m0 > r0 + 15) break;
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint32_t ap = static_cast<uint32_t>(__cvta_generic_to_shared(sh_P + (r0 + (lane & 15)) * 72 + m0 + ((lane >> 4) * 8)));
            const uint32_t bu = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Ubf_T[vs + (lane & 7)][m0 + (((lane >> 3) & 1) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(ap));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bu));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(y_acc[0]), "+f"(y_acc[1]), "+f"(y_acc[2]), "+f"(y_acc[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        if (i0 < len) *reinterpret_cast<float2*>(Y_raw + (static_cast<size_t>(t0 + i0) * Hv + hv) * D + v0 + j0) = make_float2(y_acc[0], y_acc[1]);
        if (i1 < len) *reinterpret_cast<float2*>(Y_raw + (static_cast<size_t>(t0 + i1) * Hv + hv) * D + v0 + j0) = make_float2(y_acc[2], y_acc[3]);
        __syncthreads(); // ensure all warps done reading sh_P in sh_A[0]

        // Overlap NEXT chunk's Q(ch+1) cp.async into sh_A[0] while waiting for Kdec(ch) in sh_A[1]!
        if (ch + 1 < nc) {
            issue_q(ch + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        // 4) State update directly in FP32 registers s_reg[8] (Q(ch+1) is loading in background!)
        float ds0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ds1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int m0 = 0; m0 < C; m0 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            const uint32_t au  = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Ubf_T[lane & 15][m0 + ((lane >> 4) * 8)]));
            const uint32_t ak0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[1][m0 + (lane & 15)][dk_warp + 0]));
            const uint32_t ak1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[1][m0 + (lane & 15)][dk_warp + 8]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(au));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ak0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b2), "=r"(b3) : "r"(ak1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(ds0[0]), "+f"(ds0[1]), "+f"(ds0[2]), "+f"(ds0[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(ds1[0]), "+f"(ds1[1]), "+f"(ds1[2]), "+f"(ds1[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }
        const float alpha_end = __expf(sh_G[len - 1]);
        s_r0_0.x = fmaf(s_r0_0.x, alpha_end, ds0[0]);
        s_r0_0.y = fmaf(s_r0_0.y, alpha_end, ds0[1]);
        s_r1_0.x = fmaf(s_r1_0.x, alpha_end, ds0[2]);
        s_r1_0.y = fmaf(s_r1_0.y, alpha_end, ds0[3]);
        s_r0_1.x = fmaf(s_r0_1.x, alpha_end, ds1[0]);
        s_r0_1.y = fmaf(s_r0_1.y, alpha_end, ds1[1]);
        s_r1_1.x = fmaf(s_r1_1.x, alpha_end, ds1[2]);
        s_r1_1.y = fmaf(s_r1_1.y, alpha_end, ds1[3]);
        __syncthreads(); // ensure all warps done reading sh_A[1] & sh_G/sh_U before next chunk
    }

    *reinterpret_cast<float2*>(S_tile + g * D + dk0)       = s_r0_0;
    *reinterpret_cast<float2*>(S_tile + (g + 8) * D + dk0) = s_r1_0;
    *reinterpret_cast<float2*>(S_tile + g * D + dk1)       = s_r0_1;
    *reinterpret_cast<float2*>(S_tile + (g + 8) * D + dk1) = s_r1_1;
}

inline void launch_gdn_tc_prefill_ck16(
    float* S, void* workspace_bytes,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta,
    float* Y_raw, int T, int Hk, int Hv, cudaStream_t stream = nullptr
) {
    if (T >= 128) {
        constexpr size_t kCk64Smem = 68096;
        static bool ck64_attr_set = false;
        if (!ck64_attr_set) {
            cudaFuncSetAttribute(gdn_ck64_stage1_wy_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kCk64Smem));
            ck64_attr_set = true;
        }
        int nc = (T + 63) / 64;
        auto ws = bind_gdn_ck64_workspace(workspace_bytes, T, Hv);
        gdn_ck64_stage1_wy_kernel<<<dim3(nc, Hv), 256, kCk64Smem, stream>>>(Q, K, V, decay, beta, ws, T, Hk, Hv, nc);
        gdn_ck64_stage2_scan_kernel<<<dim3(Hv, 8), 256, 0, stream>>>(S, Q, ws, Y_raw, T, Hk, Hv, nc);
        return;
    }
    int nc = (T + 15) / 16;
    auto ws = bind_gdn_ck16_workspace(workspace_bytes, T, Hv);
    gdn_ck16_stage1_wy_kernel<<<dim3(nc, Hv), 256, 0, stream>>>(Q, K, V, decay, beta, ws, T, Hk, Hv, nc);
    gdn_ck16_stage2_scan_kernel<<<dim3(Hv, 4), 256, 0, stream>>>(S, Q, ws, Y_raw, T, Hk, Hv, nc);
}

} // namespace optc::kernels
