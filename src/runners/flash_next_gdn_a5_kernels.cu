// Isolated sm_120a CUDA TU for Track A Rank 7 (A5): Flash-Next 125B GDN Prefill Parity Upgrade!
// Self-contained (uses `gdn_stage2_ws_a5.cuh`, zero Qwen4 TU coupling, zero LNK2005!).

#include "gdn_stage2_ws_a5.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace optc::fn_launch {

namespace {

static constexpr int kFnGdnD    = 128;
static constexpr int kFnGdnTsub = 2048;

static __global__ __launch_bounds__(128)
void fn_gdn_norm_sigmoid_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ Y_raw_bf16,
    const __half*        __restrict__ Z_in,
    const float*         __restrict__ norm_w,
    __half*              __restrict__ Y_out,
    int T, int Hv, float eps
) {
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int idx_th = static_cast<int>(blockIdx.x) * 4 + warp;
    if (idx_th >= T * Hv) return;

    const size_t base = static_cast<size_t>(idx_th) * kFnGdnD + lane * 4;
    const uint2 yraw  = *reinterpret_cast<const uint2*>(Y_raw_bf16 + base);
    const __nv_bfloat162* yb2 = reinterpret_cast<const __nv_bfloat162*>(&yraw);
    const float2 y0   = __bfloat1622float2(yb2[0]);
    const float2 y1   = __bfloat1622float2(yb2[1]);

    float ss = fmaf(y0.x, y0.x, fmaf(y0.y, y0.y, fmaf(y1.x, y1.x, y1.y * y1.y)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float4 gw    = *reinterpret_cast<const float4*>(norm_w + lane * 4);
    const uint2 zraw   = *reinterpret_cast<const uint2*>(Z_in + base);
    const __half2* zh2 = reinterpret_cast<const __half2*>(&zraw);
    const float2 z0    = __half22float2(zh2[0]);
    const float2 z1    = __half22float2(zh2[1]);

    auto sig = [](float z) -> float { return 1.0f / (1.0f + __expf(-z)); };
    const float r0 = (y0.x * inv * gw.x) * sig(z0.x);
    const float r1 = (y0.y * inv * gw.y) * sig(z0.y);
    const float r2 = (y1.x * inv * gw.z) * sig(z1.x);
    const float r3 = (y1.y * inv * gw.w) * sig(z1.y);

    uint2 oraw;
    __half2* oh2 = reinterpret_cast<__half2*>(&oraw);
    oh2[0] = __floats2half2_rn(r0, r1);
    oh2[1] = __floats2half2_rn(r2, r3);
    *reinterpret_cast<uint2*>(Y_out + base) = oraw;
}

// Wave F3-1b: Single-Chunk Read-Only A5 `ck64` Stage-2 Kernel for SAM Verify (`T <= 64`, `nc == 1`)!
//   - Reads `S_live` STRICTLY READ-ONLY -> eliminates the `108 MiB` (`226 MB` R+W) `S_live -> S_fork_stack` D2D copy!
//   - Skips `K` load, `K^T @ U_new` state update matmul, and `S` HBM writeback (`-113 MB` writes)!
//   - Uses `40.3 KB <= 48 KB` static SMEM (`2 CTAs/SM`, ZERO `cudaFuncSetAttribute`, `0 B` spills)!
static __global__ __launch_bounds__(256, 2)
void fn_gdn_ck64_stage2_ro_a5_kernel(
    const float* __restrict__ S_live,              // [Hv, 128, 128] READ-ONLY
    const __nv_bfloat16* __restrict__ Q,           // [T, Hk, 128]
    const kernels::gdn_a5::GdnCk64V2WsPod ws,      // nc == 1 Stage-1 WY buffers
    __nv_bfloat16* __restrict__ Y_raw_bf16,        // [T, Hv, 128]
    int T, int Hk, int Hv
) {
    using kernels::gdn_a5::swz_col;
    using kernels::gdn_a5::f2_to_h2_clamped;
    using kernels::gdn_a5::bf16_u4_to_fp16_u4;
    using kernels::gdn_a5::packed_p_rc;

    constexpr int DV = 32, C = 64, D = 128;
    constexpr int P_PACK_ELEMS = 10 * 256;

    const int hv   = static_cast<int>(blockIdx.x);
    const int vblk = static_cast<int>(blockIdx.y); // 0..3
    if (hv >= Hv || T <= 0 || T > C) return;
    const int hk   = hv / (Hv / Hk);
    const int v0   = vblk * DV;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // 41,216 B static SMEM (`<= 48 KB`, 2 CTAs/SM!)
    __shared__ alignas(16) uint16_t sh_A[C][128];   // 16,384 B (Q then W!)
    __shared__ alignas(16) uint16_t sh_P[C][64];    //  8,192 B (unpacked lower-tri P)
    __shared__ alignas(16) uint16_t sh_S[DV][128];  //  8,192 B (read-only S_live FP16)
    __shared__ alignas(16) uint16_t sh_U[C][DV];    //  4,096 B (Stage-1 U)
    __shared__ alignas(16) uint16_t sh_U_T[DV][C];  //  4,096 B (transposed U - W@S^T)
    __shared__ alignas(16) float    sh_expG[C];     //    256 B

    // 1) Async-load Q, packed P, U into SMEM while converting read-only S_live -> FP16 sh_S
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int r = idx >> 4, c = (idx & 15) * 8;
        const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[r][swz_col(r, c)]));
        const int r_safe = (r < T) ? r : 0;
        const int sb = (r < T) ? 16 : 0;
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                     :: "r"(sa), "l"(Q + (static_cast<size_t>(r_safe) * Hk + hk) * D + c), "r"(sb) : "memory");
    }
    const size_t cidx = static_cast<size_t>(hv); // nc == 1
    const uint16_t* P_ch = reinterpret_cast<const uint16_t*>(ws.P_all) + cidx * P_PACK_ELEMS;
    const uint16_t* U_ch = reinterpret_cast<const uint16_t*>(ws.U_all) + cidx * (C * D);
    {
        int pr, pc;
        packed_p_rc(tid, pr, pc);
        const uint32_t psa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_P[pr][swz_col(pr, pc)]));
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(psa0), "l"(P_ch + tid * 8) : "memory");
        if (tid < 64) {
            packed_p_rc(tid + 256, pr, pc);
            const uint32_t psa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_P[pr][swz_col(pr, pc)]));
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(psa1), "l"(P_ch + (tid + 256) * 8) : "memory");
        }
        const int u_ur = tid >> 2;
        const int u_uc = (tid & 3) * 8;
        const uint32_t usa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_U[u_ur][u_uc]));
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(usa), "l"(U_ch + u_ur * D + v0 + u_uc) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    // Load S_live[hv, v0..v0+31, 0..127] directly to FP16 sh_S (256T x 8 float2 = 4096 floats exact!)
    const float* S_tile = S_live + (static_cast<size_t>(hv) * D + v0) * D;
    const int m_row0  = (warp >> 2) * 16;
    const int dk_warp = (warp & 3) * 32;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dkc = dk_warp + nt * 8 + t * 2;
        const int sr0 = m_row0 + g, sr1 = sr0 + 8;
        const float2 sv0 = __ldg(reinterpret_cast<const float2*>(S_tile + sr0 * D + dkc));
        const float2 sv1 = __ldg(reinterpret_cast<const float2*>(S_tile + sr1 * D + dkc));
        *reinterpret_cast<__half2*>(&sh_S[sr0][swz_col(sr0, dkc)]) = f2_to_h2_clamped(sv0.x, sv0.y);
        *reinterpret_cast<__half2*>(&sh_S[sr1][swz_col(sr1, dkc)]) = f2_to_h2_clamped(sv1.x, sv1.y);
    }
    if (tid < C) {
        const float g_t = (tid < T) ? __ldg(ws.G_all + cidx * C + tid) : 0.0f;
        sh_expG[tid] = (tid < T) ? __expf(g_t) : 0.0f;
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int r = idx >> 4, c = (idx & 15) * 8;
        const int cs = swz_col(r, c);
        *reinterpret_cast<uint4*>(&sh_A[r][cs]) = bf16_u4_to_fp16_u4(*reinterpret_cast<const uint4*>(&sh_A[r][cs]));
    }
    __syncthreads();

    // 2) Y0 = Q @ S^T (`8` warps: 4 M-tiles x 2 N-tiles of DV=32)
    const int wm = warp >> 1, wn = warp & 1;
    const int r0 = wm * 16, vs = wn * 16;
    const int i0 = r0 + g, i1 = i0 + 8;

    uint32_t y_h[2][2] = {{0u, 0u}, {0u, 0u}};
    #pragma unroll
    for (int k = 0; k < D; k += 16) {
        const int rr = r0 + (lane & 15), cc = k + ((lane >> 4) * 8);
        uint32_t qa0, qa1, qa2, qa3;
        const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[rr][swz_col(rr, cc)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(qa0), "=r"(qa1), "=r"(qa2), "=r"(qa3) : "r"(aq));
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            uint32_t b0, b1;
            const int sr = vs + nt * 8 + (lane & 7), sc = k + (((lane >> 3) & 1) * 8);
            const uint32_t bs = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_S[sr][swz_col(sr, sc)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bs));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
                         : "+r"(y_h[nt][0]), "+r"(y_h[nt][1]) : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(b0), "r"(b1));
        }
    }
    __syncthreads();

    // 3) Overwrite sh_A with Stage-1 W_all -> compute WS = W @ S^T -> sh_U_T = (U - WS)^T
    const uint16_t* W_ch = reinterpret_cast<const uint16_t*>(ws.W_all) + cidx * (C * D);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int r = idx >> 4, c = (idx & 15) * 8;
        const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[r][swz_col(r, c)]));
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(sa), "l"(W_ch + r * D + c) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    uint32_t w_h[2][2] = {{0u, 0u}, {0u, 0u}};
    #pragma unroll
    for (int k = 0; k < D; k += 16) {
        const int rr = r0 + (lane & 15), cc = k + ((lane >> 4) * 8);
        uint32_t wa0, wa1, wa2, wa3;
        const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[rr][swz_col(rr, cc)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(wa0), "=r"(wa1), "=r"(wa2), "=r"(wa3) : "r"(aw));
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            uint32_t b0, b1;
            const int sr = vs + nt * 8 + (lane & 7), sc = k + (((lane >> 3) & 1) * 8);
            const uint32_t bs = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_S[sr][swz_col(sr, sc)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bs));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
                         : "+r"(w_h[nt][0]), "+r"(w_h[nt][1]) : "r"(wa0), "r"(wa1), "r"(wa2), "r"(wa3), "r"(b0), "r"(b1));
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int j0 = vs + nt * 8 + t * 2, j1 = j0 + 1;
        const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&w_h[nt][0]));
        const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&w_h[nt][1]));
        const float2 u0  = __half22float2(*reinterpret_cast<const __half2*>(&sh_U[i0][j0]));
        const float2 u1  = __half22float2(*reinterpret_cast<const __half2*>(&sh_U[i1][j0]));
        *reinterpret_cast<__half*>(&sh_U_T[j0][swz_col(j0, i0)]) = __float2half_rn((i0 < T) ? (u0.x - wf0.x) : 0.0f);
        *reinterpret_cast<__half*>(&sh_U_T[j1][swz_col(j1, i0)]) = __float2half_rn((i0 < T) ? (u0.y - wf0.y) : 0.0f);
        *reinterpret_cast<__half*>(&sh_U_T[j0][swz_col(j0, i1)]) = __float2half_rn((i1 < T) ? (u1.x - wf1.x) : 0.0f);
        *reinterpret_cast<__half*>(&sh_U_T[j1][swz_col(j1, i1)]) = __float2half_rn((i1 < T) ? (u1.y - wf1.y) : 0.0f);
    }
    __syncthreads();

    // 4) Intra-chunk P @ U_new -> combine with exp(G) * Y0 -> write Y_raw_bf16 (ZERO S update/writeback!)
    uint32_t p_h[2][2] = {{0u, 0u}, {0u, 0u}};
    #pragma unroll
    for (int m0 = 0; m0 < C; m0 += 16) {
        if (m0 > r0 + 15) break;
        uint32_t a0, a1, a2, a3;
        const int pr = r0 + (lane & 15), pc = m0 + ((lane >> 4) * 8);
        const uint32_t ap = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_P[pr][swz_col(pr, pc)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(ap));
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            uint32_t b0, b1;
            const int ur = vs + nt * 8 + (lane & 7), uc = m0 + (((lane >> 3) & 1) * 8);
            const uint32_t bu = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_U_T[ur][swz_col(ur, uc)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bu));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
                         : "+r"(p_h[nt][0]), "+r"(p_h[nt][1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }

    const float eg0 = sh_expG[i0], eg1 = sh_expG[i1];
    const bool v0_ok = (i0 < T), v1_ok = (i1 < T);
    __nv_bfloat16* row_ptr0 = Y_raw_bf16 + (static_cast<size_t>(i0) * Hv + hv) * D + v0;
    __nv_bfloat16* row_ptr1 = Y_raw_bf16 + (static_cast<size_t>(i1) * Hv + hv) * D + v0;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = vs + nt * 8 + t * 2;
        const float2 yf0 = __half22float2(*reinterpret_cast<const __half2*>(&y_h[nt][0]));
        const float2 pf0 = __half22float2(*reinterpret_cast<const __half2*>(&p_h[nt][0]));
        if (v0_ok) {
            *reinterpret_cast<__nv_bfloat162*>(row_ptr0 + col) =
                __floats2bfloat162_rn(fmaf(yf0.x, eg0, pf0.x), fmaf(yf0.y, eg0, pf0.y));
        }
        const float2 yf1 = __half22float2(*reinterpret_cast<const __half2*>(&y_h[nt][1]));
        const float2 pf1 = __half22float2(*reinterpret_cast<const __half2*>(&p_h[nt][1]));
        if (v1_ok) {
            *reinterpret_cast<__nv_bfloat162*>(row_ptr1 + col) =
                __floats2bfloat162_rn(fmaf(yf1.x, eg1, pf1.x), fmaf(yf1.y, eg1, pf1.y));
        }
    }
}

} // namespace

size_t gdn_ck64_v2_workspace_bytes(int max_T, int Hv) noexcept {
    const int eff_T = (std::min)(max_T, kFnGdnTsub);
    return kernels::gdn_a5::workspace_bytes(eff_T > 0 ? eff_T : 64, Hv);
}

void gdn_sam_ck64_ro_a5_sigmoid(
    const float* S_live, void* ws_raw,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta,
    const __half* Z_in, const float* norm_w,
    __nv_bfloat16* Y_raw_bf16, __half* Y_out,
    int T, int Hk, int Hv, float eps, cudaStream_t stream
) {
    if (T <= 0 || T > 64 || Hk <= 0 || Hv <= 0 || (Hv % Hk) != 0) return;
    const kernels::gdn_a5::GdnCk64V2WsPod ws = kernels::gdn_a5::bind_workspace(ws_raw, T, Hv);
    kernels::gdn_a5::launch_stage1_r3(Q, K, V, decay, beta, ws, T, Hk, Hv, /*nc=*/1, stream);
    fn_gdn_ck64_stage2_ro_a5_kernel<<<dim3(static_cast<unsigned int>(Hv), 4u), 256, 0, stream>>>(
        S_live, Q, ws, Y_raw_bf16, T, Hk, Hv);
    fn_gdn_norm_sigmoid_gate_bf16_kernel<<<(T * Hv + 3) / 4, 128, 0, stream>>>(
        Y_raw_bf16, Z_in, norm_w, Y_out, T, Hv, eps);
}

void gdn_prefill_ck64_v2_sigmoid(
    float* S, void* ws_raw,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta,
    const __half* Z_in, const float* norm_w,
    __nv_bfloat16* Y_raw_bf16, __half* Y_out,
    int T, int Hk, int Hv, float eps, cudaStream_t stream
) {
    if (T <= 0 || Hk <= 0 || Hv <= 0 || (Hv % Hk) != 0) return;
    const int s2_mode = kernels::gdn_a5::s2_mode_env();

    for (int t0 = 0; t0 < T; t0 += kFnGdnTsub) {
        const int tc = (std::min)(kFnGdnTsub, T - t0);
        const int nc = (tc + 63) / 64;
        const kernels::gdn_a5::GdnCk64V2WsPod ws = kernels::gdn_a5::bind_workspace(ws_raw, tc, Hv);

        const __nv_bfloat16* Q_sub = Q + static_cast<size_t>(t0) * Hk * kFnGdnD;
        const __nv_bfloat16* K_sub = K + static_cast<size_t>(t0) * Hk * kFnGdnD;
        const __nv_bfloat16* V_sub = V + static_cast<size_t>(t0) * Hv * kFnGdnD;
        const float* dec_sub       = decay + static_cast<size_t>(t0) * Hv;
        const float* beta_sub      = beta + static_cast<size_t>(t0) * Hv;
        const __half* Z_sub        = Z_in + static_cast<size_t>(t0) * Hv * kFnGdnD;
        __half* Y_out_sub          = Y_out + static_cast<size_t>(t0) * Hv * kFnGdnD;

        kernels::gdn_a5::launch_stage1_r3(Q_sub, K_sub, V_sub, dec_sub, beta_sub, ws, tc, Hk, Hv, nc, stream);
        if (s2_mode == 4) {
            kernels::gdn_a5::launch_stage2_ws_a5(S, Q_sub, K_sub, ws, Y_raw_bf16, tc, Hk, Hv, nc, stream);
        } else {
            kernels::gdn_a5::launch_stage2_y3(S, Q_sub, K_sub, ws, Y_raw_bf16, tc, Hk, Hv, nc, stream);
        }
        fn_gdn_norm_sigmoid_gate_bf16_kernel<<<(tc * Hv + 3) / 4, 128, 0, stream>>>(
            Y_raw_bf16, Z_sub, norm_w, Y_out_sub, tc, Hv, eps);
    }
}

} // namespace optc::fn_launch
