#pragma once
// Track A Rank 7 (`A5`): Self-Contained Blackwell `sm_120a` GDN Chunk-64 Prefill Suite
// (`kernels/gdn_stage2_ws_a5.cuh`)
//
// 100% self-contained header (zero `gdn_step_fused.cuh` include -> zero LNK2005 ODR conflicts
// across isolated runner TUs, zero PTXAS golden register delta on `qwen4_backend.cu`!).
//
// Contains:
//   1. `gdn_ck64_stage1_wy_r3_a5_kernel`   (`44.8 KB` static SMEM, 2 CTAs/SM, FP16-TC, packed-P, 0 Kdec HBM)
//   2. `gdn_ck64_stage2_scan_y3_a5_kernel` (`53.9 KB` dyn SMEM, DV=32, 6 barriers/chunk, full W/PU/K/Q overlap)
//   3. `gdn_ck64_stage2_ws_a5_kernel`      (`54.9 KB` dyn SMEM <= 56.5 KB S1||S2 budget, DV=32, 384T Warp-Spec:
//                                           WG0 [256T] Recurrence || WG1 [128T] Output + Q/P Producer,
//                                           3 hardware cross-WG named barriers `bar.sync 1/2/3, 384`!)
//
// Powers BOTH Qwen4 (`Hv=32, Hk=16`) and Flash-Next 125B (`Hv=48, Hk=16`, migrating off Wave B3 `ck16`!).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels::gdn_a5 {

struct GdnCk64V2WsPod {
    __nv_bfloat16* W_all;  // [Hv, nc, 64, 128] (FP16 raw bits)
    __nv_bfloat16* P_all;  // [Hv, nc, 2560]    (packed 10 lower-tri 16x16 blocks, FP16)
    __nv_bfloat16* U_all;  // [Hv, nc, 64, 128] (FP16 raw bits)
    float*         G_all;  // [Hv, nc, 64]      (FP32 prefix sum of decay)
};

inline size_t workspace_bytes(int T, int Hv) noexcept {
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t nc   = static_cast<size_t>((T + 63) / 64);
    const size_t n_cd = static_cast<size_t>(Hv) * nc * 64ULL * 128ULL;
    const size_t n_cc = static_cast<size_t>(Hv) * nc * 64ULL * 64ULL;
    const size_t n_c  = static_cast<size_t>(Hv) * nc * 64ULL;
    return align256(n_cd * 2) * 2 + align256(n_cc * 2) + align256(n_c * 4);
}

inline GdnCk64V2WsPod bind_workspace(void* ptr, int T, int Hv) noexcept {
    const size_t nc   = static_cast<size_t>((T + 63) / 64);
    const size_t n_cd = static_cast<size_t>(Hv) * nc * 64ULL * 128ULL;
    const size_t n_cc = static_cast<size_t>(Hv) * nc * 64ULL * 64ULL;
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    uint8_t* base = reinterpret_cast<uint8_t*>(ptr);
    size_t off = 0;
    GdnCk64V2WsPod ws{};
    ws.W_all = reinterpret_cast<__nv_bfloat16*>(base + off); off += align256(n_cd * 2);
    ws.P_all = reinterpret_cast<__nv_bfloat16*>(base + off); off += align256(n_cc * 2);
    ws.U_all = reinterpret_cast<__nv_bfloat16*>(base + off); off += align256(n_cd * 2);
    ws.G_all = reinterpret_cast<float*>(base + off);
    return ws;
}

inline int s2_mode_env() noexcept {
    static const int mode = []() -> int {
        const char* v = std::getenv("OPTC_GDN_S2_PREFILL_Z5");
        if (!v || !*v) return 4;
        if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
        return std::atoi(v);
    }();
    return mode;
}

inline bool s1s2_carveout_env() noexcept {
    static const bool on = []() -> bool {
        const char* v = std::getenv("OPTC_GDN_S1S2_CARVEOUT_Y4");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
    }();
    return on;
}

// ============================================================================
// Device Helpers (ZERO .L2::cache_hint -> 0 [R+UR] SASS traps!)
// ============================================================================
__device__ __forceinline__ int swz_col(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ __half2 f2_to_h2_clamped(float a, float b) {
    return __floats2half2_rn(
        fminf(fmaxf(a, -65504.0f), 65504.0f),
        fminf(fmaxf(b, -65504.0f), 65504.0f));
}

__device__ __forceinline__ uint4 bf16_u4_to_fp16_u4(uint4 in) {
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&in);
    uint4 out;
    auto* h = reinterpret_cast<__half2*>(&out);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(b[q]);
        h[q] = __floats2half2_rn(f.x, f.y);
    }
    return out;
}

__device__ __forceinline__ uint4 bf16_u4_scale_to_fp16_u4(uint4 in, float dec) {
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&in);
    uint4 out;
    auto* h = reinterpret_cast<__half2*>(&out);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(b[q]);
        h[q] = f2_to_h2_clamped(f.x * dec, f.y * dec);
    }
    return out;
}

__device__ __forceinline__ void packed_p_rc(int idx, int& r, int& c) {
    if (idx < 32) {
        r = idx >> 1;
        c = (idx & 1) << 3;
    } else if (idx < 96) {
        const int u = idx - 32;
        r = 16 + (u >> 2);
        c = (u & 3) << 3;
    } else if (idx < 192) {
        const int u = idx - 96;
        const int lr = u / 6;
        r = 32 + lr;
        c = (u - lr * 6) << 3;
    } else {
        const int u = idx - 192;
        r = 48 + (u >> 3);
        c = (u & 7) << 3;
    }
}

__device__ __forceinline__ void bar_sync_named(int bar_id, int count) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(bar_id), "r"(count) : "memory");
}

// ============================================================================
// 1) Stage 1: R3 Packed-P FP16 WY Factorizer (`44,800 B` static SMEM -> 2 CTAs/SM!)
// ============================================================================
static __global__ __launch_bounds__(256, 2)
void gdn_ck64_stage1_wy_r3_a5_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const GdnCk64V2WsPod ws,
    int T, int Hk, int Hv, int nc
) {
    constexpr int C = 64, D = 128;
    constexpr int P_PACK_ELEMS = 10 * 256;
    const int ch = static_cast<int>(blockIdx.x);
    const int hv = static_cast<int>(blockIdx.y);
    const int hk = hv / (Hv / Hk);
    const int t0 = ch * C;
    const int len = min(C, T - t0);
    const size_t cidx = static_cast<size_t>(hv) * nc + ch;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ alignas(16) __nv_bfloat16 sh_K[C][136];
    union QFmUnion {
        alignas(16) __nv_bfloat16 q[C][136];
        alignas(16) float         fm[C][C + 1];
    };
    __shared__ QFmUnion sh_qfm;
    union TMbfUnion {
        alignas(16) float         t[1024];
        alignas(16) float         t_pad[4 * 16 * 17];
        alignas(16) __nv_bfloat16 mbf[C][72];
        alignas(16) uint16_t      p_stage[C][64];
    };
    __shared__ TMbfUnion sh_tm;
    __shared__ float sh_G[C];
    __shared__ float sh_B[C];
    __shared__ float sh_sc_w[C];

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int r = idx >> 4, c = (idx & 15) * 8;
        const int r_safe = (r < len) ? r : 0;
        const int sb = (r < len) ? 16 : 0;
        const uint32_t sq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_qfm.q[r][c]));
        const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c]));
        const size_t g_off = (static_cast<size_t>(t0 + r_safe) * Hk + hk) * D + c;
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(sq), "l"(Q + g_off), "r"(sb) : "memory");
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(sk), "l"(K + g_off), "r"(sb) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    if (tid < C) {
        sh_G[tid] = (tid < len) ? decay[static_cast<size_t>(t0 + tid) * Hv + hv] : 0.0f;
        sh_B[tid] = (tid < len) ? beta[static_cast<size_t>(t0 + tid) * Hv + hv] : 0.0f;
    }
    __syncthreads();

    if (tid < 32) {
        float v0 = sh_G[tid];
        float v1 = sh_G[tid + 32];
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            float a0 = __shfl_up_sync(0xffffffffu, v0, o);
            float a1 = __shfl_up_sync(0xffffffffu, v1, o);
            if (tid >= o) { v0 += a0; v1 += a1; }
        }
        float hi_base = __shfl_sync(0xffffffffu, v0, 31);
        v1 += hi_base;
        sh_G[tid]      = v0;
        sh_G[tid + 32] = v1;
        ws.G_all[cidx * C + tid]      = v0;
        ws.G_all[cidx * C + tid + 32] = v1;
        sh_sc_w[tid]      = (tid < len)      ? (sh_B[tid] * __expf(v0))      : 0.0f;
        sh_sc_w[tid + 32] = (tid + 32 < len) ? (sh_B[tid + 32] * __expf(v1)) : 0.0f;
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    // 1) Load-balanced 20-tile lower-triangular KK & QK -> packed 10-block FP16 P_all
    {
        static constexpr int kR0[8]   = { 0, 16, 16, 32, 32, 48, 48, 48};
        static constexpr int kC0[8]   = { 0,  0, 16,  0, 24,  0, 24, 48};
        static constexpr int kNTil[8] = { 2,  2,  2,  3,  3,  3,  3,  2};
        const int r0      = kR0[warp];
        const int c0      = kC0[warp];
        const int n_tiles = kNTil[warp];
        const int i0 = r0 + g, i1 = i0 + 8;
        const float gi0 = sh_G[i0], gi1 = sh_G[i1];
        const float bi0 = sh_B[i0], bi1 = sh_B[i1];

        float kk_acc[3][4], qk_acc[3][4];
        #pragma unroll
        for (int nj = 0; nj < 3; ++nj) {
            kk_acc[nj][0] = kk_acc[nj][1] = kk_acc[nj][2] = kk_acc[nj][3] = 0.0f;
            qk_acc[nj][0] = qk_acc[nj][1] = qk_acc[nj][2] = qk_acc[nj][3] = 0.0f;
        }
        #pragma unroll
        for (int k = 0; k < D; k += 16) {
            uint32_t ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
            const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_qfm.q[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(ka0), "=r"(ka1), "=r"(ka2), "=r"(ka3) : "r"(ak));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(qa0), "=r"(qa1), "=r"(qa2), "=r"(qa3) : "r"(aq));
            #pragma unroll
            for (int nj = 0; nj < 3; ++nj) {
                if (nj < n_tiles) {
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
        }
        float f_reg[3][4];
        #pragma unroll
        for (int nj = 0; nj < 3; ++nj) {
            if (nj < n_tiles) {
                const int j0 = c0 + nj * 8 + t * 2;
                const int j1 = j0 + 1;
                const float gj0 = sh_G[j0], gj1 = sh_G[j1];
                const float d00 = (i0 >= j0 && i0 < len) ? __expf(gi0 - gj0) : 0.0f;
                const float d01 = (i0 >= j1 && i0 < len) ? __expf(gi0 - gj1) : 0.0f;
                const float d10 = (i1 >= j0 && i1 < len) ? __expf(gi1 - gj0) : 0.0f;
                const float d11 = (i1 >= j1 && i1 < len) ? __expf(gi1 - gj1) : 0.0f;
                *reinterpret_cast<__half2*>(&sh_tm.p_stage[i0][j0]) = f2_to_h2_clamped(d00 * qk_acc[nj][0], d01 * qk_acc[nj][1]);
                *reinterpret_cast<__half2*>(&sh_tm.p_stage[i1][j0]) = f2_to_h2_clamped(d10 * qk_acc[nj][2], d11 * qk_acc[nj][3]);
                f_reg[nj][0] = (i0 > j0 && i0 < len) ? (bi0 * d00 * kk_acc[nj][0]) : 0.0f;
                f_reg[nj][1] = (i0 > j1 && i0 < len) ? (bi0 * d01 * kk_acc[nj][1]) : 0.0f;
                f_reg[nj][2] = (i1 > j0 && i1 < len) ? (bi1 * d10 * kk_acc[nj][2]) : 0.0f;
                f_reg[nj][3] = (i1 > j1 && i1 < len) ? (bi1 * d11 * kk_acc[nj][3]) : 0.0f;
            }
        }
        __syncthreads();

        uint16_t* P_out = reinterpret_cast<uint16_t*>(ws.P_all) + cidx * P_PACK_ELEMS;
        {
            int r, c;
            packed_p_rc(tid, r, c);
            *reinterpret_cast<uint4*>(P_out + tid * 8) = *reinterpret_cast<const uint4*>(&sh_tm.p_stage[r][c]);
            if (tid < 64) {
                const int idx2 = tid + 256;
                packed_p_rc(idx2, r, c);
                *reinterpret_cast<uint4*>(P_out + idx2 * 8) = *reinterpret_cast<const uint4*>(&sh_tm.p_stage[r][c]);
            }
        }

        #pragma unroll
        for (int nj = 0; nj < 3; ++nj) {
            if (nj < n_tiles) {
                const int j0 = c0 + nj * 8 + t * 2;
                const int j1 = j0 + 1;
                sh_qfm.fm[i0][j0] = f_reg[nj][0]; sh_qfm.fm[i0][j1] = f_reg[nj][1];
                sh_qfm.fm[i1][j0] = f_reg[nj][2]; sh_qfm.fm[i1][j1] = f_reg[nj][3];
            }
        }
    }
    __syncthreads();

    // 2) Exact 2-level block-triangular inversion M = (I + F)^{-1} in FP32
    {
        const int lr = tid >> 4, lc = tid & 15;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int r = blk * 16 + lr, c = blk * 16 + lc;
            sh_tm.t_pad[blk * 272 + lr * 17 + lc] = sh_qfm.fm[r][c];
            sh_qfm.fm[r][c] = (lr == lc) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    if (tid < 64) {
        const int blk = tid >> 4;
        const int j   = blk * 16 + (tid & 15);
        const int end = min(len, (blk + 1) * 16);
        const float* f_blk = sh_tm.t_pad + blk * 272;
        for (int i = j + 1; i < end; ++i) {
            const int li = i - blk * 16;
            float sum = 0.0f;
            for (int m = j; m < i; ++m) sum = fmaf(f_blk[li * 17 + (m - blk * 16)], sh_qfm.fm[m][j], sum);
            sh_qfm.fm[i][j] = -sum;
        }
    }
    __syncthreads();

    {
        const int lr = tid >> 4, lc = tid & 15;
        for (int b = 0; b < 2; ++b) {
            const int r = b * 32 + 16 + lr, c = b * 32 + lc;
            float acc = 0.0f;
            if (r < len) {
                for (int m = c; m < b * 32 + 16; ++m) acc = fmaf(sh_qfm.fm[r][m], sh_qfm.fm[m][c], acc);
            }
            sh_tm.t[b * 256 + tid] = acc;
        }
        __syncthreads();
        for (int b = 0; b < 2; ++b) {
            const int r = b * 32 + 16 + lr, c = b * 32 + lc;
            float acc = 0.0f;
            if (r < len) {
                for (int m = 0; m <= lr; ++m) acc = fmaf(sh_qfm.fm[r][b * 32 + 16 + m], sh_tm.t[b * 256 + m * 16 + lc], acc);
            }
            sh_qfm.fm[r][c] = -acc;
        }
        __syncthreads();

        for (int p = 0; p < 4; ++p) {
            const int idx = p * 256 + tid;
            const int lrr = idx >> 5, lcc = idx & 31;
            const int r = 32 + lrr, c = lcc;
            float acc = 0.0f;
            if (r < len) {
                for (int m = c; m < 32; ++m) acc = fmaf(sh_qfm.fm[r][m], sh_qfm.fm[m][c], acc);
            }
            sh_tm.t[idx] = acc;
        }
        __syncthreads();
        for (int p = 0; p < 4; ++p) {
            const int idx = p * 256 + tid;
            const int lrr = idx >> 5, lcc = idx & 31;
            const int r = 32 + lrr, c = lcc;
            float acc = 0.0f;
            if (r < len) {
                for (int m = 0; m <= lrr; ++m) acc = fmaf(sh_qfm.fm[r][32 + m], sh_tm.t[m * 32 + lcc], acc);
            }
            sh_qfm.fm[r][c] = -acc;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < C * C; idx += 256) {
        const int i = idx >> 6, j = idx & 63;
        sh_tm.mbf[i][j] = __float2bfloat16((i >= j && i < len) ? sh_qfm.fm[i][j] : 0.0f);
    }
    for (int idx = tid; idx < C * (D / 8); idx += 256) {
        const int r = idx >> 4, c = (idx & 15) * 8;
        const float sc_w = sh_sc_w[r];
        const uint4 kraw = *reinterpret_cast<const uint4*>(&sh_K[r][c]);
        uint4 kout;
        auto* ko = reinterpret_cast<__nv_bfloat162*>(&kout);
        const auto* kv = reinterpret_cast<const __nv_bfloat162*>(&kraw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(kv[p]);
            ko[p] = __floats2bfloat162_rn(f.x * sc_w, f.y * sc_w);
        }
        *reinterpret_cast<uint4*>(&sh_K[r][c]) = kout;
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int r = idx >> 4, c = (idx & 15) * 8;
        const int r_safe = (r < len) ? r : 0;
        const int sb = (r < len) ? 16 : 0;
        const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_qfm.q[r][c]));
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                     :: "r"(sv), "l"(V + (static_cast<size_t>(t0 + r_safe) * Hv + hv) * D + c), "r"(sb) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    const int pair_id = warp >> 2;
    const int d0      = (warp & 3) * 32;
    const int rA      = pair_id * 16;
    const int rB      = 48 - rA;
    const int nA_end  = rA + 16;
    const int nB_end  = rB + 16;
    {
        float accA[4][4], accB[4][4];
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            accA[nj][0] = accA[nj][1] = accA[nj][2] = accA[nj][3] = 0.0f;
            accB[nj][0] = accB[nj][1] = accB[nj][2] = accB[nj][3] = 0.0f;
        }
        for (int m0 = 0; m0 < nA_end; m0 += 16) {
            uint32_t ma0, ma1, ma2, ma3;
            const uint32_t am = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_tm.mbf[rA + (lane & 15)][m0 + ((lane >> 4) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(ma0), "=r"(ma1), "=r"(ma2), "=r"(ma3) : "r"(am));
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                uint32_t kb0, kb1;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[m0 + (lane & 15)][d0 + nj * 8]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(kb0), "=r"(kb1) : "r"(ak));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(accA[nj][0]), "+f"(accA[nj][1]), "+f"(accA[nj][2]), "+f"(accA[nj][3])
                             : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(kb0), "r"(kb1));
            }
        }
        for (int m0 = 0; m0 < nB_end; m0 += 16) {
            uint32_t ma0, ma1, ma2, ma3;
            const uint32_t am = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_tm.mbf[rB + (lane & 15)][m0 + ((lane >> 4) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(ma0), "=r"(ma1), "=r"(ma2), "=r"(ma3) : "r"(am));
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                uint32_t kb0, kb1;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[m0 + (lane & 15)][d0 + nj * 8]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(kb0), "=r"(kb1) : "r"(ak));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(accB[nj][0]), "+f"(accB[nj][1]), "+f"(accB[nj][2]), "+f"(accB[nj][3])
                             : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(kb0), "r"(kb1));
            }
        }
        __syncthreads();
        const int iA0 = rA + g, iA1 = iA0 + 8;
        const int iB0 = rB + g, iB1 = iB0 + 8;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int j0 = d0 + nj * 8 + t * 2;
            *reinterpret_cast<__half2*>(&sh_K[iA0][j0]) = f2_to_h2_clamped(accA[nj][0], accA[nj][1]);
            *reinterpret_cast<__half2*>(&sh_K[iA1][j0]) = f2_to_h2_clamped(accA[nj][2], accA[nj][3]);
            *reinterpret_cast<__half2*>(&sh_K[iB0][j0]) = f2_to_h2_clamped(accB[nj][0], accB[nj][1]);
            *reinterpret_cast<__half2*>(&sh_K[iB1][j0]) = f2_to_h2_clamped(accB[nj][2], accB[nj][3]);
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    __nv_bfloat16* W_out = ws.W_all + cidx * (C * D);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int r = idx >> 4, c = (idx & 15) * 8;
        *reinterpret_cast<uint4*>(W_out + r * D + c) = *reinterpret_cast<const uint4*>(&sh_K[r][c]);
        const __nv_bfloat162 bv2 = __float2bfloat162_rn((r < len) ? sh_B[r] : 0.0f);
        uint4 vraw = *reinterpret_cast<const uint4*>(&sh_qfm.q[r][c]);
        auto* vv = reinterpret_cast<__nv_bfloat162*>(&vraw);
        #pragma unroll
        for (int q = 0; q < 4; ++q) vv[q] = __hmul2(vv[q], bv2);
        *reinterpret_cast<uint4*>(&sh_qfm.q[r][c]) = vraw;
    }
    __syncthreads();

    {
        auto compute_u_block = [&](int r_blk, int m_end) {
            float acc[4][4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) acc[nj][0] = acc[nj][1] = acc[nj][2] = acc[nj][3] = 0.0f;
            for (int m0 = 0; m0 < m_end; m0 += 16) {
                uint32_t ma0, ma1, ma2, ma3;
                const uint32_t am = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_tm.mbf[r_blk + (lane & 15)][m0 + ((lane >> 4) * 8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(ma0), "=r"(ma1), "=r"(ma2), "=r"(ma3) : "r"(am));
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    uint32_t vb0, vb1;
                    const uint32_t av = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_qfm.q[m0 + (lane & 15)][d0 + nj * 8]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(av));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(acc[nj][0]), "+f"(acc[nj][1]), "+f"(acc[nj][2]), "+f"(acc[nj][3])
                                 : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(vb0), "r"(vb1));
                }
            }
            const int ib0 = r_blk + g, ib1 = ib0 + 8;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int j0 = d0 + nj * 8 + t * 2;
                *reinterpret_cast<__half2*>(&sh_K[ib0][j0]) = f2_to_h2_clamped(acc[nj][0], acc[nj][1]);
                *reinterpret_cast<__half2*>(&sh_K[ib1][j0]) = f2_to_h2_clamped(acc[nj][2], acc[nj][3]);
            }
        };
        compute_u_block(rA, nA_end);
        compute_u_block(rB, nB_end);
    }
    __syncthreads();
    __nv_bfloat16* U_out = ws.U_all + cidx * (C * D);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int r = idx >> 4, c = (idx & 15) * 8;
        *reinterpret_cast<uint4*>(U_out + r * D + c) = *reinterpret_cast<const uint4*>(&sh_K[r][c]);
    }
}

// ============================================================================
// 2) Stage 2 Y3 (256T, 6 barriers/chunk, DV=32, 53,888 B dyn SMEM)
// ============================================================================
constexpr size_t stage2_y3_smem_bytes() noexcept {
    return 32768 + 8192 + 32 * 128 * 2 + 64 * 32 * 2 + 640; // 53,888 B
}

static __global__ __launch_bounds__(256, 1)
void gdn_ck64_stage2_scan_y3_a5_kernel(
    float* __restrict__ S,
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const GdnCk64V2WsPod ws,
    __nv_bfloat16* __restrict__ Y_raw_bf16,
    int T, int Hk, int Hv, int nc
) {
    constexpr int DV = 32, C = 64, D = 128;
    constexpr int P_PACK_ELEMS = 10 * 256;
    constexpr int N_S_TILES    = 4;

    const int hv   = static_cast<int>(blockIdx.x);
    const int vblk = static_cast<int>(blockIdx.y);
    const int hk   = hv / (Hv / Hk);
    const int v0   = vblk * DV;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    float* S_tile = S + (static_cast<size_t>(hv) * D + v0) * D;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto* sh_A         = reinterpret_cast<uint16_t(*)[C][128]>(smem_raw);
    auto* sh_P         = reinterpret_cast<uint16_t(*)[64]>(smem_raw + 32768);
    auto* sh_S         = reinterpret_cast<uint16_t(*)[128]>(smem_raw + 40960);
    auto* sh_U_T       = reinterpret_cast<uint16_t(*)[64]>(smem_raw + 40960);
    auto* sh_U         = reinterpret_cast<uint16_t(*)[DV]>(smem_raw + 49152);
    auto* sh_expG      = reinterpret_cast<float*>(smem_raw + 53248);
    auto* sh_dec       = sh_expG + C;
    auto* sh_alpha_end = sh_dec + C;

    uint32_t p_sa0 = 0u, p_sa1 = 0u;
    {
        int r, c;
        packed_p_rc(tid, r, c);
        p_sa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_P[r][swz_col(r, c)]));
        if (tid < 64) {
            packed_p_rc(tid + 256, r, c);
            p_sa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_P[r][swz_col(r, c)]));
        }
    }
    const int u_ur = tid >> 2;
    const int u_uc = (tid & 3) * 8;
    const uint32_t u_sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_U[u_ur][u_uc]));

    const int m_row0  = (warp >> 2) * 16;
    const int dk_warp = (warp & 3) * 32;
    float2 s_r0[N_S_TILES], s_r1[N_S_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_S_TILES; ++nt) {
        const int dkc = dk_warp + nt * 8 + t * 2;
        s_r0[nt] = *reinterpret_cast<const float2*>(S_tile + (m_row0 + g) * D + dkc);
        s_r1[nt] = *reinterpret_cast<const float2*>(S_tile + (m_row0 + g + 8) * D + dkc);
    }

    auto issue_q = [&](int ch, int slot) {
        const int t0 = ch * C, len = min(C, T - t0);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 4, c = (idx & 15) * 8;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[slot][r][swz_col(r, c)]));
            const int r_safe = (r < len) ? r : 0;
            const int sb = (r < len) ? 16 : 0;
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                         :: "r"(sa), "l"(Q + (static_cast<size_t>(t0 + r_safe) * Hk + hk) * D + c), "r"(sb) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    auto issue_w = [&](int ch, int slot) {
        const size_t cidx = static_cast<size_t>(hv) * nc + ch;
        const uint16_t* W_ch = reinterpret_cast<const uint16_t*>(ws.W_all) + cidx * (C * D);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 4, c = (idx & 15) * 8;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[slot][r][swz_col(r, c)]));
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(sa), "l"(W_ch + r * D + c) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    auto issue_pu = [&](int ch) {
        const size_t cidx = static_cast<size_t>(hv) * nc + ch;
        const uint16_t* P_ch = reinterpret_cast<const uint16_t*>(ws.P_all) + cidx * P_PACK_ELEMS;
        const uint16_t* U_ch = reinterpret_cast<const uint16_t*>(ws.U_all) + cidx * (C * D);
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(p_sa0), "l"(P_ch + tid * 8) : "memory");
        if (tid < 64) {
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(p_sa1), "l"(P_ch + (tid + 256) * 8) : "memory");
        }
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(u_sa), "l"(U_ch + u_ur * D + v0 + u_uc) : "memory");
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    auto issue_k = [&](int ch, int slot) {
        const int t0 = ch * C, len = min(C, T - t0);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 4, c = (idx & 15) * 8;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[slot][r][swz_col(r, c)]));
            const int r_safe = (r < len) ? r : 0;
            const int sb = (r < len) ? 16 : 0;
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                         :: "r"(sa), "l"(K + (static_cast<size_t>(t0 + r_safe) * Hk + hk) * D + c), "r"(sb) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (nc > 0) {
        issue_q(0, 0);
        issue_pu(0);
        issue_w(0, 1);
    }

    const int wm = warp >> 1, wn = warp & 1;
    const int r0 = wm * 16, vs = wn * 16;
    const int i0 = r0 + g, i1 = i0 + 8;

    #pragma unroll 1
    for (int ch = 0; ch < nc; ++ch) {
        const int s0 = ch & 1, s1 = s0 ^ 1;
        const int t0 = ch * C, len = min(C, T - t0);
        const size_t cidx = static_cast<size_t>(hv) * nc + ch;

        #pragma unroll
        for (int nt = 0; nt < N_S_TILES; ++nt) {
            const int dkc = dk_warp + nt * 8 + t * 2;
            const int sr0 = m_row0 + g, sr1 = sr0 + 8;
            *reinterpret_cast<__half2*>(&sh_S[sr0][swz_col(sr0, dkc)]) = f2_to_h2_clamped(s_r0[nt].x, s_r0[nt].y);
            *reinterpret_cast<__half2*>(&sh_S[sr1][swz_col(sr1, dkc)]) = f2_to_h2_clamped(s_r1[nt].x, s_r1[nt].y);
        }
        if (tid < C) {
            const float g_last = __ldg(ws.G_all + cidx * C + (len - 1));
            const float g_t    = (tid < len) ? __ldg(ws.G_all + cidx * C + tid) : 0.0f;
            sh_expG[tid] = (tid < len) ? __expf(g_t) : 0.0f;
            sh_dec[tid]  = (tid < len) ? __expf(g_last - g_t) : 0.0f;
            if (tid == 0) sh_alpha_end[0] = __expf(g_last);
        }

        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 4, c = (idx & 15) * 8;
            const int cs = swz_col(r, c);
            *reinterpret_cast<uint4*>(&sh_A[s0][r][cs]) = bf16_u4_to_fp16_u4(*reinterpret_cast<const uint4*>(&sh_A[s0][r][cs]));
        }
        __syncthreads();

        uint32_t y_h[2][2] = {{0u, 0u}, {0u, 0u}};
        #pragma unroll
        for (int k = 0; k < D; k += 16) {
            const int rr = r0 + (lane & 15), cc = k + ((lane >> 4) * 8);
            uint32_t qa0, qa1, qa2, qa3;
            const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[s0][rr][swz_col(rr, cc)]));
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
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        issue_k(ch, s0);

        uint32_t w_h[2][2] = {{0u, 0u}, {0u, 0u}};
        #pragma unroll
        for (int k = 0; k < D; k += 16) {
            const int rr = r0 + (lane & 15), cc = k + ((lane >> 4) * 8);
            uint32_t wa0, wa1, wa2, wa3;
            const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[s1][rr][swz_col(rr, cc)]));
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
        __syncthreads();

        if (ch + 1 < nc) issue_q(ch + 1, s1);

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int j0 = vs + nt * 8 + t * 2, j1 = j0 + 1;
            const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&w_h[nt][0]));
            const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&w_h[nt][1]));
            const float2 u0  = __half22float2(*reinterpret_cast<const __half2*>(&sh_U[i0][j0]));
            const float2 u1  = __half22float2(*reinterpret_cast<const __half2*>(&sh_U[i1][j0]));
            *reinterpret_cast<__half*>(&sh_U_T[j0][swz_col(j0, i0)]) = __float2half_rn((i0 < len) ? (u0.x - wf0.x) : 0.0f);
            *reinterpret_cast<__half*>(&sh_U_T[j1][swz_col(j1, i0)]) = __float2half_rn((i0 < len) ? (u0.y - wf0.y) : 0.0f);
            *reinterpret_cast<__half*>(&sh_U_T[j0][swz_col(j0, i1)]) = __float2half_rn((i1 < len) ? (u1.x - wf1.x) : 0.0f);
            *reinterpret_cast<__half*>(&sh_U_T[j1][swz_col(j1, i1)]) = __float2half_rn((i1 < len) ? (u1.y - wf1.y) : 0.0f);
        }
        __syncthreads();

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
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int j0 = vs + nt * 8 + t * 2;
            const float2 yf0 = __half22float2(*reinterpret_cast<const __half2*>(&y_h[nt][0]));
            const float2 yf1 = __half22float2(*reinterpret_cast<const __half2*>(&y_h[nt][1]));
            const float2 pf0 = __half22float2(*reinterpret_cast<const __half2*>(&p_h[nt][0]));
            const float2 pf1 = __half22float2(*reinterpret_cast<const __half2*>(&p_h[nt][1]));
            *reinterpret_cast<__nv_bfloat162*>(&sh_U[i0][j0]) = __floats2bfloat162_rn(fmaf(yf0.x, eg0, pf0.x), fmaf(yf0.y, eg0, pf0.y));
            *reinterpret_cast<__nv_bfloat162*>(&sh_U[i1][j0]) = __floats2bfloat162_rn(fmaf(yf1.x, eg1, pf1.x), fmaf(yf1.y, eg1, pf1.y));
        }

        if (ch + 1 < nc) { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
        else             { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 4, c = (idx & 15) * 8;
            const int cs = swz_col(r, c);
            *reinterpret_cast<uint4*>(&sh_A[s0][r][cs]) = bf16_u4_scale_to_fp16_u4(*reinterpret_cast<const uint4*>(&sh_A[s0][r][cs]), sh_dec[r]);
        }
        __syncthreads();

        {
            const uint4 y_out = *reinterpret_cast<const uint4*>(&sh_U[u_ur][u_uc]);
            if (u_ur < len) {
                *reinterpret_cast<uint4*>(Y_raw_bf16 + (static_cast<size_t>(t0 + u_ur) * Hv + hv) * D + v0 + u_uc) = y_out;
            }
        }
        if (ch + 1 < nc) issue_pu(ch + 1);

        const float alpha_end = sh_alpha_end[0];
        uint32_t ds_h[N_S_TILES][2];
        #pragma unroll
        for (int nt = 0; nt < N_S_TILES; ++nt) ds_h[nt][0] = ds_h[nt][1] = 0u;
        #pragma unroll
        for (int m0 = 0; m0 < C; m0 += 16) {
            uint32_t a0, a1, a2, a3;
            const int ur = m_row0 + (lane & 15), uc = m0 + ((lane >> 4) * 8);
            const uint32_t au = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_U_T[ur][swz_col(ur, uc)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(au));
            #pragma unroll
            for (int nt = 0; nt < N_S_TILES; ++nt) {
                uint32_t b0, b1;
                const int kr = m0 + (lane & 15), kc = dk_warp + nt * 8;
                const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_A[s0][kr][swz_col(kr, kc)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ak));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
                             : "+r"(ds_h[nt][0]), "+r"(ds_h[nt][1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        #pragma unroll
        for (int nt = 0; nt < N_S_TILES; ++nt) {
            const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&ds_h[nt][0]));
            const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&ds_h[nt][1]));
            s_r0[nt].x = fmaf(s_r0[nt].x, alpha_end, d0.x);
            s_r0[nt].y = fmaf(s_r0[nt].y, alpha_end, d0.y);
            s_r1[nt].x = fmaf(s_r1[nt].x, alpha_end, d1.x);
            s_r1[nt].y = fmaf(s_r1[nt].y, alpha_end, d1.y);
        }
        __syncthreads();
        if (ch + 1 < nc) issue_w(ch + 1, s0);
    }

    #pragma unroll
    for (int nt = 0; nt < N_S_TILES; ++nt) {
        const int dkc = dk_warp + nt * 8 + t * 2;
        *reinterpret_cast<float2*>(S_tile + (m_row0 + g) * D + dkc)     = s_r0[nt];
        *reinterpret_cast<float2*>(S_tile + (m_row0 + g + 8) * D + dkc) = s_r1[nt];
    }
}

// ============================================================================
// 3) Stage 2 A5 Warp-Specialized (`384T` = WG0 [256T] Recurrence || WG1 [128T] Output+Q/P)
//    Dynamic SMEM = 54,912 B (`53.625 KiB <= 56.5 KiB` S1||S2 co-resident on sm_120a!)
// ============================================================================
constexpr size_t stage2_ws_a5_smem_bytes() noexcept {
    return 16384 + 16384 + 8192 + 5120 + 4096 + 4096 + 640; // 54,912 B (53.625 KiB)
}

// Wave Z8-P2 Runtime Feature Switch (`OPTC_QWEN4_Z8_GDN_PREFILL_FAST`, default ON=1, kill-switch =0, CUDA-Graph safe):
// Standardized with `optc_qwen4_z8_gdn_prefill_fast()` (`0/f/n/off` -> false, `1/t/y/on` -> true).
static inline bool& optc_qwen4_z8_gdn_prefill_fast_a5_state() noexcept {
    static bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_QWEN4_Z8_GDN_PREFILL_FAST");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
        if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return true;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N')) return true;
        return true;
    }();
    return enabled;
}
static inline bool optc_qwen4_z8_gdn_prefill_fast_a5() noexcept { return optc_qwen4_z8_gdn_prefill_fast_a5_state(); }
static inline void optc_set_qwen4_z8_gdn_prefill_fast_a5(bool en) noexcept { optc_qwen4_z8_gdn_prefill_fast_a5_state() = en; }

template <bool COALESCED_Y_EPILOGUE = false>
static __global__ __launch_bounds__(384, 1)
void gdn_ck64_stage2_ws_a5_kernel(
    float* __restrict__ S,
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const GdnCk64V2WsPod ws,
    __nv_bfloat16* __restrict__ Y_raw_bf16,
    int T, int Hk, int Hv, int nc
) {
    constexpr int DV = 32, C = 64, D = 128;
    constexpr int P_PACK_ELEMS = 10 * 256;
    constexpr int N_S_TILES    = 4;

    const int hv   = static_cast<int>(blockIdx.x);
    const int vblk = static_cast<int>(blockIdx.y);
    const int hk   = hv / (Hv / Hk);
    const int v0   = vblk * DV;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto* sh_WK        = reinterpret_cast<uint16_t(*)[128]>(smem_raw + 0);
    auto* sh_Q         = reinterpret_cast<uint16_t(*)[128]>(smem_raw + 16384);
    auto* sh_S         = reinterpret_cast<uint16_t(*)[128]>(smem_raw + 32768);
    auto* sh_P_pack    = reinterpret_cast<uint16_t*>(smem_raw + 40960);
    auto* sh_U_T       = reinterpret_cast<uint16_t(*)[64]>(smem_raw + 46080);
    auto* sh_U         = reinterpret_cast<uint16_t(*)[DV]>(smem_raw + 50176);
    auto* sh_expG      = reinterpret_cast<float*>(smem_raw + 54272);
    auto* sh_dec       = sh_expG + C;
    auto* sh_alpha_end = sh_dec + C;

    if (tid < 256) {
        // WG0 (256T, 8 warps): Critical Recurrence Group
        const int warp    = tid >> 5;
        const int m_row0  = (warp >> 2) * 16;
        const int dk_warp = (warp & 3) * 32;
        const int wm = warp >> 1, wn = warp & 1;
        const int r0 = wm * 16, vs = wn * 16;
        const int i0 = r0 + g, i1 = i0 + 8;

        const int u_ur = tid >> 2, u_uc = (tid & 3) * 8;
        const uint32_t u_sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_U[u_ur][u_uc]));

        float* S_tile = S + (static_cast<size_t>(hv) * D + v0) * D;
        float2 s_r0[N_S_TILES], s_r1[N_S_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_S_TILES; ++nt) {
            const int dkc = dk_warp + nt * 8 + t * 2;
            s_r0[nt] = *reinterpret_cast<const float2*>(S_tile + (m_row0 + g) * D + dkc);
            s_r1[nt] = *reinterpret_cast<const float2*>(S_tile + (m_row0 + g + 8) * D + dkc);
        }

        auto issue_wu = [&](int ch) {
            const size_t cidx = static_cast<size_t>(hv) * nc + ch;
            const uint16_t* W_ch = reinterpret_cast<const uint16_t*>(ws.W_all) + cidx * (C * D);
            const uint16_t* U_ch = reinterpret_cast<const uint16_t*>(ws.U_all) + cidx * (C * D);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = tid + p * 256;
                const int r = idx >> 4, c = (idx & 15) * 8;
                const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_WK[r][swz_col(r, c)]));
                asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(sa), "l"(W_ch + r * D + c) : "memory");
            }
            asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(u_sa), "l"(U_ch + u_ur * D + v0 + u_uc) : "memory");
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };
        auto issue_k = [&](int ch) {
            const int t0 = ch * C, len = min(C, T - t0);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = tid + p * 256;
                const int r = idx >> 4, c = (idx & 15) * 8;
                const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_WK[r][swz_col(r, c)]));
                const int r_safe = (r < len) ? r : 0;
                const int sb = (r < len) ? 16 : 0;
                asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                             :: "r"(sa), "l"(K + (static_cast<size_t>(t0 + r_safe) * Hk + hk) * D + c), "r"(sb) : "memory");
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        if (nc > 0) issue_wu(0);

        #pragma unroll 1
        for (int ch = 0; ch < nc; ++ch) {
            const int t0 = ch * C, len = min(C, T - t0);
            const size_t cidx = static_cast<size_t>(hv) * nc + ch;

            #pragma unroll
            for (int nt = 0; nt < N_S_TILES; ++nt) {
                const int dkc = dk_warp + nt * 8 + t * 2;
                const int sr0 = m_row0 + g, sr1 = sr0 + 8;
                *reinterpret_cast<__half2*>(&sh_S[sr0][swz_col(sr0, dkc)]) = f2_to_h2_clamped(s_r0[nt].x, s_r0[nt].y);
                *reinterpret_cast<__half2*>(&sh_S[sr1][swz_col(sr1, dkc)]) = f2_to_h2_clamped(s_r1[nt].x, s_r1[nt].y);
            }
            if (tid < C) {
                const float g_last = __ldg(ws.G_all + cidx * C + (len - 1));
                const float g_t    = (tid < len) ? __ldg(ws.G_all + cidx * C + tid) : 0.0f;
                sh_expG[tid] = (tid < len) ? __expf(g_t) : 0.0f;
                sh_dec[tid]  = (tid < len) ? __expf(g_last - g_t) : 0.0f;
                if (tid == 0) sh_alpha_end[0] = __expf(g_last);
            }
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");

            bar_sync_named(1, 384); // sh_S + sh_expG ready for WG1

            uint32_t w_h[2][2] = {{0u, 0u}, {0u, 0u}};
            #pragma unroll
            for (int k = 0; k < D; k += 16) {
                const int rr = r0 + (lane & 15), cc = k + ((lane >> 4) * 8);
                uint32_t wa0, wa1, wa2, wa3;
                const uint32_t aw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_WK[rr][swz_col(rr, cc)]));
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

            bar_sync_named(4, 256); // sh_WK free -> issue K(ch) immediately!
            issue_k(ch);

            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int j0 = vs + nt * 8 + t * 2, j1 = j0 + 1;
                const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&w_h[nt][0]));
                const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&w_h[nt][1]));
                const float2 u0  = __half22float2(*reinterpret_cast<const __half2*>(&sh_U[i0][j0]));
                const float2 u1  = __half22float2(*reinterpret_cast<const __half2*>(&sh_U[i1][j0]));
                *reinterpret_cast<__half*>(&sh_U_T[j0][swz_col(j0, i0)]) = __float2half_rn((i0 < len) ? (u0.x - wf0.x) : 0.0f);
                *reinterpret_cast<__half*>(&sh_U_T[j1][swz_col(j1, i0)]) = __float2half_rn((i0 < len) ? (u0.y - wf0.y) : 0.0f);
                *reinterpret_cast<__half*>(&sh_U_T[j0][swz_col(j0, i1)]) = __float2half_rn((i1 < len) ? (u1.x - wf1.x) : 0.0f);
                *reinterpret_cast<__half*>(&sh_U_T[j1][swz_col(j1, i1)]) = __float2half_rn((i1 < len) ? (u1.y - wf1.y) : 0.0f);
            }

            bar_sync_named(2, 384); // sh_U_T ready for WG1 (WG1 done reading sh_S)

            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = tid + p * 256;
                const int r = idx >> 4, c = (idx & 15) * 8;
                const int cs = swz_col(r, c);
                *reinterpret_cast<uint4*>(&sh_WK[r][cs]) = bf16_u4_scale_to_fp16_u4(*reinterpret_cast<const uint4*>(&sh_WK[r][cs]), sh_dec[r]);
            }
            bar_sync_named(4, 256);

            const float alpha_end = sh_alpha_end[0];
            uint32_t ds_h[N_S_TILES][2];
            #pragma unroll
            for (int nt = 0; nt < N_S_TILES; ++nt) ds_h[nt][0] = ds_h[nt][1] = 0u;
            #pragma unroll
            for (int m0 = 0; m0 < C; m0 += 16) {
                uint32_t a0, a1, a2, a3;
                const int ur = m_row0 + (lane & 15), uc = m0 + ((lane >> 4) * 8);
                const uint32_t au = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_U_T[ur][swz_col(ur, uc)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(au));
                #pragma unroll
                for (int nt = 0; nt < N_S_TILES; ++nt) {
                    uint32_t b0, b1;
                    const int kr = m0 + (lane & 15), kc = dk_warp + nt * 8;
                    const uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_WK[kr][swz_col(kr, kc)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ak));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
                                 : "+r"(ds_h[nt][0]), "+r"(ds_h[nt][1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int nt = 0; nt < N_S_TILES; ++nt) {
                const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&ds_h[nt][0]));
                const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&ds_h[nt][1]));
                s_r0[nt].x = fmaf(s_r0[nt].x, alpha_end, d0.x);
                s_r0[nt].y = fmaf(s_r0[nt].y, alpha_end, d0.y);
                s_r1[nt].x = fmaf(s_r1[nt].x, alpha_end, d1.x);
                s_r1[nt].y = fmaf(s_r1[nt].y, alpha_end, d1.y);
            }

            bar_sync_named(4, 256);
            if (ch + 1 < nc) issue_wu(ch + 1);

            bar_sync_named(3, 384); // wait for WG1 to finish reading sh_U_T
        }

        #pragma unroll
        for (int nt = 0; nt < N_S_TILES; ++nt) {
            const int dkc = dk_warp + nt * 8 + t * 2;
            *reinterpret_cast<float2*>(S_tile + (m_row0 + g) * D + dkc)     = s_r0[nt];
            *reinterpret_cast<float2*>(S_tile + (m_row0 + g + 8) * D + dkc) = s_r1[nt];
        }
    } else {
        // WG1 (128T, 4 warps): Output + Q/P Producer Group
        const int wtid = tid - 256;
        const int mr   = wtid >> 5;
        const int r0   = mr * 16;
        const int i0   = r0 + g, i1 = i0 + 8;
        const int p_row_base   = (mr == 0) ? 0 : ((mr == 1) ? 256 : ((mr == 2) ? 768 : 1536));
        const int p_row_stride = (mr + 1) * 16;

        auto issue_qp = [&](int ch) {
            const int t0 = ch * C, len = min(C, T - t0);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int idx = wtid + p * 128;
                const int r = idx >> 4, c = (idx & 15) * 8;
                const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Q[r][swz_col(r, c)]));
                const int r_safe = (r < len) ? r : 0;
                const int sb = (r < len) ? 16 : 0;
                asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                             :: "r"(sa), "l"(Q + (static_cast<size_t>(t0 + r_safe) * Hk + hk) * D + c), "r"(sb) : "memory");
            }
            const size_t cidx = static_cast<size_t>(hv) * nc + ch;
            const uint16_t* P_ch = reinterpret_cast<const uint16_t*>(ws.P_all) + cidx * P_PACK_ELEMS;
            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                const int idx = wtid + p * 128;
                if (idx < 320) {
                    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sh_P_pack + idx * 8));
                    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(sa), "l"(P_ch + idx * 8) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        if (nc > 0) issue_qp(0);

        #pragma unroll 1
        for (int ch = 0; ch < nc; ++ch) {
            const int t0 = ch * C, len = min(C, T - t0);

            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int idx = wtid + p * 128;
                const int r = idx >> 4, c = (idx & 15) * 8;
                const int cs = swz_col(r, c);
                *reinterpret_cast<uint4*>(&sh_Q[r][cs]) = bf16_u4_to_fp16_u4(*reinterpret_cast<const uint4*>(&sh_Q[r][cs]));
            }

            bar_sync_named(1, 384); // sh_S + sh_expG ready

            uint32_t y_h[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
            #pragma unroll
            for (int k = 0; k < D; k += 16) {
                const int rr = r0 + (lane & 15), cc = k + ((lane >> 4) * 8);
                uint32_t qa0, qa1, qa2, qa3;
                const uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_Q[rr][swz_col(rr, cc)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(qa0), "=r"(qa1), "=r"(qa2), "=r"(qa3) : "r"(aq));
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    const int sr = nt * 8 + (lane & 7), sc = k + (((lane >> 3) & 1) * 8);
                    const uint32_t bs = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_S[sr][swz_col(sr, sc)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bs));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
                                 : "+r"(y_h[nt][0]), "+r"(y_h[nt][1]) : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(b0), "r"(b1));
                }
            }

            bar_sync_named(2, 384); // sh_U_T ready (WG1 done reading sh_S)

            uint32_t p_h[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
            for (int m0 = 0; m0 <= r0; m0 += 16) {
                const int lr = lane & 15, pc = m0 + ((lane >> 4) * 8);
                uint32_t a0, a1, a2, a3;
                const uint32_t ap = static_cast<uint32_t>(__cvta_generic_to_shared(sh_P_pack + p_row_base + lr * p_row_stride + pc));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(ap));
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    const int ur = nt * 8 + (lane & 7), uc = m0 + (((lane >> 3) & 1) * 8);
                    const uint32_t bu = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_U_T[ur][swz_col(ur, uc)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(bu));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
                                 : "+r"(p_h[nt][0]), "+r"(p_h[nt][1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }

            const float eg0 = sh_expG[i0], eg1 = sh_expG[i1];
            if constexpr (COALESCED_Y_EPILOGUE) {
                // `sh_Q` (16 KiB) is 100% dead between `bar 2` and `bar 5`: stage 16x32 BF16 per warp
                // with 40-BF16 (80B) row stride (16B-aligned, conflict-free) -> coalesced 64B-line `uint4` stores!
                auto* sh_y = reinterpret_cast<__nv_bfloat16(*)[40]>(sh_Q);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = nt * 8 + t * 2;
                    const float2 yf0 = __half22float2(*reinterpret_cast<const __half2*>(&y_h[nt][0]));
                    const float2 pf0 = __half22float2(*reinterpret_cast<const __half2*>(&p_h[nt][0]));
                    *reinterpret_cast<__nv_bfloat162*>(&sh_y[i0][col]) =
                        __floats2bfloat162_rn(fmaf(yf0.x, eg0, pf0.x), fmaf(yf0.y, eg0, pf0.y));
                    const float2 yf1 = __half22float2(*reinterpret_cast<const __half2*>(&y_h[nt][1]));
                    const float2 pf1 = __half22float2(*reinterpret_cast<const __half2*>(&p_h[nt][1]));
                    *reinterpret_cast<__nv_bfloat162*>(&sh_y[i1][col]) =
                        __floats2bfloat162_rn(fmaf(yf1.x, eg1, pf1.x), fmaf(yf1.y, eg1, pf1.y));
                }
                __syncwarp();
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int idx = lane + pass * 32; // 0..63 (16 rows x 4 uint4/row)
                    const int rr  = idx >> 2;         // 0..15
                    const int cc  = (idx & 3) * 8;    // 0, 8, 16, 24
                    if (r0 + rr < len) {
                        *reinterpret_cast<uint4*>(
                            Y_raw_bf16 + (static_cast<size_t>(t0 + r0 + rr) * Hv + hv) * D + v0 + cc) =
                            *reinterpret_cast<const uint4*>(&sh_y[r0 + rr][cc]);
                    }
                }
            } else {
                const bool v0_ok = (i0 < len), v1_ok = (i1 < len);
                __nv_bfloat16* row_ptr0 = Y_raw_bf16 + (static_cast<size_t>(t0 + i0) * Hv + hv) * D + v0;
                __nv_bfloat16* row_ptr1 = Y_raw_bf16 + (static_cast<size_t>(t0 + i1) * Hv + hv) * D + v0;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = nt * 8 + t * 2;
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

            bar_sync_named(5, 128);
            if (ch + 1 < nc) issue_qp(ch + 1);

            bar_sync_named(3, 384); // done reading sh_U_T
        }
    }
}

static inline void launch_stage1_r3(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const float* decay, const float* beta, const GdnCk64V2WsPod& ws,
    int T, int Hk, int Hv, int nc, cudaStream_t stream
) {
    if (T <= 0 || Hk <= 0 || Hv <= 0 || (Hv % Hk) != 0 || nc <= 0) return;
    if (s1s2_carveout_env()) {
        static std::atomic<uint64_t> s_attr_mask{0ULL};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            const uint64_t bit = 1ULL << static_cast<unsigned>(dev);
            if ((s_attr_mask.load(std::memory_order_acquire) & bit) == 0ULL) {
                if (cudaFuncSetAttribute(gdn_ck64_stage1_wy_r3_a5_kernel,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) == cudaSuccess) {
                    s_attr_mask.fetch_or(bit, std::memory_order_release);
                }
            }
        }
    }
    gdn_ck64_stage1_wy_r3_a5_kernel<<<dim3(nc, Hv), 256, 0, stream>>>(Q, K, V, decay, beta, ws, T, Hk, Hv, nc);
}

static inline void launch_stage2_y3(
    float* S, const __nv_bfloat16* Q, const __nv_bfloat16* K,
    const GdnCk64V2WsPod& ws, __nv_bfloat16* Y_raw_bf16,
    int T, int Hk, int Hv, int nc, cudaStream_t stream
) {
    static_assert(stage2_y3_smem_bytes() == 53888, "stage2_y3_smem_bytes mismatch");
    if (T <= 0 || Hk <= 0 || Hv <= 0 || (Hv % Hk) != 0 || nc <= 0) return;
    static std::atomic<uint64_t> s_attr_mask{0ULL};
    int dev = 0;
    const bool dev_ok = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64);
    const uint64_t bit = dev_ok ? (1ULL << static_cast<unsigned>(dev)) : 0ULL;
    if (!dev_ok || (s_attr_mask.load(std::memory_order_acquire) & bit) == 0ULL) {
        const cudaError_t e1 = cudaFuncSetAttribute(
            gdn_ck64_stage2_scan_y3_a5_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 53888);
        if (e1 == cudaSuccess) {
            if (s1s2_carveout_env()) {
                (void)cudaFuncSetAttribute(gdn_ck64_stage2_scan_y3_a5_kernel,
                                           cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared);
            }
            if (dev_ok) s_attr_mask.fetch_or(bit, std::memory_order_release);
        }
    }
    gdn_ck64_stage2_scan_y3_a5_kernel<<<dim3(Hv, 4), 256, 53888, stream>>>(S, Q, K, ws, Y_raw_bf16, T, Hk, Hv, nc);
}

static inline cudaError_t launch_stage2_ws_a5(
    float* S, const __nv_bfloat16* Q, const __nv_bfloat16* K,
    const GdnCk64V2WsPod& ws, __nv_bfloat16* Y_raw_bf16,
    int T, int Hk, int Hv, int nc, cudaStream_t stream,
    int coalesced_y_override = -1
) {
    static_assert(stage2_ws_a5_smem_bytes() == 54912, "stage2_ws_a5_smem_bytes mismatch");
    if (T <= 0 || Hk <= 0 || Hv <= 0 || (Hv % Hk) != 0 || nc <= 0) return cudaSuccess;
    static std::atomic<uint64_t> s_attr_mask{0ULL};
    int dev = 0;
    const bool dev_ok = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64);
    const uint64_t bit = dev_ok ? (1ULL << static_cast<unsigned>(dev)) : 0ULL;
    if (!dev_ok || (s_attr_mask.load(std::memory_order_acquire) & bit) == 0ULL) {
        const cudaError_t e1 = cudaFuncSetAttribute(
            gdn_ck64_stage2_ws_a5_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 54912);
        const cudaError_t e2 = cudaFuncSetAttribute(
            gdn_ck64_stage2_ws_a5_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 54912);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            return (e1 != cudaSuccess) ? e1 : e2;
        }
        if (s1s2_carveout_env()) {
            (void)cudaFuncSetAttribute(gdn_ck64_stage2_ws_a5_kernel<false>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
            (void)cudaFuncSetAttribute(gdn_ck64_stage2_ws_a5_kernel<true>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
        }
        if (dev_ok) s_attr_mask.fetch_or(bit, std::memory_order_release);
    }
    const bool use_coalesced = (coalesced_y_override >= 0)
        ? (coalesced_y_override != 0)
        : optc_qwen4_z8_gdn_prefill_fast_a5();
    if (use_coalesced) {
        gdn_ck64_stage2_ws_a5_kernel<true><<<dim3(Hv, 4), 384, 54912, stream>>>(S, Q, K, ws, Y_raw_bf16, T, Hk, Hv, nc);
    } else {
        gdn_ck64_stage2_ws_a5_kernel<false><<<dim3(Hv, 4), 384, 54912, stream>>>(S, Q, K, ws, Y_raw_bf16, T, Hk, Hv, nc);
    }
    return cudaGetLastError();
}

} // namespace optc::kernels::gdn_a5
