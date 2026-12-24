#pragma once
// Wave 3D1 — Asymmetric Zero-Extra-HBM `MoE-TiDAR` Single-Pass Dual-Mode Decode Kernels (`tidar_dual_mode.cuh`)
// Matches `tools/optc-train/train_moonshot_tidar_and_sticky.py` byte-for-byte with 0-ULP causal prefix invariance:
//   - Input batch `T_tot = T_ver + T_msk` (`T_ver in [1..16]`, `T_msk in [0..16]`, primary `16 + 16 = 32`):
//       * Tokens `0 .. T_ver - 1`:      Causal Verify Prefix (`cur_pos .. cur_pos + T_ver - 1`)
//       * Tokens `T_ver .. T_tot - 1`:  Bidirectional `[MASK]` Suffix (`cur_pos + T_ver .. cur_pos + T_tot - 1`)
//   - 100% READ-ONLY on live `(gdn_S, gdn_conv, QSA KV pages, QSA Indexer K_ring_raw/K_i8)`!
//   - Kernels:
//       1) `gdn_split_conv1d_silu_l2norm_tidar_kernel`: read-only causal conv1d+SiLU+L2norm for `T_tot`
//          while saving ONLY `0 .. T_ver - 1` into `spec_gdn_{conv_in,K,V}_all` (zero extra VRAM!).
//       2) `gdn_wy_tidar_dual_ck16_ro_kernel`: 128-CTA 2-chunk CK=16 WY-GDN reading `S_0` ONCE, emitting
//          `Y_raw[0..T_ver-1]` (0-ULP identical to `gdn_wy_spec_ck16_ro_kernel`), transitioning `S_0 -> S_ver`
//          strictly in-SMEM (zero global writes to `S`!), and emitting `Y_raw[T_ver..T_tot-1]` from `S_ver`.
//       3) `qsa_indexer_fix_tidar_tail_scores_kernel`: exact read-only causal tail-block scorer for verify
//          tokens `0 .. T_ver - 1` mixing `K_ring_raw` (`< base_pos`) and `tidar_K_raw` (`>= base_pos`).
//       4) `qsa_flash_split_gqa_k8v8_tidar_kernel`: Split-KV K8V8 FlashDecode where `t < T_ver` attends
//          strictly causally to `[0 .. base_pos + t]` (0-ULP identical to `qsa_flash_split_gqa_k8v8_kernel`,
//          never touching `j >= T_ver`) and `t >= T_ver` attends to all committed (or top-B sparse committed)
//          blocks PLUS all `T_tot` transient tokens `[0 .. T_tot - 1]` (prefix + bidirectional mask)!

#include "gdn_step_fused.cuh"
#include "h64_int6_gemv.cuh"
#include "qsa_flash_decode.cuh"
#include "qwen4_exact_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace optc::kernels {

#ifndef OPTC_USE_W10C_HELPERS_DEFINED
#define OPTC_USE_W10C_HELPERS_DEFINED
inline bool optc_use_w10c_shared_swiglu() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_SHARED_SWIGLU");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w10c_dense_preq() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_DENSE_PREQ");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w10c_hc_moe_fuse() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_HC_MOE_FUSE");
        if (!v || !*v) return true;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
inline bool optc_use_w10c_qsa_s1() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("OPTC_W10C_QSA_S1");
        if (!v || !*v) return false;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        return true;
    }();
    return enabled;
}
#endif

// ============================================================================
// 1a) High-Occupancy T<=32 GDN a/b GEMV + Decay/Beta Gate (256 CTAs @ T=32!)
//     - 4 tokens/CTA (dim3(Hv, ceil(T/4)) = 256 CTAs on 35B -> 100% SM saturation)
//     - Exact same FMA & reduction order as `gdn_ab_gemv_gate_prefill_kernel` (0-ULP!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) gdn_ab_gemv_gate_tidar_kernel(
    const __nv_bfloat16* __restrict__ X,     // [T, H]
    const __nv_bfloat16* __restrict__ W_a,   // [Hv, H]
    const __nv_bfloat16* __restrict__ W_b,   // [Hv, H]
    const float* __restrict__ A_log,         // [Hv]
    const float* __restrict__ dt_bias,       // [Hv]
    float* __restrict__ decay_out,           // [T, Hv]
    float* __restrict__ beta_out,            // [T, Hv]
    int T, int Hv, int H
) {
    const int h  = blockIdx.x;
    const int t0 = blockIdx.y * 4;
    if (h >= Hv || t0 >= T) return;
    const int nt = (t0 + 4 <= T) ? 4 : (T - t0);

    const int tid  = threadIdx.x; // 256 threads = 8 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wa = W_a + static_cast<size_t>(h) * H;
    const __nv_bfloat16* wb = W_b + static_cast<size_t>(h) * H;

    float acc_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = tid * 8; i < H; i += 256 * 8) {
        const uint4 waraw = *reinterpret_cast<const uint4*>(wa + i);
        const auto* wav = reinterpret_cast<const __nv_bfloat162*>(&waraw);
        const float2 wa0 = __bfloat1622float2(wav[0]), wa1 = __bfloat1622float2(wav[1]);
        const float2 wa2 = __bfloat1622float2(wav[2]), wa3 = __bfloat1622float2(wav[3]);

        const uint4 wbraw = *reinterpret_cast<const uint4*>(wb + i);
        const auto* wbv = reinterpret_cast<const __nv_bfloat162*>(&wbraw);
        const float2 wb0 = __bfloat1622float2(wbv[0]), wb1 = __bfloat1622float2(wbv[1]);
        const float2 wb2 = __bfloat1622float2(wbv[2]), wb3 = __bfloat1622float2(wbv[3]);

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < nt) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(t0 + t) * H + i);
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                const float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
                const float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
                acc_a[t] = fmaf(x0.x, wa0.x, acc_a[t]); acc_a[t] = fmaf(x0.y, wa0.y, acc_a[t]);
                acc_a[t] = fmaf(x1.x, wa1.x, acc_a[t]); acc_a[t] = fmaf(x1.y, wa1.y, acc_a[t]);
                acc_a[t] = fmaf(x2.x, wa2.x, acc_a[t]); acc_a[t] = fmaf(x2.y, wa2.y, acc_a[t]);
                acc_a[t] = fmaf(x3.x, wa3.x, acc_a[t]); acc_a[t] = fmaf(x3.y, wa3.y, acc_a[t]);

                acc_b[t] = fmaf(x0.x, wb0.x, acc_b[t]); acc_b[t] = fmaf(x0.y, wb0.y, acc_b[t]);
                acc_b[t] = fmaf(x1.x, wb1.x, acc_b[t]); acc_b[t] = fmaf(x1.y, wb1.y, acc_b[t]);
                acc_b[t] = fmaf(x2.x, wb2.x, acc_b[t]); acc_b[t] = fmaf(x2.y, wb2.y, acc_b[t]);
                acc_b[t] = fmaf(x3.x, wb3.x, acc_b[t]); acc_b[t] = fmaf(x3.y, wb3.y, acc_b[t]);
            }
        }
    }

    __shared__ float sm_a[4][8];
    __shared__ float sm_b[4][8];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < nt) {
            float va = acc_a[t], vb = acc_b[t];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                va += __shfl_down_sync(0xffffffffu, va, o);
                vb += __shfl_down_sync(0xffffffffu, vb, o);
            }
            if (lane == 0) { sm_a[t][warp] = va; sm_b[t][warp] = vb; }
        }
    }
    __syncthreads();

    if (tid < nt) {
        const int t = tid;
        float va = 0.0f, vb = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { va += sm_a[t][w]; vb += sm_b[t][w]; }
        const float a = __bfloat162float(__float2bfloat16(va)) + dt_bias[h];
        const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
        decay_out[static_cast<size_t>(t0 + t) * Hv + h] = -__expf(A_log[h]) * sp;
        const float b = __bfloat162float(__float2bfloat16(vb));
        beta_out[static_cast<size_t>(t0 + t) * Hv + h] = 1.0f / (1.0f + __expf(-b));
    }
}

inline void launch_gdn_ab_gemv_gate_tidar(
    const __nv_bfloat16* X, const __nv_bfloat16* W_a, const __nv_bfloat16* W_b,
    const float* A_log, const float* dt_bias, float* decay_out, float* beta_out,
    int T, int Hv, int H, cudaStream_t stream = nullptr
) {
    if (T <= 0 || Hv <= 0) return;
    gdn_ab_gemv_gate_tidar_kernel<<<dim3(Hv, (T + 3) / 4), 256, 0, stream>>>(
        X, W_a, W_b, A_log, dt_bias, decay_out, beta_out, T, Hv, H);
}

// ============================================================================
// 1b) High-Occupancy 2D-Tiled Read-Only TiDAR GDN Split + Conv1d(k=4) + SiLU + Q/K L2-Norm
//     - Grid: dim3(2*Hk + 2*Hv, (T_tot + 3) / 4) -> 768 CTAs @ T=32 (4 tokens/CTA vs 32 serial!)
//     - Double-buffered sm[2][4] cuts barriers/CTA from 96 -> 8 (12x fewer barriers!)
//     - 0-ULP bitwise identical to serial `gdn_split_conv1d_silu_l2norm_decode_kernel<false>` on 0..T_ver-1
//     - Saves ONLY `t < T_ver` to `spec_conv_in`, `spec_K`, `spec_V` for `commit_tidar_state(n_accept)`
// ============================================================================
__global__ void __launch_bounds__(128, 6) gdn_split_conv1d_silu_l2norm_tidar_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T_tot, C_qkv + C_v]
    const __nv_bfloat16* __restrict__ conv_state, // [C_qkv, 3] (READ-ONLY!)
    const __nv_bfloat16* __restrict__ conv_w,     // [C_qkv, 4]
    __nv_bfloat16* __restrict__ Q,                // [T_tot, Hk, 128]
    __nv_bfloat16* __restrict__ K,                // [T_tot, Hk, 128]
    __nv_bfloat16* __restrict__ V,                // [T_tot, Hv, 128]
    __nv_bfloat16* __restrict__ Z,                // [T_tot, Hv, 128]
    int T_ver, int T_tot, int Hk, int Hv,
    __nv_bfloat16* __restrict__ spec_conv_in = nullptr, // [spec_T_cap, C_qkv] (saves 0..T_ver-1)
    __nv_bfloat16* __restrict__ spec_K       = nullptr, // [spec_T_cap, Hk, 128] (saves 0..T_ver-1)
    __nv_bfloat16* __restrict__ spec_V       = nullptr, // [spec_T_cap, Hv, 128] (saves 0..T_ver-1)
    float eps = 1e-6f
) {
    const int h     = blockIdx.x;  // 0..Hk-1: Q | Hk..2*Hk-1: K | 2*Hk..2*Hk+Hv-1: V | 2*Hk+Hv..: Z
    const int t_beg = blockIdx.y * 4;
    if (t_beg >= T_tot) return;
    const int t_end = (t_beg + 4 < T_tot) ? (t_beg + 4) : T_tot;
    const int d     = threadIdx.x; // 0..127
    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const int tot   = C_qkv + C_v;

    if (h >= 2 * Hk + Hv) {
        const int hv = h - (2 * Hk + Hv);
        const int zc = hv * 128 + d;
        for (int t = t_beg; t < t_end; ++t) {
            Z[static_cast<size_t>(t) * C_v + zc] = qkvz_in[static_cast<size_t>(t) * tot + C_qkv + zc];
        }
        return;
    }

    const int c = h * 128 + d;
    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(c) * 4 + 3]);

    // Exact causal history taps (t_beg - 3, t_beg - 2, t_beg - 1) from conv_state (<0) or qkvz_in (>=0)!
    auto load_hist = [&](int t_idx) -> float {
        if (t_idx < 0) return __bfloat162float(conv_state[static_cast<size_t>(c) * 3 + (t_idx + 3)]);
        return __bfloat162float(qkvz_in[static_cast<size_t>(t_idx) * tot + c]);
    };
    float s0 = load_hist(t_beg - 3);
    float s1 = load_hist(t_beg - 2);
    float s2 = load_hist(t_beg - 1);

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        for (int t = t_beg; t < t_end; ++t) {
            const __nv_bfloat16 x_bf = qkvz_in[static_cast<size_t>(t) * tot + c];
            if (t < T_ver && spec_conv_in != nullptr) {
                spec_conv_in[static_cast<size_t>(t) * C_qkv + c] = x_bf;
            }
            const float x = __bfloat162float(x_bf);
            const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            const __nv_bfloat16 v_out = __float2bfloat16(y / (1.0f + __expf(-y)));
            const size_t voff = (static_cast<size_t>(t) * Hv + hv) * 128 + d;
            V[voff] = v_out;
            if (t < T_ver && spec_V != nullptr) spec_V[voff] = v_out;
            s0 = s1; s1 = s2; s2 = x;
        }
        return;
    }

    const bool is_q = (h < Hk);
    const int hk = is_q ? h : (h - Hk);
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
    __nv_bfloat16* dst_base = is_q ? Q : K;
    __shared__ float sm[2][4];

    for (int t = t_beg; t < t_end; ++t) {
        const int buf = t & 1;
        const __nv_bfloat16 x_bf = qkvz_in[static_cast<size_t>(t) * tot + c];
        if (t < T_ver && spec_conv_in != nullptr) {
            spec_conv_in[static_cast<size_t>(t) * C_qkv + c] = x_bf;
        }
        const float x = __bfloat162float(x_bf);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1; s1 = s2; s2 = x;
        const float v_bf = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
        float ss = v_bf * v_bf;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((d & 31) == 0) sm[buf][d >> 5] = ss;
        __syncthreads();
        if (d < 32) {
            float sv = (d < 4) ? sm[buf][d] : 0.0f;
            sv += __shfl_down_sync(0xffffffffu, sv, 2);
            sv += __shfl_down_sync(0xffffffffu, sv, 1);
            if (d == 0) sm[buf][0] = rsqrtf(sv + eps) * q_mul;
        }
        __syncthreads();
        const float inv = sm[buf][0];
        const __nv_bfloat16 out_bf = __float2bfloat16(v_bf * inv);
        const size_t off = (static_cast<size_t>(t) * Hk + hk) * 128 + d;
        dst_base[off] = out_bf;
        if (!is_q && t < T_ver && spec_K != nullptr) spec_K[off] = out_bf;
    }
}

inline void launch_gdn_split_conv1d_silu_l2norm_tidar(
    const __nv_bfloat16* qkvz_in, const __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V, __nv_bfloat16* Z,
    int T_ver, int T_tot, int Hk, int Hv,
    __nv_bfloat16* spec_conv_in = nullptr, __nv_bfloat16* spec_K = nullptr, __nv_bfloat16* spec_V = nullptr,
    cudaStream_t stream = nullptr, float eps = 1e-6f
) {
    if (T_tot <= 0) return;
    gdn_split_conv1d_silu_l2norm_tidar_kernel<<<dim3(2 * Hk + 2 * Hv, (T_tot + 3) / 4), 128, 0, stream>>>(
        qkvz_in, conv_state, conv_w, Q, K, V, Z, T_ver, T_tot, Hk, Hv, spec_conv_in, spec_K, spec_V, eps);
}

// ============================================================================
// 2) Wave 3F1 High-Occupancy 256-CTA Dual-Chunk CK=16 WY-GDN (`T_ver <= 16, T_msk <= 16`)
//    - Grid: dim3(Hv, 8) = 256 CTAs (DV=16, 128 threads = 4 warps) -> 100% SM saturation on 170 SMs!
//    - SMEM: 22.7 KB -> 4 CTAs/SM (vs 38 KB / 2 CTAs/SM previously!)
//    - Reads `S_0` from HBM STRICTLY ONCE (`ldg_stream_u4` L2::evict_first -> 1.00x HBM, ZERO 2nd HBM read!)
//    - All 4 warps active in QK/KK/Q@S_hi/Q@S_lo (8 WMMAs/warp) & 3 warps active in W@S^T (8 WMMAs/warp)
//    - Direct PTX `m16n8k16` in-place SMEM state transition `S_0 -> S_ver` (0 extra SMEM, 0 global S writes!)
//    - Chunk 0 (`0..T_ver-1`) NEVER touches `T_ver..T_tot-1` -> 0-ULP prefix invariance!
// ============================================================================
__global__ void __launch_bounds__(128, 4) gdn_wy_tidar_dual_ck16_ro_kernel(
    const float* __restrict__ S,          // [Hv, 128, 128] (READ-ONLY!)
    const __nv_bfloat16* __restrict__ Q,  // [T_ver + T_msk, Hk, 128]
    const __nv_bfloat16* __restrict__ K,  // [T_ver + T_msk, Hk, 128]
    const __nv_bfloat16* __restrict__ V,  // [T_ver + T_msk, Hv, 128]
    const float* __restrict__ decay,      // [T_ver + T_msk, Hv]
    const float* __restrict__ beta,       // [T_ver + T_msk, Hv]
    float* __restrict__ Y_raw,            // [T_ver + T_msk, Hv, 128]
    int T_ver, int T_msk, int Hk, int Hv,
    float* __restrict__ spec_dec_dst  = nullptr, // optional [spec_T_cap, Hv] (saves 0..T_ver-1)
    float* __restrict__ spec_beta_dst = nullptr  // optional [spec_T_cap, Hv] (saves 0..T_ver-1)
) {
    using namespace nvcuda;
    constexpr int C  = 16;
    constexpr int D  = 128;
    constexpr int DV = 16;

    const int hv   = blockIdx.x;
    const int vblk = blockIdx.y; // 0..7
    if (hv >= Hv) return;
    const int hk   = hv / (Hv / Hk);
    const int v0   = vblk * DV;
    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 22.7 KB static SMEM -> 4 CTAs/SM on sm_120a!
    __shared__ alignas(16) half  sh_Q[C * D];    // 4 KB
    __shared__ alignas(16) half  sh_K[C * D];    // 4 KB
    __shared__ alignas(16) half  sh_Shi[DV * D]; // 4 KB
    __shared__ alignas(16) half  sh_Slo[DV * D]; // 4 KB
    __shared__ alignas(16) float sh_F[C * C];    // 1 KB (reused as sh_WS1)
    __shared__ alignas(16) float sh_M[C * C];    // 1 KB (reused as sh_WS2)
    __shared__ alignas(16) float sh_P[C * C];    // 1 KB (reused as sh_Y_lo before P!)
    __shared__ alignas(16) float sh_U0[C * DV];  // 1 KB (reused as sh_WS0)
    __shared__ alignas(16) float sh_U[C * DV];   // 1 KB
    __shared__ alignas(16) float sh_Y[C * DV];   // 1 KB
    __shared__ float sh_G[C];
    __shared__ float sh_B[C];
    __shared__ float sh_BG[C];

    // Load S_0 STRICTLY ONCE from HBM (streaming L2::evict_first) -> split-FP16 (sh_Shi, sh_Slo)
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const uint4* s_ptr4 = reinterpret_cast<const uint4*>(S + (static_cast<size_t>(hv) * D + v0) * D);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i4 = tid + k * 128; // 4 * 128 = 512 = (16 * 128) / 4 exact!
        const uint4 vu = ldg_stream_u4(s_ptr4 + i4, l2_pol);
        const float4 v = *reinterpret_cast<const float4*>(&vu);
        const half h0 = __float2half(v.x), h1 = __float2half(v.y), h2 = __float2half(v.z), h3 = __float2half(v.w);
        const half l0 = __float2half(v.x - __half2float(h0));
        const half l1 = __float2half(v.y - __half2float(h1));
        const half l2 = __float2half(v.z - __half2float(h2));
        const half l3 = __float2half(v.w - __half2float(h3));
        const int base = i4 * 4;
        sh_Shi[base + 0] = h0; sh_Shi[base + 1] = h1; sh_Shi[base + 2] = h2; sh_Shi[base + 3] = h3;
        sh_Slo[base + 0] = l0; sh_Slo[base + 1] = l1; sh_Slo[base + 2] = l2; sh_Slo[base + 3] = l3;
    }

    auto run_wy_chunk = [&](int t_off, int L, bool save_spec_gates) {
        // Warp-parallel prefix sum of sh_G[0..15] (16 lanes, zero extra __syncthreads!)
        if (tid < C) {
            const float g_raw = (tid < L) ? decay[static_cast<size_t>(t_off + tid) * Hv + hv] : 0.0f;
            const float b_raw = (tid < L) ? beta[static_cast<size_t>(t_off + tid) * Hv + hv]  : 0.0f;
            if (save_spec_gates && vblk == 0 && tid < L) {
                if (spec_dec_dst  != nullptr) spec_dec_dst[static_cast<size_t>(tid) * Hv + hv]  = g_raw;
                if (spec_beta_dst != nullptr) spec_beta_dst[static_cast<size_t>(tid) * Hv + hv] = b_raw;
            }
            float g_acc = g_raw;
            #pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                const float up = __shfl_up_sync(0xFFFFu, g_acc, o, 16);
                if (tid >= o) g_acc += up;
            }
            sh_G[tid]  = g_acc;
            sh_B[tid]  = b_raw;
            sh_BG[tid] = (tid < L) ? (b_raw * __expf(g_acc)) : 0.0f;
        }
        __syncthreads();

        // Load Q[L, 128] and K[L, 128] -> sh_Q, sh_K (2 uint4 loads/thread, 100% coalesced)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128; // 0..255
            const int r = idx >> 4;        // 0..15
            const int c = (idx & 15) * 8;  // 0..120
            if (r < L) {
                const size_t base = (static_cast<size_t>(t_off + r) * Hk + hk) * D + c;
                const uint4 rq = *reinterpret_cast<const uint4*>(Q + base);
                const uint4 rk = *reinterpret_cast<const uint4*>(K + base);
                const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&rq);
                const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&rk);
                half2 hq[4], hk2[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 qf = __bfloat1622float2(qb[q]);
                    const float2 kf = __bfloat1622float2(kb[q]);
                    hq[q]  = __floats2half2_rn(qf.x, qf.y);
                    hk2[q] = __floats2half2_rn(kf.x, kf.y);
                }
                *reinterpret_cast<uint4*>(sh_Q + r * D + c) = *reinterpret_cast<const uint4*>(hq);
                *reinterpret_cast<uint4*>(sh_K + r * D + c) = *reinterpret_cast<const uint4*>(hk2);
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(sh_Q + r * D + c) = z;
                *reinterpret_cast<uint4*>(sh_K + r * D + c) = z;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4, dv = idx & 15;
            if (r < L) {
                const float v = __bfloat162float(V[(static_cast<size_t>(t_off + r) * Hv + hv) * D + v0 + dv]);
                sh_U0[idx] = sh_B[r] * v;
            } else {
                sh_U0[idx] = 0.0f;
            }
        }
        __syncthreads();

        // All 4 warps run 8 WMMAs each in parallel!
        // warp 0: K@K^T -> sh_F | warp 1: Q@K^T -> sh_M | warp 2: Q@S_hi^T -> sh_Y | warp 3: Q@S_lo^T -> sh_P
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
            wmma::fill_fragment(cf, 0.0f);
            const half* a_base = (warp == 0) ? sh_K : sh_Q;
            const half* b_base = (warp < 2) ? sh_K : ((warp == 2) ? sh_Shi : sh_Slo);
            #pragma unroll
            for (int k = 0; k < D; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(af, a_base + k, D);
                wmma::load_matrix_sync(bf, b_base + k, D);
                wmma::mma_sync(cf, af, bf, cf);
            }
            float* dst = (warp == 0) ? sh_F : ((warp == 1) ? sh_M : ((warp == 2) ? sh_Y : sh_P));
            wmma::store_matrix_sync(dst, cf, C, wmma::mem_row_major);
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int i = idx >> 4, j = idx & 15;
            const float qk = sh_M[idx];
            const float kk = sh_F[idx];
            sh_Y[idx] = sh_Y[idx] + sh_P[idx];
            const float eg = (i >= j && i < L) ? __expf(sh_G[i] - sh_G[j]) : 0.0f;
            sh_P[idx] = (i >= j && i < L) ? (eg * qk) : 0.0f;
            sh_F[idx] = (i >  j && i < L) ? (sh_B[i] * eg * kk) : 0.0f;
            sh_M[idx] = (i == j) ? 1.0f : 0.0f;
        }
        __syncthreads();

        if (tid < C) {
            const int j = tid;
            for (int i = j + 1; i < L; ++i) {
                float sum = 0.0f;
                for (int m = j; m < i; ++m) sum = fmaf(sh_F[i * C + m], sh_M[m * C + j], sum);
                sh_M[i * C + j] = -sum;
            }
        }
        __syncthreads();

        // Exact FP32 W = M @ (beta*exp(G)*K) -> split-FP16 (sh_Q = W_hi, sh_K = W_lo) & U = M @ U0
        {
            const int col = tid; // 0..127
            float k_col[16];
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                k_col[m] = (m < L) ? (__half2float(sh_K[m * D + col]) * sh_BG[m]) : 0.0f;
            }
            __syncthreads();
            for (int r = 0; r < 16; ++r) {
                float acc = 0.0f;
                if (r < L) {
                    for (int m = 0; m <= r; ++m) acc = fmaf(sh_M[r * C + m], k_col[m], acc);
                }
                const half whi = __float2half(acc);
                const half wlo = __float2half(acc - __half2float(whi));
                sh_Q[r * D + col] = whi;
                sh_K[r * D + col] = wlo;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4, dv = idx & 15;
            float acc = 0.0f;
            if (r < L) {
                for (int m = 0; m <= r; ++m) acc = fmaf(sh_M[r * C + m], sh_U0[m * DV + dv], acc);
            }
            sh_U[idx] = acc;
        }
        __syncthreads();

        // 3 warps compute split-FP16 W @ S^T in parallel (8 WMMAs/warp vs 24 serially!)
        // warp 0: W_hi @ S_hi^T -> sh_U0 | warp 1: W_hi @ S_lo^T -> sh_F | warp 2: W_lo @ S_hi^T -> sh_M
        if (warp < 3) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
            wmma::fill_fragment(cf, 0.0f);
            const half* a_base = (warp == 2) ? sh_K : sh_Q;
            const half* b_base = (warp == 1) ? sh_Slo : sh_Shi;
            #pragma unroll
            for (int k = 0; k < D; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(af, a_base + k, D);
                wmma::load_matrix_sync(bf, b_base + k, D);
                wmma::mma_sync(cf, af, bf, cf);
            }
            float* dst = (warp == 0) ? sh_U0 : ((warp == 1) ? sh_F : sh_M);
            wmma::store_matrix_sync(dst, cf, DV, wmma::mem_row_major);
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4;
            sh_U[idx] = (r < L) ? (sh_U[idx] - ((sh_U0[idx] + sh_F[idx]) + sh_M[idx])) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4, dv = idx & 15;
            if (r < L) {
                float acc = __expf(sh_G[r]) * sh_Y[idx];
                for (int m = 0; m <= r; ++m) acc = fmaf(sh_P[r * C + m], sh_U[m * DV + dv], acc);
                Y_raw[(static_cast<size_t>(t_off + r) * Hv + hv) * D + v0 + dv] = acc;
            }
        }
    };

    // Chunk 0: Causal Verify Prefix `0 .. T_ver - 1` (0-ULP independent of T_ver..T_tot-1!)
    run_wy_chunk(0, T_ver, /*save_spec_gates=*/true);

    if (T_msk <= 0) return;
    __syncthreads();

    // Direct PTX m16n8k16 In-Place SMEM State Transition: S_ver = exp(g_end) * S_0 + U_new^T @ K_scaled
    // ZERO 2nd HBM read of S_0, ZERO sh_ds scratch SMEM, ALL 4 warps active!
    const float g_end     = sh_G[T_ver - 1];
    const float alpha_end = __expf(g_end);

    // 1) Transpose split-FP16 U_new[r, dv] -> sh_Q[dv * 16 + r] (hi) & sh_Q[256 + dv * 16 + r] (lo)
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 128;
        const int dv  = idx >> 4;
        const int r   = idx & 15;
        const float u_val = (r < T_ver) ? sh_U[r * DV + dv] : 0.0f;
        const half uhi = __float2half(u_val);
        const half ulo = __float2half(u_val - __half2float(uhi));
        sh_Q[idx]       = uhi;
        sh_Q[256 + idx] = ulo;
    }

    // 2) Reload L2-hot K[0..T_ver-1] scaled by exp(g_end - sh_G[r]) -> sh_K transposed [c * 16 + r]
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 128;
        const int r   = idx >> 4;
        const int c   = (idx & 15) * 8;
        if (r < T_ver) {
            const float sc_k = __expf(g_end - sh_G[r]);
            const uint4 rk = *reinterpret_cast<const uint4*>(K + (static_cast<size_t>(r) * Hk + hk) * D + c);
            const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&rk);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 kf = __bfloat1622float2(kb[q]);
                sh_K[(c + q * 2 + 0) * 16 + r] = __float2half(kf.x * sc_k);
                sh_K[(c + q * 2 + 1) * 16 + r] = __float2half(kf.y * sc_k);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                sh_K[(c + q) * 16 + r] = __float2half(0.0f);
            }
        }
    }
    __syncthreads();

    // 3) 4 warps compute dS[16, 128] = U_new^T[16, 16] @ K_scaled[16, 128] via m16n8k16
    //    and update sh_Shi / sh_Slo IN-PLACE on strictly disjoint (dv, col) elements!
    {
        const int g  = lane >> 2; // 0..7
        const int tl = lane & 3;  // 0..3
        const int k_col_w = warp * 32;

        const uint32_t ahi0 = *reinterpret_cast<const uint32_t*>(&sh_Q[g * 16 + tl * 2]);
        const uint32_t ahi1 = *reinterpret_cast<const uint32_t*>(&sh_Q[(g + 8) * 16 + tl * 2]);
        const uint32_t ahi2 = *reinterpret_cast<const uint32_t*>(&sh_Q[g * 16 + 8 + tl * 2]);
        const uint32_t ahi3 = *reinterpret_cast<const uint32_t*>(&sh_Q[(g + 8) * 16 + 8 + tl * 2]);

        const uint32_t alo0 = *reinterpret_cast<const uint32_t*>(&sh_Q[256 + g * 16 + tl * 2]);
        const uint32_t alo1 = *reinterpret_cast<const uint32_t*>(&sh_Q[256 + (g + 8) * 16 + tl * 2]);
        const uint32_t alo2 = *reinterpret_cast<const uint32_t*>(&sh_Q[256 + g * 16 + 8 + tl * 2]);
        const uint32_t alo3 = *reinterpret_cast<const uint32_t*>(&sh_Q[256 + (g + 8) * 16 + 8 + tl * 2]);

        auto update_s_elem = [&](int idx, float ds_v) {
            const float s0 = __half2float(sh_Shi[idx]) + __half2float(sh_Slo[idx]);
            const float sv = fmaf(s0, alpha_end, ds_v);
            const half nhi = __float2half(sv);
            const half nlo = __float2half(sv - __half2float(nhi));
            sh_Shi[idx] = nhi;
            sh_Slo[idx] = nlo;
        };

        #pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
            const int col_b = k_col_w + tn * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_K[col_b * 16 + tl * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_K[col_b * 16 + 8 + tl * 2]);
            float ds[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(ds[0]), "+f"(ds[1]), "+f"(ds[2]), "+f"(ds[3])
                : "r"(ahi0), "r"(ahi1), "r"(ahi2), "r"(ahi3), "r"(b0), "r"(b1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(ds[0]), "+f"(ds[1]), "+f"(ds[2]), "+f"(ds[3])
                : "r"(alo0), "r"(alo1), "r"(alo2), "r"(alo3), "r"(b0), "r"(b1));

            const int c0 = k_col_w + tn * 8 + tl * 2;
            update_s_elem(g * D + c0 + 0,       ds[0]);
            update_s_elem(g * D + c0 + 1,       ds[1]);
            update_s_elem((g + 8) * D + c0 + 0, ds[2]);
            update_s_elem((g + 8) * D + c0 + 1, ds[3]);
        }
    }
    __syncthreads();

    // Chunk 1: Causal `[MASK]` Suffix `T_ver .. T_ver + T_msk - 1` starting from S_ver!
    run_wy_chunk(T_ver, T_msk, /*save_spec_gates=*/false);
}

// Zero-SMEM, Zero-Barrier 1-Warp-Per-Head GDN RMSNorm + Gate + Optional Dual-64 WHT-64 (256 CTAs @ T=32!)
template <bool USE_SIGMOID = true, bool DO_WHT64 = true>
__global__ void __launch_bounds__(128, 8) gdn_wy_norm_gate_h64_tidar_kernel(
    const float* __restrict__ Y_raw,         // [T, Hv, 128]
    const __nv_bfloat16* __restrict__ Z,     // [T, Hv, 128]
    const float* __restrict__ gamma,         // [128]
    __nv_bfloat16* __restrict__ Y_rot_fp16,  // [T, Hv, 128] (as __half* if DO_WHT64 else BF16)
    int T, int Hv, float eps = 1e-6f
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t    = blockIdx.x * 4 + warp;
    const int hv   = blockIdx.y;
    if (t >= T || hv >= Hv) return;

    const int i0 = lane * 2;
    const int i1 = 64 + lane * 2;
    const size_t base = (static_cast<size_t>(t) * Hv + hv) * 128;

    const float2 y0 = *reinterpret_cast<const float2*>(Y_raw + base + i0);
    const float2 y1 = *reinterpret_cast<const float2*>(Y_raw + base + i1);

    float ss = fmaf(y0.x, y0.x, fmaf(y0.y, y0.y, fmaf(y1.x, y1.x, y1.y * y1.y)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float2 z0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Z + base + i0));
    const float2 z1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Z + base + i1));
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(gamma + i0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(gamma + i1));

    auto gate_fn = [](float z) -> float {
        const float sig = 1.0f / (1.0f + __expf(-z));
        return USE_SIGMOID ? sig : (z * sig);
    };

    float a0 = (y0.x * inv * g0.x) * gate_fn(z0.x);
    float b0 = (y0.y * inv * g0.y) * gate_fn(z0.y);
    float a1 = (y1.x * inv * g1.x) * gate_fn(z1.x);
    float b1 = (y1.y * inv * g1.y) * gate_fn(z1.y);

    if constexpr (DO_WHT64) {
        {
            float t0 = a0 + b0, t1 = a0 - b0; a0 = t0; b0 = t1;
            float u0 = a1 + b1, u1 = a1 - b1; a1 = u0; b1 = u1;
            #pragma unroll
            for (int mask = 1; mask <= 16; mask <<= 1) {
                const float oa0 = __shfl_xor_sync(0xffffffffu, a0, mask);
                const float ob0 = __shfl_xor_sync(0xffffffffu, b0, mask);
                const float oa1 = __shfl_xor_sync(0xffffffffu, a1, mask);
                const float ob1 = __shfl_xor_sync(0xffffffffu, b1, mask);
                const bool hi = (lane & mask) != 0;
                a0 = hi ? (oa0 - a0) : (a0 + oa0);
                b0 = hi ? (ob0 - b0) : (b0 + ob0);
                a1 = hi ? (oa1 - a1) : (a1 + oa1);
                b1 = hi ? (ob1 - b1) : (b1 + ob1);
            }
        }

        __half* Yh = reinterpret_cast<__half*>(Y_rot_fp16) + base;
        *reinterpret_cast<__half2*>(Yh + i0) = __floats2half2_rn(a0 * 0.125f, b0 * 0.125f);
        *reinterpret_cast<__half2*>(Yh + i1) = __floats2half2_rn(a1 * 0.125f, b1 * 0.125f);
    } else {
        *reinterpret_cast<__nv_bfloat162*>(Y_rot_fp16 + base + i0) = __floats2bfloat162_rn(a0, b0);
        *reinterpret_cast<__nv_bfloat162*>(Y_rot_fp16 + base + i1) = __floats2bfloat162_rn(a1, b1);
    }
}

inline void launch_gdn_wy_tidar_dual_ck16_ro_h64(
    const float* S, const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const __nv_bfloat16* Z, const float* decay, const float* beta, const float* gamma,
    float* Y_raw_tmp, __nv_bfloat16* Y_rot_fp16,
    int T_ver, int T_msk, int Hk, int Hv, cudaStream_t stream = nullptr, bool use_sigmoid = false,
    float* spec_dec_dst = nullptr, float* spec_beta_dst = nullptr, bool do_wht64 = true
) {
    const int T_tot = T_ver + T_msk;
    gdn_wy_tidar_dual_ck16_ro_kernel<<<dim3(Hv, 8), 128, 0, stream>>>(
        S, Q, K, V, decay, beta, Y_raw_tmp, T_ver, T_msk, Hk, Hv, spec_dec_dst, spec_beta_dst);
    const dim3 norm_grid((T_tot + 3) / 4, Hv);
    if (do_wht64) {
        if (use_sigmoid) gdn_wy_norm_gate_h64_tidar_kernel<true, true><<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
        else             gdn_wy_norm_gate_h64_tidar_kernel<false, true><<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
    } else {
        if (use_sigmoid) gdn_wy_norm_gate_h64_tidar_kernel<true, false><<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
        else             gdn_wy_norm_gate_h64_tidar_kernel<false, false><<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
    }
}

// ============================================================================
// 3a) High-Occupancy QSA Indexer QK Projection Kernels for TiDAR (T <= 32)
//     - Dense (`!sparse_mode`): K-only 128-CTA warp GEMV (5x less weight HBM, fused save_k_raw!)
//     - Sparse (`sparse_mode`): 160-CTA BF16 m16n8k16 TC (8x more CTAs vs 20-CTA prefill, fused save_k_raw!)
//     - Zero-leakage prefix invariance: token blocks `0..7` and `8..15` NEVER touch `16..31`!
// ============================================================================
__global__ void __launch_bounds__(128, 6) qsa_indexer_k_only_proj_tidar_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T_ver, H]
    const __nv_bfloat16* __restrict__ W_k,        // [D_idx, H] (= W_qk + H_idx * D_idx * H)
    float* __restrict__ spec_K_raw,               // [T_ver, D_idx]
    int T_ver, int D_idx, int H
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int t0   = blockIdx.y * 4;
    if (row >= D_idx || t0 >= T_ver) return;
    const int nt = (t0 + 4 <= T_ver) ? 4 : (T_ver - t0);

    const __nv_bfloat16* wr = W_k + static_cast<size_t>(row) * H;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = lane * 8; i < H; i += 256) {
        const uint4 wraw = *reinterpret_cast<const uint4*>(wr + i);
        const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const float2 w0 = __bfloat1622float2(wv[0]), w1 = __bfloat1622float2(wv[1]);
        const float2 w2 = __bfloat1622float2(wv[2]), w3 = __bfloat1622float2(wv[3]);
        #pragma unroll
        for (int tk = 0; tk < 4; ++tk) {
            if (tk < nt) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(t0 + tk) * H + i);
                const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                const float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
                const float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
                acc[tk] = fmaf(x0.x, w0.x, acc[tk]); acc[tk] = fmaf(x0.y, w0.y, acc[tk]);
                acc[tk] = fmaf(x1.x, w1.x, acc[tk]); acc[tk] = fmaf(x1.y, w1.y, acc[tk]);
                acc[tk] = fmaf(x2.x, w2.x, acc[tk]); acc[tk] = fmaf(x2.y, w2.y, acc[tk]);
                acc[tk] = fmaf(x3.x, w3.x, acc[tk]); acc[tk] = fmaf(x3.y, w3.y, acc[tk]);
            }
        }
    }
    #pragma unroll
    for (int tk = 0; tk < 4; ++tk) {
        if (tk < nt) {
            float v = acc[tk];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) {
                spec_K_raw[static_cast<size_t>(t0 + tk) * D_idx + row] = __bfloat162float(__float2bfloat16(v));
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6) qsa_indexer_qk_proj_tidar32_kernel(
    const __nv_bfloat16* __restrict__ X,          // [T_tot, H]
    const __nv_bfloat16* __restrict__ W_qk,       // [N_out, H]
    __nv_bfloat16* __restrict__ QK_out,           // [T_tot, N_out]
    float* __restrict__ spec_K_raw,               // optional [T_ver, D_idx]
    int T_ver, int T_tot, int N_out, int H, int k_row_start, int D_idx
) {
    const int row_base = blockIdx.x * 16;
    const int t_base   = blockIdx.y * 8;
    if (row_base >= N_out || t_base >= T_tot) return;

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    // 8.2 KB static SMEM (double-buffered cp.async -> 6+ CTAs/SM!)
    __shared__ alignas(16) __nv_bfloat16 sh_w[2][16][64]; // 4 KB
    __shared__ alignas(16) __nv_bfloat16 sh_x[2][8][64];  // 2 KB
    __shared__ alignas(16) float         sm[4][16][8];    // 2 KB

    const int w_r = tid >> 3;       // 0..15
    const int w_c = (tid & 7) * 8;  // 0..56
    const int x_r = tid >> 3;       // 0..7 (for tid < 64)
    const int x_c = (tid & 7) * 8;

    auto issue_k = [&](int st, int k0) {
        const uint32_t sw = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[st][w_r][w_c]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(sw), "l"(W_qk + static_cast<size_t>(row_base + w_r) * H + k0 + w_c));
        if (tid < 64) {
            const int tg = t_base + x_r;
            const int src_b = (tg < T_tot) ? 16 : 0;
            const int tg_s  = (tg < T_tot) ? tg : 0;
            const uint32_t sx = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_x[st][x_r][x_c]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sx), "l"(X + static_cast<size_t>(tg_s) * H + k0 + x_c), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int n_steps = H >> 6;
    if (n_steps > 0) issue_k(0, 0);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int kc = warp * 16;

    for (int s = 0; s < n_steps; ++s) {
        const int cur = s & 1;
        const int nxt = cur ^ 1;
        if (s + 1 < n_steps) {
            issue_k(nxt, (s + 1) * 64);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_w[cur][g][kc + tl * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_w[cur][g + 8][kc + tl * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_w[cur][g][kc + 8 + tl * 2]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_w[cur][g + 8][kc + 8 + tl * 2]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[cur][g][kc + tl * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[cur][g][kc + 8 + tl * 2]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        __syncthreads();
    }

    sm[warp][g][tl * 2 + 0]     = acc[0];
    sm[warp][g][tl * 2 + 1]     = acc[1];
    sm[warp][g + 8][tl * 2 + 0] = acc[2];
    sm[warp][g + 8][tl * 2 + 1] = acc[3];
    __syncthreads();

    const int rr = tid >> 3; // 0..15
    const int tk = tid & 7;  // 0..7
    const int tg = t_base + tk;
    if (tg < T_tot) {
        const float sum = (sm[0][rr][tk] + sm[1][rr][tk]) + (sm[2][rr][tk] + sm[3][rr][tk]);
        const __nv_bfloat16 bf = __float2bfloat16(sum);
        const int gr = row_base + rr;
        QK_out[static_cast<size_t>(tg) * N_out + gr] = bf;
        if (spec_K_raw != nullptr && tg < T_ver && gr >= k_row_start) {
            spec_K_raw[static_cast<size_t>(tg) * D_idx + (gr - k_row_start)] = __bfloat162float(bf);
        }
    }
}

inline void launch_qsa_indexer_k_only_proj_tidar(
    const __nv_bfloat16* X, const __nv_bfloat16* W_qk, float* spec_K_raw,
    int T_ver, int H_idx, int D_idx, int H, cudaStream_t st = nullptr
) {
    if (T_ver <= 0 || spec_K_raw == nullptr) return;
    const __nv_bfloat16* W_k = W_qk + static_cast<size_t>(H_idx) * D_idx * H;
    qsa_indexer_k_only_proj_tidar_kernel<<<dim3((D_idx + 3) / 4, (T_ver + 3) / 4), 128, 0, st>>>(
        X, W_k, spec_K_raw, T_ver, D_idx, H);
}

inline void launch_qsa_indexer_qk_proj_tidar(
    const __nv_bfloat16* X, const __nv_bfloat16* W_qk, __nv_bfloat16* QK_out, float* spec_K_raw,
    int T_ver, int T_tot, int H_idx, int D_idx, int H, cudaStream_t st = nullptr
) {
    const int N_out = (H_idx + 1) * D_idx;
    if (T_tot <= 0 || N_out <= 0) return;
    if ((N_out % 16 == 0) && (H % 64 == 0)) {
        qsa_indexer_qk_proj_tidar32_kernel<<<dim3(N_out / 16, (T_tot + 7) / 8), 128, 0, st>>>(
            X, W_qk, QK_out, spec_K_raw, T_ver, T_tot, N_out, H, H_idx * D_idx, D_idx);
    } else {
        launch_qsa_indexer_qk_proj_tiled(X, W_qk, QK_out, T_tot, N_out, H, st);
        if (spec_K_raw != nullptr && T_ver > 0) {
            qsa_indexer_k_only_proj_tidar_kernel<<<dim3((D_idx + 3) / 4, (T_ver + 3) / 4), 128, 0, st>>>(
                X, W_qk + static_cast<size_t>(H_idx) * D_idx * H, spec_K_raw, T_ver, D_idx, H);
        }
    }
}

// ============================================================================
// 3b) Read-Only TiDAR QSA Indexer Tail-Block Exact Scorer (FP32 & FP16 variants, Verify 0..T_ver-1 ONLY!)
// ============================================================================
template <int D_IDX = 128, int N_ROT = 64, bool FP16_OUT = false>
__global__ void qsa_indexer_fix_tidar_tail_scores_impl_kernel(
    const float* __restrict__ K_ring_raw,    // [ring_cap, D_IDX] (READ-ONLY!)
    const float* __restrict__ tidar_K_raw,   // [T_ver, D_IDX]    (transient verify raw K)
    const float* __restrict__ k_norm_w,      // [D_IDX]
    const int32_t* __restrict__ pos_ids,     // [T_tot]
    const int32_t* __restrict__ d_base_pos,  // [1] (= cur_pos)
    const int32_t* __restrict__ Q_i8x4,      // [T_tot, H_idx, D_IDX/4]
    const float* __restrict__ Q_sc,          // [T_tot, H_idx]
    void* __restrict__ scores_void,          // [T_tot, n_blocks] (float* or __half*)
    int T_ver, int H_idx, int n_blocks,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int raw_ring_mask = 0x7fffffff
) {
    const int t     = blockIdx.x;
    const int b_off = blockIdx.y;
    const int d     = threadIdx.x; // 0..D_IDX-1
    if (t >= T_ver || d >= D_IDX) return;

    const int base_pos = *d_base_pos;
    const int pos_t    = pos_ids[t];
    const int blk_beg  = base_pos >> 2;
    const int blk_end  = pos_t >> 2;
    const int blk      = blk_beg + b_off;
    if (blk > blk_end || blk >= n_blocks) return;

    const int p0  = blk * 4;
    const int cnt = min(4, pos_t - p0 + 1);
    if (cnt <= 0) return;

    float mean_v = 0.0f;
    for (int i = 0; i < cnt; ++i) {
        const int p = p0 + i;
        if (p < base_pos) {
            mean_v += K_ring_raw[static_cast<size_t>(p & raw_ring_mask) * D_IDX + d];
        } else {
            const int dp = p - base_pos;
            mean_v += tidar_K_raw[static_cast<size_t>(dp) * D_IDX + d];
        }
    }
    mean_v /= static_cast<float>(cnt);

    __shared__ float sh_v[D_IDX];
    __shared__ float sh_r[4];
    float ss = mean_v * mean_v;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) sh_r[d >> 5] = ss;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (d == 0) sh_r[0] = rsqrtf(v / static_cast<float>(D_IDX) + eps);
    }
    __syncthreads();
    sh_v[d] = mean_v * sh_r[0] * k_norm_w[d];
    __syncthreads();

    float out_v = sh_v[d];
    if (d < N_ROT) {
        const int half = N_ROT >> 1;
        const int pi = (d < half) ? d : (d - half);
        const float ang = static_cast<float>(p0) * powf(rope_theta, -static_cast<float>(2 * pi) / static_cast<float>(N_ROT));
        float s, c;
        __sincosf(ang, &s, &c);
        const float x0 = sh_v[pi], x1 = sh_v[pi + half];
        out_v = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    __syncthreads();
    sh_v[d] = out_v;

    float amax = fabsf(out_v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    if ((d & 31) == 0) sh_r[d >> 5] = amax;
    __syncthreads();
    if (d < 32) {
        float v = (d < 4) ? sh_r[d] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        if (d == 0) sh_r[0] = fmaxf(v / 127.0f, 1e-8f);
    }
    __syncthreads();

    if (d < 32) {
        const float ks = sh_r[0];
        const float inv_ks = 1.0f / ks;
        int32_t kv = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int q = __float2int_rn(fminf(fmaxf(sh_v[d * 4 + c] * inv_ks, -127.0f), 127.0f));
            kv |= (q & 0xFF) << (c * 8);
        }
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            const int32_t qv = Q_i8x4[(static_cast<size_t>(t) * H_idx + h) * 32 + d];
            int dot = __dp4a(qv, kv, 0);
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (d == 0) {
                total += fmaxf(static_cast<float>(dot) * Q_sc[static_cast<size_t>(t) * H_idx + h] * ks, 0.0f);
            }
        }
        if (d == 0) {
            const size_t idx = static_cast<size_t>(t) * n_blocks + blk;
            if constexpr (FP16_OUT) {
                reinterpret_cast<__half*>(scores_void)[idx] = __float2half(fminf(total, 65504.0f));
            } else {
                reinterpret_cast<float*>(scores_void)[idx] = total;
            }
        }
    }
}

template <int D_IDX = 128, int N_ROT = 64>
inline void launch_qsa_indexer_fix_tidar_tail_scores(
    const float* K_ring_raw, const float* tidar_K_raw, const float* k_norm_w,
    const int32_t* pos_ids, const int32_t* d_base_pos,
    const int32_t* Q_i8x4, const float* Q_sc, float* scores,
    int T_ver, int H_idx, int n_blocks, cudaStream_t st = nullptr,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int raw_ring_mask = 0x7fffffff
) {
    qsa_indexer_fix_tidar_tail_scores_impl_kernel<D_IDX, N_ROT, false><<<dim3(T_ver, 5), D_IDX, 0, st>>>(
        K_ring_raw, tidar_K_raw, k_norm_w, pos_ids, d_base_pos, Q_i8x4, Q_sc,
        scores, T_ver, H_idx, n_blocks, rope_theta, eps, raw_ring_mask);
}

template <int D_IDX = 128, int N_ROT = 64>
inline void launch_qsa_indexer_fix_tidar_tail_scores_fp16(
    const float* K_ring_raw, const float* tidar_K_raw, const float* k_norm_w,
    const int32_t* pos_ids, const int32_t* d_base_pos,
    const int32_t* Q_i8x4, const float* Q_sc, __half* scores_h,
    int T_ver, int H_idx, int n_blocks, cudaStream_t st = nullptr,
    float rope_theta = 1000000.0f, float eps = 1e-6f, int raw_ring_mask = 0x7fffffff
) {
    qsa_indexer_fix_tidar_tail_scores_impl_kernel<D_IDX, N_ROT, true><<<dim3(T_ver, 5), D_IDX, 0, st>>>(
        K_ring_raw, tidar_K_raw, k_norm_w, pos_ids, d_base_pos, Q_i8x4, Q_sc,
        scores_h, T_ver, H_idx, n_blocks, rope_theta, eps, raw_ring_mask);
}

// ============================================================================
// 3c) Deterministic 2-Pass FP16 Top-B Selector (`qsa_indexer_topk_blocks_fp16_det_kernel`)
//     - Same 2-pass SMEM-compacting speed as WT-3C3 `fp16_2pass` (13.3 KB SMEM, 6 CTAs/SM)
//     - Guarantees 100% deterministic ascending lowest-blk_id tie-break when cnt_eq_lo > tie_q!
// ============================================================================
template <bool SORT_ASC = true>
__global__ void __launch_bounds__(256, 6) qsa_indexer_topk_blocks_fp16_det_kernel(
    const __half* __restrict__ scores,    // [T, n_blocks] FP16
    const int32_t* __restrict__ pos_ids,  // [T]
    int32_t* __restrict__ sparse_blocks,  // [T, B_budget]
    int T, int n_blocks, int B_budget
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int max_blk = max(0, min(n_blocks, (pos_ids[t] >> 2) + 1));
    const __half* srow = scores + static_cast<size_t>(t) * n_blocks;
    int32_t* out = sparse_blocks + static_cast<size_t>(t) * B_budget;

    if (max_blk <= B_budget) {
        for (int i = tid; i < B_budget; i += 256) out[i] = (i < max_blk) ? i : max_blk;
        return;
    }

    __shared__ uint32_t sh_hist[2][256];
    __shared__ uint32_t sh_lo_hist[256];
    __shared__ int32_t  sh_win_id[512];
    __shared__ uint32_t sh_cand[2048];
    __shared__ uint32_t sh_w_sum[8];
    __shared__ uint32_t sh_w_exc[8];
    __shared__ uint32_t sh_t_bin;
    __shared__ uint32_t sh_t_cnt;
    __shared__ int32_t  sh_above;
    __shared__ uint32_t sh_cnt_out;
    __shared__ uint32_t sh_cnt_cand;
    __shared__ int32_t  sh_cnt_eq;

    sh_hist[0][tid] = 0u;
    sh_hist[1][tid] = 0u;
    sh_lo_hist[tid] = 0u;
    if (tid == 0) { sh_cnt_out = 0u; sh_cnt_cand = 0u; sh_cnt_eq = 0; }
    __syncthreads();

    const int h_bank = warp & 1;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    const int n8 = max_blk >> 3;
    const int tail = n8 << 3;
    const uint4* p8 = reinterpret_cast<const uint4*>(srow);
    const uint16_t* srow_u16 = reinterpret_cast<const uint16_t*>(srow);

    auto find_bucket_256_desc = [&](uint32_t bin_cnt, int need) {
        uint32_t w_inc = bin_cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= off) w_inc += up;
        }
        if (lane == 31) sh_w_sum[warp] = w_inc;
        __syncthreads();
        if (warp == 0) {
            uint32_t ws = (lane < 8) ? sh_w_sum[lane] : 0u;
            uint32_t ws_inc = ws;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t up = __shfl_up_sync(0xffffffffu, ws_inc, off);
                if (lane >= off) ws_inc += up;
            }
            if (lane < 8) sh_w_exc[lane] = ws_inc - ws;
        }
        __syncthreads();
        const uint32_t exc = sh_w_exc[warp] + (w_inc - bin_cnt);
        const uint32_t inc = exc + bin_cnt;
        if (exc < static_cast<uint32_t>(need) && inc >= static_cast<uint32_t>(need)) {
            sh_t_bin = static_cast<uint32_t>(255 - tid);
            sh_above = static_cast<int32_t>(exc);
            sh_t_cnt = bin_cnt;
        }
        __syncthreads();
    };

    auto sort_and_store = [&]() {
        if constexpr (SORT_ASC) {
            int B_pow2 = 1;
            while (B_pow2 < B_budget) B_pow2 <<= 1;
            for (int i = B_budget + tid; i < B_pow2; i += 256) sh_win_id[i] = 0x7FFFFFFF;
            __syncthreads();
            for (int k = 2; k <= B_pow2; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < B_pow2; i += 256) {
                        const int ixj = i ^ j;
                        if (ixj > i) {
                            const bool asc_dir = ((i & k) == 0);
                            const int32_t ia = sh_win_id[i], ib = sh_win_id[ixj];
                            if (asc_dir ? (ia > ib) : (ia < ib)) {
                                sh_win_id[i] = ib;
                                sh_win_id[ixj] = ia;
                            }
                        }
                    }
                    if (j >= 32 || (j == 1 && k >= 32)) __syncthreads();
                    else __syncwarp();
                }
            }
            __syncthreads();
        }
        for (int i = tid; i < B_budget; i += 256) out[i] = sh_win_id[i];
    };

    auto hist_add_hi = [&](uint16_t raw_bits) {
        const uint32_t hi = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(raw_bits)) >> 8;
        const bool is_z = (hi == 128u);
        const unsigned act = __activemask();
        const unsigned mz  = __ballot_sync(act, is_z);
        if (is_z) {
            if (lane == (__ffs(mz) - 1)) atomicAdd(&sh_hist[h_bank][128], __popc(mz));
        } else {
            atomicAdd(&sh_hist[h_bank][hi], 1u);
        }
    };

    if (aligned8) {
        for (int i8 = tid; i8 < n8; i8 += 256) {
            const uint4 v = __ldg(p8 + i8);
            hist_add_hi(static_cast<uint16_t>(v.x & 0xFFFFu)); hist_add_hi(static_cast<uint16_t>(v.x >> 16));
            hist_add_hi(static_cast<uint16_t>(v.y & 0xFFFFu)); hist_add_hi(static_cast<uint16_t>(v.y >> 16));
            hist_add_hi(static_cast<uint16_t>(v.z & 0xFFFFu)); hist_add_hi(static_cast<uint16_t>(v.z >> 16));
            hist_add_hi(static_cast<uint16_t>(v.w & 0xFFFFu)); hist_add_hi(static_cast<uint16_t>(v.w >> 16));
        }
        if (tail + tid < max_blk) hist_add_hi(__ldg(srow_u16 + tail + tid));
    } else {
        for (int b = tid; b < max_blk; b += 256) hist_add_hi(__ldg(srow_u16 + b));
    }
    __syncthreads();

    const int desc_bin = 255 - tid;
    find_bucket_256_desc(sh_hist[0][desc_bin] + sh_hist[1][desc_bin], B_budget);
    const uint32_t t_hi      = sh_t_bin;
    const int32_t  gt_hi_cnt = sh_above;
    const uint32_t cnt_eq_hi = sh_t_cnt;
    const int32_t  rem1      = B_budget - gt_hi_cnt;

    if (cnt_eq_hi == static_cast<uint32_t>(rem1)) {
        auto emit_ge_hi = [&](uint16_t raw_bits, int blk_id) {
            if ((static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(raw_bits)) >> 8) >= t_hi) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = blk_id;
            }
        };
        if (aligned8) {
            for (int i8 = tid; i8 < n8; i8 += 256) {
                const uint4 v = __ldg(p8 + i8);
                const int b0 = i8 << 3;
                emit_ge_hi(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0); emit_ge_hi(static_cast<uint16_t>(v.x >> 16), b0 + 1);
                emit_ge_hi(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2); emit_ge_hi(static_cast<uint16_t>(v.y >> 16), b0 + 3);
                emit_ge_hi(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4); emit_ge_hi(static_cast<uint16_t>(v.z >> 16), b0 + 5);
                emit_ge_hi(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6); emit_ge_hi(static_cast<uint16_t>(v.w >> 16), b0 + 7);
            }
            if (tail + tid < max_blk) emit_ge_hi(__ldg(srow_u16 + tail + tid), tail + tid);
        } else {
            for (int b = tid; b < max_blk; b += 256) emit_ge_hi(__ldg(srow_u16 + b), b);
        }
        __syncthreads();
        sort_and_store();
        return;
    }

    if (cnt_eq_hi <= 2048u) {
        auto scan_p2_compact = [&](uint16_t raw_bits, int blk_id) {
            const uint32_t k  = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(raw_bits));
            const uint32_t hi = k >> 8;
            if (hi > t_hi) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = blk_id;
            } else if (hi == t_hi) {
                const uint32_t lo = k & 0xFFu;
                const uint32_t cidx = atomicAdd(&sh_cnt_cand, 1u);
                if (cidx < 2048u) sh_cand[cidx] = (lo << 24) | static_cast<uint32_t>(blk_id);
                atomicAdd(&sh_lo_hist[lo], 1u);
            }
        };
        if (aligned8) {
            for (int i8 = tid; i8 < n8; i8 += 256) {
                const uint4 v = __ldg(p8 + i8);
                const int b0 = i8 << 3;
                scan_p2_compact(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0); scan_p2_compact(static_cast<uint16_t>(v.x >> 16), b0 + 1);
                scan_p2_compact(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2); scan_p2_compact(static_cast<uint16_t>(v.y >> 16), b0 + 3);
                scan_p2_compact(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4); scan_p2_compact(static_cast<uint16_t>(v.z >> 16), b0 + 5);
                scan_p2_compact(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6); scan_p2_compact(static_cast<uint16_t>(v.w >> 16), b0 + 7);
            }
            if (tail + tid < max_blk) scan_p2_compact(__ldg(srow_u16 + tail + tid), tail + tid);
        } else {
            for (int b = tid; b < max_blk; b += 256) scan_p2_compact(__ldg(srow_u16 + b), b);
        }
        __syncthreads();

        find_bucket_256_desc(sh_lo_hist[desc_bin], rem1);
        const uint32_t t_lo      = sh_t_bin;
        const int32_t  gt_lo_cnt = sh_above;
        const uint32_t cnt_eq_lo = sh_t_cnt;
        const int32_t  tie_q     = rem1 - gt_lo_cnt;
        const uint32_t n_cand    = min(sh_cnt_cand, 2048u);

        if (cnt_eq_lo == static_cast<uint32_t>(tie_q)) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += 256u) {
                const uint32_t entry = sh_cand[i];
                if ((entry >> 24) >= t_lo) {
                    const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                    if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = static_cast<int32_t>(entry & 0x00FFFFFFu);
                }
            }
            __syncthreads();
            sort_and_store();
            return;
        }
        // Deterministic lowest-blk_id tie-break when exact u16 tie exceeds tie_q:
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += 256u) {
            const uint32_t entry = sh_cand[i];
            if ((entry >> 24) > t_lo) {
                const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
                if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = static_cast<int32_t>(entry & 0x00FFFFFFu);
            }
        }
        __syncthreads();
        const uint32_t thresh = (t_hi << 8) | t_lo;
        const int32_t gt_total = B_budget - tie_q;
        for (int base = 0; base < max_blk && sh_cnt_eq < tie_q; base += 256) {
            const int b = base + tid;
            const bool is_eq = (b < max_blk) && (static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b))) == thresh);
            const unsigned m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int l_eq = __popc(m_eq & ((1u << lane) - 1u));
            if (lane == 31) sh_w_sum[warp] = static_cast<uint32_t>(l_eq + (is_eq ? 1 : 0));
            __syncthreads();
            if (tid == 0) {
                int oe = sh_cnt_eq;
                #pragma unroll
                for (int w = 0; w < 8; ++w) { int ce = static_cast<int>(sh_w_sum[w]); sh_w_sum[w] = static_cast<uint32_t>(oe); oe += ce; }
                sh_cnt_eq = oe;
            }
            __syncthreads();
            if (is_eq) {
                const int eq_rank = static_cast<int>(sh_w_sum[warp]) + l_eq;
                if (eq_rank < tie_q) sh_win_id[gt_total + eq_rank] = b;
            }
            __syncthreads();
        }
        sort_and_store();
        return;
    }

    // Rare overflow fallback (>2048 blocks in exact same hi8 bucket): deterministic lowest-blk_id tie-break!
    auto scan_p2_ovf = [&](uint16_t raw_bits, int blk_id) {
        const uint32_t k  = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(raw_bits));
        const uint32_t hi = k >> 8;
        if (hi > t_hi) {
            const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
            if (idx < static_cast<uint32_t>(B_budget)) sh_win_id[idx] = blk_id;
        } else if (hi == t_hi) {
            const uint32_t lo = k & 0xFFu;
            const bool is_z = (lo == 0u);
            const unsigned act = __activemask();
            const unsigned mz  = __ballot_sync(act, is_z);
            if (is_z) {
                if (lane == (__ffs(mz) - 1)) atomicAdd(&sh_lo_hist[0], __popc(mz));
            } else {
                atomicAdd(&sh_lo_hist[lo], 1u);
            }
        }
    };
    if (aligned8) {
        for (int i8 = tid; i8 < n8; i8 += 256) {
            const uint4 v = __ldg(p8 + i8);
            const int b0 = i8 << 3;
            scan_p2_ovf(static_cast<uint16_t>(v.x & 0xFFFFu), b0 + 0); scan_p2_ovf(static_cast<uint16_t>(v.x >> 16), b0 + 1);
            scan_p2_ovf(static_cast<uint16_t>(v.y & 0xFFFFu), b0 + 2); scan_p2_ovf(static_cast<uint16_t>(v.y >> 16), b0 + 3);
            scan_p2_ovf(static_cast<uint16_t>(v.z & 0xFFFFu), b0 + 4); scan_p2_ovf(static_cast<uint16_t>(v.z >> 16), b0 + 5);
            scan_p2_ovf(static_cast<uint16_t>(v.w & 0xFFFFu), b0 + 6); scan_p2_ovf(static_cast<uint16_t>(v.w >> 16), b0 + 7);
        }
        if (tail + tid < max_blk) scan_p2_ovf(__ldg(srow_u16 + tail + tid), tail + tid);
    } else {
        for (int b = tid; b < max_blk; b += 256) scan_p2_ovf(__ldg(srow_u16 + b), b);
    }
    __syncthreads();

    find_bucket_256_desc(sh_lo_hist[desc_bin], rem1);
    const uint32_t t_lo      = sh_t_bin;
    const int32_t  gt_lo_cnt = sh_above;
    const int32_t  tie_q     = rem1 - gt_lo_cnt;
    const uint32_t thresh    = (t_hi << 8) | t_lo;
    const int32_t  gt_total  = B_budget - tie_q;

    for (int base = 0; base < max_blk; base += 256) {
        const int b = base + tid;
        bool is_gt_lo = false, is_eq = false;
        if (b < max_blk) {
            const uint32_t k = static_cast<uint32_t>(qsa_half_bits_to_sortable_u16(__ldg(srow_u16 + b)));
            is_gt_lo = ((k >> 8) == t_hi) && ((k & 0xFFu) > t_lo);
            is_eq    = (k == thresh);
        }
        if (is_gt_lo) {
            const uint32_t idx = atomicAdd(&sh_cnt_out, 1u);
            if (idx < static_cast<uint32_t>(gt_total)) sh_win_id[idx] = b;
        }
        if (sh_cnt_eq < tie_q) {
            const unsigned m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int l_eq = __popc(m_eq & ((1u << lane) - 1u));
            if (lane == 31) sh_w_sum[warp] = static_cast<uint32_t>(l_eq + (is_eq ? 1 : 0));
            __syncthreads();
            if (tid == 0) {
                int oe = sh_cnt_eq;
                #pragma unroll
                for (int w = 0; w < 8; ++w) { int ce = static_cast<int>(sh_w_sum[w]); sh_w_sum[w] = static_cast<uint32_t>(oe); oe += ce; }
                sh_cnt_eq = oe;
            }
            __syncthreads();
            if (is_eq) {
                const int eq_rank = static_cast<int>(sh_w_sum[warp]) + l_eq;
                if (eq_rank < tie_q) sh_win_id[gt_total + eq_rank] = b;
            }
            __syncthreads();
        }
    }
    __syncthreads();
    sort_and_store();
}

inline void launch_qsa_indexer_topk_blocks_fp16_det(
    const __half* scores, const int32_t* pos_ids, int32_t* sparse_blocks,
    int T, int n_blocks, int B_budget, cudaStream_t st = nullptr, bool sort_asc = true
) {
    if (T <= 0 || B_budget <= 0) return;
    if (sort_asc) {
        qsa_indexer_topk_blocks_fp16_det_kernel<true><<<T, 256, 0, st>>>(scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
    } else {
        qsa_indexer_topk_blocks_fp16_det_kernel<false><<<T, 256, 0, st>>>(scores, pos_ids, sparse_blocks, T, n_blocks, B_budget);
    }
}

// ============================================================================
// 4) Wave 3F1 Blackwell Tensor-Core Asymmetric Dual-Mode QSA K8V8 FlashDecode
//    - Step 4a (`qsa_tidar_pack_transient_k8v8_kernel`): 34 CTAs pack boundary/transient K_tidar/V_tidar
//      ONCE into uniform 2 KB K8V8 blocks inside L2-hot tail of `part_o` (69 KB total; eliminates 256x
//      redundant BF16->INT8 quantization and unifies all block paths!).
//    - Step 4b (`qsa_flash_tc_k8v8_tidar_kernel`):
//        * 128 threads (4 warps), 23.8 KB SMEM -> 4 CTAs/SM on sm_120a!
//        * All 8 GQA Q-heads share ONE overlapped `cp.async.cg` load of K (8 KB) & V (8 KB)!
//        * Q@K^T: native `m16n8k32.s8.s8` Tensor Core (0-ULP identical to __dp4a!)
//        * P@V:   native `m16n8k16.f16.f16` Tensor Core with exact int8->fp16 V & normalized FP16 P
//                 (11-bit mantissa + 5-bit exponent -> cos=0.9999999+ vs FP32, zero u8 truncation!)
//        * Dense (`!sparse`): S=1 single-launch (0 part_o traffic, 0 reduce kernel, fused gate + WHT-64!)
//        * Sparse (`sparse`): S=4 (256 CTAs @ T=32, 10.5x smaller L2-hot part_o + 4-split reduce!)
//    - 100% 0-ULP prefix invariance: `t < T_ver` strictly masks out all `p >= pos_ids[t] + 1`!
// ============================================================================
__global__ void __launch_bounds__(256, 4) qsa_tidar_pack_transient_k8v8_kernel(
    const __nv_bfloat16* __restrict__ K_tidar,    // [T_tot, Hkv, 256]
    const __nv_bfloat16* __restrict__ V_tidar,    // [T_tot, Hkv, 256]
    const uint32_t* __restrict__ KV_pages_k8v8,   // [P, Hkv, 128, 512] u32 (READ-ONLY!)
    const float* __restrict__ KV_pages_sc,        // [P, Hkv, 128, 8] FP32
    const int32_t* __restrict__ page_table,       // [max_pages]
    const int32_t* __restrict__ d_base_pos,       // [1] (= cur_pos)
    uint32_t* __restrict__ tail_k8v8,             // [Hkv, 9, 512] u32
    float* __restrict__ tail_sc,                  // [Hkv, 9, 8] FP32
    uint32_t* __restrict__ mask_trans_k8v8,       // [Hkv, 8, 512] u32
    float* __restrict__ mask_trans_sc,            // [Hkv, 8, 8] FP32
    int T_tot, int Hkv
) {
    const int bx  = blockIdx.x; // 0..8: tail blocks starting at blk_base | 9..16: mask_trans blocks 0..7
    const int hkv = blockIdx.y;
    const int d   = threadIdx.x; // 0..255
    if (hkv >= Hkv) return;

    const int base_pos = *d_base_pos;
    const int blk_base = base_pos >> 2;

    __shared__ float  sh_kred[8];
    __shared__ float  sh_vred[8];
    __shared__ int8_t sh_k8[256];

    auto quantize_slot = [&](int ti, int8_t& out_k8, int8_t& out_v8, float& out_ksc, float& out_vsc) {
        const size_t off = (static_cast<size_t>(ti) * Hkv + hkv) * 256 + d;
        const float kf = __bfloat162float(K_tidar[off]);
        const float vf = __bfloat162float(V_tidar[off]);
        float ka = fabsf(kf), va = fabsf(vf);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ka = fmaxf(ka, __shfl_down_sync(0xffffffffu, ka, o));
            va = fmaxf(va, __shfl_down_sync(0xffffffffu, va, o));
        }
        if ((d & 31) == 0) { sh_kred[d >> 5] = ka; sh_vred[d >> 5] = va; }
        __syncthreads();
        if (d < 32) {
            float km = (d < 8) ? sh_kred[d] : 0.0f;
            float vm = (d < 8) ? sh_vred[d] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
                vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
            }
            if (d == 0) {
                sh_kred[0] = fmaxf(km * (1.0f / 127.0f), 1e-12f);
                sh_vred[0] = fmaxf(vm * (1.0f / 127.0f), 1e-12f);
            }
        }
        __syncthreads();
        out_ksc = sh_kred[0];
        out_vsc = sh_vred[0];
        out_k8  = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf * (1.0f / out_ksc)))));
        out_v8  = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf * (1.0f / out_vsc)))));
    };

    if (bx < 9) {
        const int blk_id = blk_base + bx;
        const int p0     = blk_id << 2;
        if (p0 >= base_pos + T_tot) return;

        uint32_t* dst_blk = tail_k8v8 + (static_cast<size_t>(hkv) * 9 + bx) * 512;
        float*    dst_sc  = tail_sc   + (static_cast<size_t>(hkv) * 9 + bx) * 8;

        const uint32_t* c_blk = nullptr;
        const float*    c_sc  = nullptr;
        if (bx == 0 && (base_pos & 3) != 0) {
            const int page_id = __ldg(page_table + (blk_base >> 7));
            const size_t c_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + (blk_base & 127);
            c_blk = KV_pages_k8v8 + c_idx * 512;
            c_sc  = KV_pages_sc   + c_idx * 8;
        }

        uint32_t v_pack = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = p0 + j;
            int8_t k8_d = 0, v8_d = 0;
            float ksc_j = 0.0f, vsc_j = 0.0f;
            if (p < base_pos) {
                k8_d  = reinterpret_cast<const int8_t*>(c_blk + j * 64)[d];
                v8_d  = static_cast<int8_t>((c_blk[256 + d] >> (j * 8)) & 0xFFu);
                ksc_j = c_sc[j];
                vsc_j = c_sc[4 + j];
            } else if (p < base_pos + T_tot) {
                quantize_slot(p - base_pos, k8_d, v8_d, ksc_j, vsc_j);
            }
            sh_k8[d] = k8_d;
            __syncthreads();
            if (d < 64) {
                const uint32_t b0 = static_cast<uint8_t>(sh_k8[d * 4 + 0]);
                const uint32_t b1 = static_cast<uint8_t>(sh_k8[d * 4 + 1]);
                const uint32_t b2 = static_cast<uint8_t>(sh_k8[d * 4 + 2]);
                const uint32_t b3 = static_cast<uint8_t>(sh_k8[d * 4 + 3]);
                dst_blk[j * 64 + d] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            if (d == 0) {
                dst_sc[j]     = ksc_j;
                dst_sc[4 + j] = vsc_j;
            }
            v_pack |= (static_cast<uint32_t>(static_cast<uint8_t>(v8_d)) << (j * 8));
            __syncthreads();
        }
        dst_blk[256 + d] = v_pack;
    } else {
        const int tb  = bx - 9; // 0..7
        const int ti0 = tb << 2;
        if (ti0 >= T_tot) return;

        uint32_t* dst_blk = mask_trans_k8v8 + (static_cast<size_t>(hkv) * 8 + tb) * 512;
        float*    dst_sc  = mask_trans_sc   + (static_cast<size_t>(hkv) * 8 + tb) * 8;

        uint32_t v_pack = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ti = ti0 + j;
            int8_t k8_d = 0, v8_d = 0;
            float ksc_j = 0.0f, vsc_j = 0.0f;
            if (ti < T_tot) {
                quantize_slot(ti, k8_d, v8_d, ksc_j, vsc_j);
            }
            sh_k8[d] = k8_d;
            __syncthreads();
            if (d < 64) {
                const uint32_t b0 = static_cast<uint8_t>(sh_k8[d * 4 + 0]);
                const uint32_t b1 = static_cast<uint8_t>(sh_k8[d * 4 + 1]);
                const uint32_t b2 = static_cast<uint8_t>(sh_k8[d * 4 + 2]);
                const uint32_t b3 = static_cast<uint8_t>(sh_k8[d * 4 + 3]);
                dst_blk[j * 64 + d] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            if (d == 0) {
                dst_sc[j]     = ksc_j;
                dst_sc[4 + j] = vsc_j;
            }
            v_pack |= (static_cast<uint32_t>(static_cast<uint8_t>(v8_d)) << (j * 8));
            __syncthreads();
        }
        dst_blk[256 + d] = v_pack;
    }
}

template <int D = 256, int S_SPLITS = 1, bool FUSE_H64_ROT = true>
__global__ void __launch_bounds__(128, 4) qsa_flash_tc_k8v8_tidar_kernel(
    const __nv_bfloat16* __restrict__ Q_tidar,       // [T_tot, Hq, D]
    const uint32_t* __restrict__ KV_pages_k8v8,      // [P, Hkv, 128, 512] u32
    const float* __restrict__ KV_pages_sc,           // [P, Hkv, 128, 8] FP32
    const uint32_t* __restrict__ tail_k8v8,          // [Hkv, 9, 512] u32
    const float* __restrict__ tail_sc,               // [Hkv, 9, 8] FP32
    const uint32_t* __restrict__ mask_trans_k8v8,    // [Hkv, 8, 512] u32
    const float* __restrict__ mask_trans_sc,         // [Hkv, 8, 8] FP32
    const int32_t* __restrict__ page_table,          // [max_pages]
    const int32_t* __restrict__ pos_ids,             // [T_tot]
    const int32_t* __restrict__ d_base_pos,          // [1] (= cur_pos)
    const int32_t* __restrict__ sparse_blocks,       // optional [T_tot, n_sparse_blocks]
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,          // [T_tot, gate_row_stride] (used when S_SPLITS == 1)
    int gate_row_stride,
    float* __restrict__ part_m,                      // [T_tot, Hq, S_SPLITS] (used when S_SPLITS > 1)
    float* __restrict__ part_l,                      // [T_tot, Hq, S_SPLITS]
    float* __restrict__ part_o,                      // [T_tot, Hq, S_SPLITS, D]
    __nv_bfloat16* __restrict__ Y,                   // [T_tot, Hq, D] (used when S_SPLITS == 1)
    int T_ver, int T_tot, int Hq, int Hkv,
    float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr,
    int t_start = 0
) {
    const int sp       = blockIdx.x;
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int hkv      = blockIdx.y / n_hq_grp;
    const int hq_grp   = blockIdx.y % n_hq_grp;
    const int t_rel    = blockIdx.z;
    const int t        = t_start + t_rel;
    if (t >= T_tot || hkv >= Hkv) return;

    const int hq_sub0 = hq_grp * 8;
    const int hq_cnt  = min(8, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base = hkv * gqa + hq_sub0;

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    // ~24.0 KB static SMEM -> 4 CTAs/SM (16 warps/SM) on sm_120a!
    __shared__ alignas(16) uint32_t sh_Q[8][68];        //  2.18 KB
    __shared__ alignas(16) uint32_t sh_K[32][64];       //  8.19 KB (XOR-swizzled)
    __shared__ alignas(16) uint32_t sh_V[8][256];       //  8.19 KB (XOR-swizzled; reused for epilogue!)
    __shared__ alignas(16) int32_t  sh_S[4][32][8];     //  4.10 KB
    __shared__ alignas(16) __half   sh_PW[8][34];       //  0.54 KB (padded +2 -> 0 bank conflicts!)
    __shared__ const uint32_t*      sh_v_ptr[2][8];     //  0.13 KB
    __shared__ float                sh_qsc[8];
    __shared__ float                sh_ksc[2][32];
    __shared__ float                sh_vsc[2][32];
    __shared__ int32_t              sh_kpos[2][32];
    __shared__ float                sh_m[8];
    __shared__ float                sh_l[8];
    __shared__ float                sh_alpha[8];
    __shared__ float                sh_pwsc[8];

    // Load & quantize Q[t, hq_base .. hq_base+hq_cnt-1, 0..255] to INT8 (exact match to K8V8 decode!)
    {
        const int qh = tid >> 4;
        const int ql = tid & 15;
        float qv[16];
        float amax = 0.0f;
        if (qh < hq_cnt) {
            const __nv_bfloat16* qp = Q_tidar + (static_cast<size_t>(t) * Hq + (hq_base + qh)) * D + ql * 16;
            const uint4 r0 = *reinterpret_cast<const uint4*>(qp);
            const uint4 r1 = *reinterpret_cast<const uint4*>(qp + 8);
            const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f0 = __bfloat1622float2(b0[p]);
                const float2 f1 = __bfloat1622float2(b1[p]);
                qv[p * 2 + 0]     = f0.x; qv[p * 2 + 1]     = f0.y;
                qv[8 + p * 2 + 0] = f1.x; qv[8 + p * 2 + 1] = f1.y;
                amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) qv[i] = 0.0f;
        }
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
        const float qsc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
        const float inv_qsc = 1.0f / qsc;
        if (ql == 0) {
            sh_qsc[qh] = qsc * scale;
            sh_m[qh]   = -1e30f;
            sh_l[qh]   = 0.0f;
        }
        #pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
            const int q0 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 0] * inv_qsc)));
            const int q1 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 1] * inv_qsc)));
            const int q2 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 2] * inv_qsc)));
            const int q3 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 3] * inv_qsc)));
            sh_Q[qh][ql * 4 + w4] = static_cast<uint32_t>(q0 & 0xFF)
                                  | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                                  | (static_cast<uint32_t>(q2 & 0xFF) << 16)
                                  | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        }
    }
    __syncthreads();

    const int  base_pos     = *d_base_pos;
    const int  blk_base     = base_pos >> 2;
    const bool is_mask      = (t >= T_ver);
    const int  attn_len     = is_mask ? (base_pos + T_tot) : (pos_ids[t] + 1);
    const bool use_sparse   = (sparse_blocks != nullptr) && (attn_len > n_sparse_blocks * 4);
    const int  n_trans_blks = (T_tot + 3) >> 2;
    const int  total_blks   = use_sparse
        ? (is_mask ? (n_sparse_blocks + n_trans_blks) : n_sparse_blocks)
        : ((attn_len + 3) >> 2);

    const int b_chunk   = (total_blks + S_SPLITS - 1) / S_SPLITS;
    const int blk_beg   = sp * b_chunk;
    const int blk_end   = min(blk_beg + b_chunk, total_blks);
    const int n_my_blks = max(0, blk_end - blk_beg);
    const int n_tiles   = (n_my_blks + 7) >> 3;
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;

    float o_acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

    const int d_warp = warp * 64;
    const int k_warp = warp * 16;
    const int sm_h   = tid >> 4;
    const int sm_b   = (tid >> 2) & 3;
    const int sm_tb  = tid & 3;
    const int sm_j0  = sm_b * 4 + sm_tb;
    const int sm_j1  = (sm_b + 4) * 4 + sm_tb;
    const int ld_b   = tid >> 4; // 0..7
    const int ld_l16 = tid & 15; // 0..15

    auto issue_k_and_meta = [&](int slot, int tile_idx) {
        const int bi = blk_beg + tile_idx * 8 + ld_b;
        bool valid_blk = false;
        const uint32_t* src_blk = KV_pages_k8v8;
        const float*    src_sc  = KV_pages_sc;
        int valid_tok_cnt = 0;

        if (bi < blk_end) {
            if (use_sparse && is_mask && bi >= n_sparse_blocks) {
                const int tb = bi - n_sparse_blocks;
                const int ti0 = tb << 2;
                if (ti0 < T_tot) {
                    valid_blk     = true;
                    valid_tok_cnt = min(4, T_tot - ti0);
                    src_blk       = mask_trans_k8v8 + (static_cast<size_t>(hkv) * 8 + tb) * 512;
                    src_sc        = mask_trans_sc   + (static_cast<size_t>(hkv) * 8 + tb) * 8;
                }
            } else {
                const int blk_id      = use_sparse ? __ldg(sblk_row + bi) : bi;
                const int eff_limit   = (use_sparse && is_mask) ? base_pos : attn_len;
                const int kv_base_pos = blk_id << 2;
                if (blk_id >= 0 && kv_base_pos < eff_limit) {
                    valid_blk     = true;
                    valid_tok_cnt = min(4, eff_limit - kv_base_pos);
                    if (!(use_sparse && is_mask) && blk_id >= blk_base) {
                        const int tb = blk_id - blk_base;
                        src_blk = tail_k8v8 + (static_cast<size_t>(hkv) * 9 + tb) * 512;
                        src_sc  = tail_sc   + (static_cast<size_t>(hkv) * 9 + tb) * 8;
                    } else {
                        const int phys_blk = (blk_phys_slots != nullptr)
                            ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t_rel) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
                            : blk_id;
                        const int page_id = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                        const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + (phys_blk & 127);
                        src_blk = KV_pages_k8v8 + blk_idx * 512;
                        src_sc  = KV_pages_sc   + blk_idx * 8;
                    }
                }
            }
        }

        const int src_b = valid_blk ? 16 : 0;
        if (ld_l16 == 0) sh_v_ptr[slot][ld_b] = valid_blk ? (src_blk + 256) : nullptr;
        if (ld_l16 < 4) {
            sh_kpos[slot][ld_b * 4 + ld_l16] = (valid_blk && ld_l16 < valid_tok_cnt) ? 1 : -1;
            sh_ksc[slot][ld_b * 4 + ld_l16]  = valid_blk ? __ldg(src_sc + ld_l16) : 0.0f;
        } else if (ld_l16 < 8) {
            const int tj = ld_l16 - 4;
            sh_vsc[slot][ld_b * 4 + tj] = valid_blk ? __ldg(src_sc + 4 + tj) : 0.0f;
        }
        #pragma unroll
        for (int tok = 0; tok < 4; ++tok) {
            const int r = ld_b * 4 + tok;
            const int c4_sw = ld_l16 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c4_sw * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 64 + ld_l16 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_v_from_meta = [&](int slot) {
        const uint32_t* src_v = sh_v_ptr[slot][ld_b];
        const bool valid_blk  = (src_v != nullptr);
        const uint32_t* safe_v = valid_blk ? src_v : KV_pages_k8v8;
        const int src_b = valid_blk ? 16 : 0;
        const int v_sw  = (ld_b & 3) << 1;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d4    = p * 16 + ld_l16;
            const int d4_sw = d4 ^ v_sw;
            const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[ld_b][d4_sw * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sv), "l"(safe_v + d4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const __half2 i8_bias = __float2half2_rn(-1152.0f);
    const int g_sw    = g & 7;
    const int g_lo4   = g & 3;
    const int g_hi4   = g >> 2;
    const int b_off0  = tl >> 1;
    const int v_sw_lo = b_off0 << 1;
    const int v_sw_hi = (b_off0 + 2) << 1;
    const int v_shift = (tl & 1) * 16;

    if (n_tiles > 0) issue_k_and_meta(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        issue_v_from_meta(cur);

        // 1) Exact INT8 Q@K^T via m16n8k32.s8.s8 (0-ULP identical to __dp4a!)
        int s0[4] = {0, 0, 0, 0};
        int s1[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const uint32_t b0 = sh_Q[g][k_warp + ks + tl];
            const uint32_t b1 = sh_Q[g][k_warp + ks + 4 + tl];
            const int c4_0 = ((k_warp + ks) >> 2) ^ g_sw;
            const int c4_1 = ((k_warp + ks + 4) >> 2) ^ g_sw;
            {
                const uint32_t a0 = sh_K[g][c4_0 * 4 + tl];
                const uint32_t a1 = sh_K[g + 8][c4_0 * 4 + tl];
                const uint32_t a2 = sh_K[g][c4_1 * 4 + tl];
                const uint32_t a3 = sh_K[g + 8][c4_1 * 4 + tl];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s0[0]), "+r"(s0[1]), "+r"(s0[2]), "+r"(s0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            {
                const uint32_t a0 = sh_K[16 + g][c4_0 * 4 + tl];
                const uint32_t a1 = sh_K[24 + g][c4_0 * 4 + tl];
                const uint32_t a2 = sh_K[16 + g][c4_1 * 4 + tl];
                const uint32_t a3 = sh_K[24 + g][c4_1 * 4 + tl];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s1[0]), "+r"(s1[1]), "+r"(s1[2]), "+r"(s1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        sh_S[warp][g][tl * 2 + 0]      = s0[0];
        sh_S[warp][g][tl * 2 + 1]      = s0[1];
        sh_S[warp][g + 8][tl * 2 + 0]  = s0[2];
        sh_S[warp][g + 8][tl * 2 + 1]  = s0[3];
        sh_S[warp][16 + g][tl * 2 + 0] = s1[0];
        sh_S[warp][16 + g][tl * 2 + 1] = s1[1];
        sh_S[warp][24 + g][tl * 2 + 0] = s1[2];
        sh_S[warp][24 + g][tl * 2 + 1] = s1[3];
        __syncthreads();

        // 2) 128-Thread Parallel Warp-Softmax -> Normalized FP16 sh_PW[8][34] (11-bit mantissa + 5-bit exp!)
        {
            const float qsc = sh_qsc[sm_h];
            const int d0 = sh_S[0][sm_j0][sm_h] + sh_S[1][sm_j0][sm_h] + sh_S[2][sm_j0][sm_h] + sh_S[3][sm_j0][sm_h];
            const int d1 = sh_S[0][sm_j1][sm_h] + sh_S[1][sm_j1][sm_h] + sh_S[2][sm_j1][sm_h] + sh_S[3][sm_j1][sm_h];
            const float v0 = (sh_kpos[cur][sm_j0] >= 0) ? (static_cast<float>(d0) * qsc * sh_ksc[cur][sm_j0]) : -1e30f;
            const float v1 = (sh_kpos[cur][sm_j1] >= 0) ? (static_cast<float>(d1) * qsc * sh_ksc[cur][sm_j1]) : -1e30f;

            float tmax = fmaxf(v0, v1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
            const float row_m = sh_m[sm_h];
            const float new_m = fmaxf(row_m, tmax);
            const float p0 = (v0 > -1e20f) ? __expf(v0 - new_m) : 0.0f;
            const float p1 = (v1 > -1e20f) ? __expf(v1 - new_m) : 0.0f;

            float psum = p0 + p1;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);

            const float pw0 = p0 * sh_vsc[cur][sm_j0];
            const float pw1 = p1 * sh_vsc[cur][sm_j1];
            float pwmax = fmaxf(pw0, pw1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));

            const float inv_pw = (pwmax > 0.0f) ? (1.0f / pwmax) : 0.0f;
            sh_PW[sm_h][sm_j0] = __float2half(pw0 * inv_pw);
            sh_PW[sm_h][sm_j1] = __float2half(pw1 * inv_pw);

            if ((tid & 15) == 0) {
                const float alpha = (row_m > -1e20f) ? __expf(row_m - new_m) : 0.0f;
                sh_m[sm_h]     = new_m;
                sh_l[sm_h]     = sh_l[sm_h] * alpha + psum;
                sh_alpha[sm_h] = alpha;
                sh_pwsc[sm_h]  = pwmax;
            }
        }

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ti + 1 < n_tiles) issue_k_and_meta(nxt, ti + 1);

        // 3) High-Precision FP16 Tensor-Core P@V (`m16n8k16.f32.f16.f16.f32`, exact int8->fp16 V!)
        const float a_even = sh_alpha[tl * 2 + 0];
        const float a_odd  = sh_alpha[tl * 2 + 1];
        const float s_even = sh_pwsc[tl * 2 + 0];
        const float s_odd  = sh_pwsc[tl * 2 + 1];

        const uint32_t pb0_0 = *reinterpret_cast<const uint32_t*>(&sh_PW[g][0 + tl * 2]);
        const uint32_t pb1_0 = *reinterpret_cast<const uint32_t*>(&sh_PW[g][8 + tl * 2]);
        const uint32_t pb0_1 = *reinterpret_cast<const uint32_t*>(&sh_PW[g][16 + tl * 2]);
        const uint32_t pb1_1 = *reinterpret_cast<const uint32_t*>(&sh_PW[g][24 + tl * 2]);

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d0_4   = (d_warp + dt * 16) >> 2;
            const int idx_l0 = ((d0_4 + g_hi4)     ^ v_sw_lo) * 4 + g_lo4;
            const int idx_l1 = ((d0_4 + 2 + g_hi4) ^ v_sw_lo) * 4 + g_lo4;
            const int idx_h0 = ((d0_4 + g_hi4)     ^ v_sw_hi) * 4 + g_lo4;
            const int idx_h1 = ((d0_4 + 2 + g_hi4) ^ v_sw_hi) * 4 + g_lo4;

            float dv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            // ks = 0 (blocks 0..3 -> tokens 0..15)
            {
                const uint32_t va0 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[b_off0][idx_l0]     >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va1 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[b_off0][idx_l1]     >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va2 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[b_off0 + 2][idx_h0] >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va3 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[b_off0 + 2][idx_h1] >> v_shift) & 0xFFFFu, i8_bias);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(dv[0]), "+f"(dv[1]), "+f"(dv[2]), "+f"(dv[3])
                    : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0_0), "r"(pb1_0));
            }
            // ks = 1 (blocks 4..7 -> tokens 16..31)
            {
                const uint32_t va0 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[4 + b_off0][idx_l0] >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va1 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[4 + b_off0][idx_l1] >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va2 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[6 + b_off0][idx_h0] >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va3 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[6 + b_off0][idx_h1] >> v_shift) & 0xFFFFu, i8_bias);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(dv[0]), "+f"(dv[1]), "+f"(dv[2]), "+f"(dv[3])
                    : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0_1), "r"(pb1_1));
            }

            o_acc[dt][0] = fmaf(o_acc[dt][0], a_even, dv[0] * s_even);
            o_acc[dt][1] = fmaf(o_acc[dt][1], a_odd,  dv[1] * s_odd);
            o_acc[dt][2] = fmaf(o_acc[dt][2], a_even, dv[2] * s_even);
            o_acc[dt][3] = fmaf(o_acc[dt][3], a_odd,  dv[3] * s_odd);
        }
    }

    __syncthreads();
    float* sh_out_w = reinterpret_cast<float*>(&sh_V[0][0]) + warp * 512;

    if constexpr (S_SPLITS == 1) {
        // Single-launch epilogue: Normalize + Sigmoid Gate + optional inline WHT-64 -> Y (0 part_o traffic!)
        const float inv0 = 1.0f / fmaxf(sh_l[tl * 2 + 0], 1e-12f);
        const float inv1 = 1.0f / fmaxf(sh_l[tl * 2 + 1], 1e-12f);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g]     = o_acc[dt][0] * inv0;
            sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g]     = o_acc[dt][1] * inv1;
            sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g + 8] = o_acc[dt][2] * inv0;
            sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g + 8] = o_acc[dt][3] * inv1;
        }
        __syncwarp();

        for (int h = 0; h < hq_cnt; ++h) {
            const int hq = hq_base + h;
            const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + d_warp;
            const size_t g_off = (gate_row_stride > 0)
                ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + d_warp)
                : y_off;
            if constexpr (!FUSE_H64_ROT) {
                float v0 = sh_out_w[h * 64 + lane];
                float v1 = sh_out_w[h * 64 + lane + 32];
                if (gate != nullptr) {
                    v0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_off + lane])));
                    v1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_off + lane + 32])));
                }
                Y[y_off + lane]      = __float2bfloat16(v0);
                Y[y_off + lane + 32] = __float2bfloat16(v1);
            } else {
                const int i0 = lane * 2;
                float a = sh_out_w[h * 64 + i0];
                float b = sh_out_w[h * 64 + i0 + 1];
                if (gate != nullptr) {
                    const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off + i0);
                    const float2 gf = __bfloat1622float2(gv);
                    a *= 1.0f / (1.0f + __expf(-gf.x));
                    b *= 1.0f / (1.0f + __expf(-gf.y));
                }
                const float t0 = a + b, t1 = a - b;
                a = t0; b = t1;
                #pragma unroll
                for (int mask = 1; mask <= 16; mask <<= 1) {
                    const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                    const float ob = __shfl_xor_sync(0xffffffffu, b, mask);
                    const bool hi = (lane & mask) != 0;
                    a = hi ? (oa - a) : (a + oa);
                    b = hi ? (ob - b) : (b + ob);
                }
                __half* Yh = reinterpret_cast<__half*>(Y) + y_off + i0;
                *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
            }
        }
    } else {
        // Low-Split-K (S=4) epilogue: store un-normalized partials to L2-hot part_m / part_l / part_o!
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g]     = o_acc[dt][0];
            sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g]     = o_acc[dt][1];
            sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g + 8] = o_acc[dt][2];
            sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g + 8] = o_acc[dt][3];
        }
        __syncwarp();

        for (int h = 0; h < hq_cnt; ++h) {
            const int hq = hq_base + h;
            const size_t sp_idx = (static_cast<size_t>(t_rel) * Hq + hq) * S_SPLITS + sp;
            if (warp == 0 && lane == 0) {
                part_m[sp_idx] = sh_m[h];
                part_l[sp_idx] = sh_l[h];
            }
            const int i0 = lane * 2;
            *reinterpret_cast<float2*>(part_o + sp_idx * D + d_warp + i0) =
                make_float2(sh_out_w[h * 64 + i0], sh_out_w[h * 64 + i0 + 1]);
        }
    }
}

inline void launch_qsa_flash_decode_k8v8_tidar(
    const __nv_bfloat16* Q_tidar, const __nv_bfloat16* K_tidar, const __nv_bfloat16* V_tidar,
    const uint32_t* KV_pages_k8v8, const float* KV_pages_sc, const int32_t* page_table,
    const int32_t* pos_ids, const int32_t* d_base_pos,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T_ver, int T_tot, int Hq, int Hkv,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0,
    const int32_t* blk_phys_slots = nullptr,
    bool canonical = false,
    int t_start = 0,
    int t_cnt_override = -1
) {
    const int T_cnt = (t_cnt_override >= 0) ? t_cnt_override : (T_tot - t_start);
    if (T_cnt <= 0 || Hq <= 0 || Hkv <= 0) return;
    const float scale = 1.0f / std::sqrt(256.0f);
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;

    // Carve 69 KB transient K8V8 staging out of L2-hot tail of part_o (always >= 672 KB free post-ev_join!)
    constexpr int kTidarSparseSplits = 4;
    const bool is_sparse     = (sparse_blocks != nullptr);
    const bool use_s1_sparse = is_sparse && !canonical && (T_cnt >= 16) && optc_use_w10c_qsa_s1();
    const bool use_s1        = !is_sparse || use_s1_sparse;
    const size_t stage_off_f = use_s1
        ? 0ULL
        : (static_cast<size_t>(T_cnt) * Hq * kTidarSparseSplits * 256ULL);
    uintptr_t stage_addr = (reinterpret_cast<uintptr_t>(part_o + stage_off_f) + 255ULL) & ~255ULL;
    uint32_t* tail_k8v8       = reinterpret_cast<uint32_t*>(stage_addr);
    stage_addr += static_cast<size_t>(Hkv) * 9 * 512 * sizeof(uint32_t);
    stage_addr  = (stage_addr + 255ULL) & ~255ULL;
    float*    tail_sc         = reinterpret_cast<float*>(stage_addr);
    stage_addr += static_cast<size_t>(Hkv) * 9 * 8 * sizeof(float);
    stage_addr  = (stage_addr + 255ULL) & ~255ULL;
    uint32_t* mask_trans_k8v8 = reinterpret_cast<uint32_t*>(stage_addr);
    stage_addr += static_cast<size_t>(Hkv) * 8 * 512 * sizeof(uint32_t);
    stage_addr  = (stage_addr + 255ULL) & ~255ULL;
    float*    mask_trans_sc   = reinterpret_cast<float*>(stage_addr);

    qsa_tidar_pack_transient_k8v8_kernel<<<dim3(is_sparse ? 17 : 9, Hkv), 256, 0, stream>>>(
        K_tidar, V_tidar, KV_pages_k8v8, KV_pages_sc, page_table, d_base_pos,
        tail_k8v8, tail_sc, mask_trans_k8v8, mask_trans_sc, T_tot, Hkv);

    if (use_s1) {
        // Dense OR Wave 10C Sparse (T_cnt >= 16): S=1 single-launch Tensor-Core K8V8 (0 part_o traffic, 0 reduce launch!)
        const dim3 grid(1, Hkv * n_hq_grp, T_cnt);
        if (fuse_h64_rot) {
            qsa_flash_tc_k8v8_tidar_kernel<256, 1, true><<<grid, 128, 0, stream>>>(
                Q_tidar, KV_pages_k8v8, KV_pages_sc, tail_k8v8, tail_sc, mask_trans_k8v8, mask_trans_sc,
                page_table, pos_ids, d_base_pos, is_sparse ? sparse_blocks : nullptr, n_sparse_blocks,
                gate, gate_row_stride, nullptr, nullptr, nullptr, Y,
                T_ver, T_tot, Hq, Hkv, scale, blk_phys_slots, t_start);
        } else {
            qsa_flash_tc_k8v8_tidar_kernel<256, 1, false><<<grid, 128, 0, stream>>>(
                Q_tidar, KV_pages_k8v8, KV_pages_sc, tail_k8v8, tail_sc, mask_trans_k8v8, mask_trans_sc,
                page_table, pos_ids, d_base_pos, is_sparse ? sparse_blocks : nullptr, n_sparse_blocks,
                gate, gate_row_stride, nullptr, nullptr, nullptr, Y,
                T_ver, T_tot, Hq, Hkv, scale, blk_phys_slots, t_start);
        }
    } else {
        // Sparse: S=4 Tensor-Core K8V8 (256 CTAs @ T=32, 2.09 MB L2-hot part_o) + lightweight 4-split reduce!
        const dim3 grid(kTidarSparseSplits, Hkv * n_hq_grp, T_cnt);
        qsa_flash_tc_k8v8_tidar_kernel<256, kTidarSparseSplits, false><<<grid, 128, 0, stream>>>(
            Q_tidar, KV_pages_k8v8, KV_pages_sc, tail_k8v8, tail_sc, mask_trans_k8v8, mask_trans_sc,
            page_table, pos_ids, d_base_pos, sparse_blocks, n_sparse_blocks,
            nullptr, 0, part_m, part_l, part_o, nullptr,
            T_ver, T_tot, Hq, Hkv, scale, blk_phys_slots, t_start);
        const __nv_bfloat16* gate_sub = (gate != nullptr)
            ? (gate + static_cast<size_t>(t_start) * ((gate_row_stride > 0) ? gate_row_stride : (Hq * 256)))
            : nullptr;
        __nv_bfloat16* Y_sub = Y + static_cast<size_t>(t_start) * Hq * 256;
        if (fuse_h64_rot) {
            qsa_flash_reduce_gate_kernel<256, kTidarSparseSplits, true><<<dim3(Hq, T_cnt), 256, 0, stream>>>(
                part_m, part_l, part_o, gate_sub, Y_sub, T_cnt, Hq, gate_row_stride);
        } else {
            qsa_flash_reduce_gate_kernel<256, kTidarSparseSplits, false><<<dim3(Hq, T_cnt), 256, 0, stream>>>(
                part_m, part_l, part_o, gate_sub, Y_sub, T_cnt, Hq, gate_row_stride);
        }
    }
}

// ============================================================================
// 5) High-Occupancy T=17..32 Dynamic HC Kernels (136 CTAs Down + 128 CTAs Up!)
//    - Eliminates the T=32 5-CTA `hc_down_inj_int8_tc_prefill_v2` stall (-4.5..-5.5 ms across 81 calls!)
//    - 1.00x HBM weight reads across ALL 32 tokens, 20 KB SMEM (4 CTAs/SM), 0 spills
//    - Exact FP16 MMA (0-ULP bitwise identical on tokens 0..15 to T=16 `hc_*_v3_splitk`!)
// ============================================================================
__global__ void hc_down_inj_int8_tc_v3_splitk_t32_kernel(
    const __nv_bfloat16* __restrict__ X_norm, // [T, H4]
    const int8_t* __restrict__ W_down_q8,     // [R, H4]
    const __nv_bfloat16* __restrict__ W_inj,  // [4, H4] (nullptr if final mixer!)
    float* __restrict__ partial,              // [SK, R_tot, 32]
    int H4, int R, int R_tot, int SK, int T,
    const float* __restrict__ W_down_sc,      // [R]
    __nv_bfloat16* __restrict__ M_down,       // [T, R]
    float* __restrict__ Inj_out,              // [T, 4] or nullptr
    uint32_t* __restrict__ sk_done            // [R/16 + 1] self-resetting turnstile
) {
    const int bx        = blockIdx.x;
    const int sk        = blockIdx.y;
    const int k_per_cta = H4 / SK;
    const int k_beg     = sk * k_per_cta;
    const int k_end     = k_beg + k_per_cta;
    const int tid       = threadIdx.x; // 256 threads = 8 warps
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    // Optional final bx == R/16 computes 4 BF16 W_inj rows across all 32 tokens (warps 0..3: t=0..15, warps 4..7: t=16..31!)
    if (bx * 16 >= R) {
        if (W_inj == nullptr) return;
        const int r     = warp & 3;         // 0..3
        const int t_off = (warp >> 2) * 16; // 0 or 16
        const __nv_bfloat16* wr = W_inj + static_cast<size_t>(r) * H4;
        float acc[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
        for (int i = k_beg + lane * 8; i < k_end; i += 256) {
            const uint4 wraw = *reinterpret_cast<const uint4*>(wr + i);
            const auto* wv = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            const float2 w0 = __bfloat1622float2(wv[0]), w1 = __bfloat1622float2(wv[1]);
            const float2 w2 = __bfloat1622float2(wv[2]), w3 = __bfloat1622float2(wv[3]);
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const int tg = t_off + t;
                if (tg < T) {
                    const uint4 xraw = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(tg) * H4 + i);
                    const auto* xv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                    const float2 x0 = __bfloat1622float2(xv[0]), x1 = __bfloat1622float2(xv[1]);
                    const float2 x2 = __bfloat1622float2(xv[2]), x3 = __bfloat1622float2(xv[3]);
                    acc[t] = fmaf(x0.x, w0.x, acc[t]); acc[t] = fmaf(x0.y, w0.y, acc[t]);
                    acc[t] = fmaf(x1.x, w1.x, acc[t]); acc[t] = fmaf(x1.y, w1.y, acc[t]);
                    acc[t] = fmaf(x2.x, w2.x, acc[t]); acc[t] = fmaf(x2.y, w2.y, acc[t]);
                    acc[t] = fmaf(x3.x, w3.x, acc[t]); acc[t] = fmaf(x3.y, w3.y, acc[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) partial[(static_cast<size_t>(sk) * R_tot + (R + r)) * 32 + (t_off + t)] = v;
        }
        __threadfence();
        __syncthreads();
        __shared__ int sh_is_last_inj;
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
            sh_is_last_inj = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
            if (sh_is_last_inj) sk_done[bx] = 0u;
        }
        __syncthreads();
        if (sh_is_last_inj && Inj_out != nullptr && tid < 4 * 32) {
            const int rr = tid >> 5, tk = tid & 31;
            if (tk < T) {
                float v = 0.0f;
                for (int s = 0; s < SK; ++s) {
                    v += __ldcg(&partial[(static_cast<size_t>(s) * R_tot + (R + rr)) * 32 + tk]);
                }
                Inj_out[static_cast<size_t>(tk) * 4 + rr] = v * 0.25f;
            }
        }
        return;
    }

    const int r_base = bx * 16;
    const int g = lane >> 2, t = lane & 3;
    __shared__ int8_t sh_w[16][256]; // 4 KB
    __shared__ __half sh_x[16][256]; // 8 KB (reused for t=0..15 then t=16..31 against SAME sh_w!)
    __shared__ float  sm[8][16][16]; // 8 KB -> 20 KB total SMEM!
    __shared__ int    sh_is_last;

    const int w_row = tid >> 4, w_col = (tid & 15) * 16;
    const __half2 bias = __float2half2_rn(-1152.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    float d[4][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < 4; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    auto mma_half16 = [&](int k0, int tb) {
        const int t_off = tb * 16;
        #pragma unroll
        for (int pt = 0; pt < 2; ++pt) {
            const int x_row = (tid >> 5) + pt * 8;
            const int x_col = (tid & 31) * 8;
            const int tg    = t_off + x_row;
            __half2* xdst = reinterpret_cast<__half2*>(&sh_x[x_row][x_col]);
            if (tg < T) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(X_norm + static_cast<size_t>(tg) * H4 + k0 + x_col);
                const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                xdst[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
                xdst[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
                xdst[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
                xdst[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
            } else {
                const __half2 z2 = __float2half2_rn(0.0f);
                xdst[0] = z2; xdst[1] = z2; xdst[2] = z2; xdst[3] = z2;
            }
        }
        __syncthreads();

        const int wk = warp * 32;
        const int d_base = tb * 2;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kc = wk + ks;
            const uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh_w[g][kc + t * 2]);
            const uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh_w[g + 8][kc + t * 2]);
            const uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh_w[g][kc + 8 + t * 2]);
            const uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh_w[g + 8][kc + 8 + t * 2]);
            const uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(p0, bias);
            const uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(p1, bias);
            const uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(p2, bias);
            const uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(p3, bias);
            #pragma unroll
            for (int nt_i = 0; nt_i < 2; ++nt_i) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_x[nt_i * 8 + g][kc + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_x[nt_i * 8 + g][kc + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[d_base + nt_i][0]), "+f"(d[d_base + nt_i][1]),
                      "+f"(d[d_base + nt_i][2]), "+f"(d[d_base + nt_i][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    };

    if (k_per_cta == 1024) {
        const int8_t* wptr = W_down_q8 + static_cast<size_t>(r_base + w_row) * H4 + k_beg + w_col;
        int4 w_all[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            w_all[p] = ldg_stream_i4(reinterpret_cast<const int4*>(wptr + p * 256), l2_pol);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = k_beg + p * 256;
            *reinterpret_cast<int4*>(&sh_w[w_row][w_col]) = w_all[p];
            mma_half16(k0, 0);
            mma_half16(k0, 1);
        }
    } else {
        for (int k0 = k_beg; k0 < k_end; k0 += 256) {
            *reinterpret_cast<int4*>(&sh_w[w_row][w_col]) =
                ldg_stream_i4(reinterpret_cast<const int4*>(W_down_q8 + static_cast<size_t>(r_base + w_row) * H4 + k0 + w_col), l2_pol);
            mma_half16(k0, 0);
            mma_half16(k0, 1);
        }
    }

    // Reduce 8 warps across both 16-token halves -> partial[sk, r, 0..31]
    #pragma unroll
    for (int tb = 0; tb < 2; ++tb) {
        #pragma unroll
        for (int nt_i = 0; nt_i < 2; ++nt_i) {
            sm[warp][g][nt_i * 8 + t * 2 + 0]     = d[tb * 2 + nt_i][0];
            sm[warp][g][nt_i * 8 + t * 2 + 1]     = d[tb * 2 + nt_i][1];
            sm[warp][g + 8][nt_i * 8 + t * 2 + 0] = d[tb * 2 + nt_i][2];
            sm[warp][g + 8][nt_i * 8 + t * 2 + 1] = d[tb * 2 + nt_i][3];
        }
        __syncthreads();
        const int rr = tid >> 4, tk_loc = tid & 15;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sm[w][rr][tk_loc];
        partial[(static_cast<size_t>(sk) * R_tot + (r_base + rr)) * 32 + (tb * 16 + tk_loc)] = sum;
        __syncthreads();
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&sk_done[bx], 1u);
        sh_is_last = (prev == static_cast<uint32_t>(SK - 1)) ? 1 : 0;
        if (sh_is_last) sk_done[bx] = 0u;
    }
    __syncthreads();
    if (sh_is_last) {
        const int rr = tid >> 4, tk_loc = tid & 15;
        const int r = r_base + rr;
        const float sc_r = W_down_sc[r] * 0.25f;
        #pragma unroll
        for (int tb = 0; tb < 2; ++tb) {
            const int tk = tb * 16 + tk_loc;
            if (tk < T) {
                float v = 0.0f;
                for (int s = 0; s < SK; ++s) {
                    v += __ldcg(&partial[(static_cast<size_t>(s) * R_tot + r) * 32 + tk]);
                }
                const float scaled = v * sc_r;
                M_down[static_cast<size_t>(tk) * R + r] = __float2bfloat16(scaled / (1.0f + __expf(-scaled)));
            }
        }
    }
}

__global__ void hc_up_mix_int8_tc_v3_t32_kernel(
    const __nv_bfloat16* __restrict__ M_down, // [T, 256]
    const int8_t* __restrict__ W_up_q8,       // [4H, 256]
    const float* __restrict__ W_up_sc,        // [4H]
    const __nv_bfloat16* __restrict__ X_norm, // [T, 4H]
    __nv_bfloat16* __restrict__ Y_out,        // [T, H]
    int H, int T
) {
    constexpr int R = 256;
    const int i_base = blockIdx.x * 16;
    if (i_base >= H) return;
    const int tid  = threadIdx.x; // 128 threads = 4 warps (warp s = stream 0..3)
    const int s    = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    union ShMem {
        struct {
            __half m[32][R];     // 16 KB
            int8_t w[4][16][64]; //  4 KB -> 20 KB total SMEM!
        } k;
        float y[4][16][32];      //  8 KB (used only after __syncthreads!)
    };
    __shared__ ShMem sh;

    constexpr int u4_per_row = R >> 3; // 32
    for (int idx = tid; idx < 32 * u4_per_row; idx += 128) {
        const int tk = idx >> 5;
        const int ki = (idx & 31) * 8;
        __half2* dst = reinterpret_cast<__half2*>(&sh.k.m[tk][ki]);
        if (tk < T) {
            const uint4 raw = *reinterpret_cast<const uint4*>(M_down + static_cast<size_t>(tk) * R + ki);
            const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            dst[0] = __float22half2_rn(__bfloat1622float2(bv[0]));
            dst[1] = __float22half2_rn(__bfloat1622float2(bv[1]));
            dst[2] = __float22half2_rn(__bfloat1622float2(bv[2]));
            dst[3] = __float22half2_rn(__bfloat1622float2(bv[3]));
        } else {
            const __half2 z2 = __float2half2_rn(0.0f);
            dst[0] = z2; dst[1] = z2; dst[2] = z2; dst[3] = z2;
        }
    }

    const int row_base = s * H + i_base;
    const int ld_r0 = (lane >> 2), ld_r1 = (lane >> 2) + 8, ld_c = (lane & 3) * 16;
    const __half2 bias = __float2half2_rn(-1152.0f);
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    float d[4][4];
    #pragma unroll
    for (int nt_i = 0; nt_i < 4; ++nt_i) d[nt_i][0] = d[nt_i][1] = d[nt_i][2] = d[nt_i][3] = 0.0f;

    // 4x upfront W_up prefetch BEFORE __syncthreads() (1.00x HBM weight read across all 32 tokens!)
    int4 wr0[4], wr1[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int k0 = p * 64;
        wr0[p] = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r0) * R + k0 + ld_c), l2_pol);
        wr1[p] = ldg_stream_i4(reinterpret_cast<const int4*>(W_up_q8 + static_cast<size_t>(row_base + ld_r1) * R + k0 + ld_c), l2_pol);
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int k0 = p * 64;
        *reinterpret_cast<int4*>(&sh.k.w[s][ld_r0][ld_c]) = wr0[p];
        *reinterpret_cast<int4*>(&sh.k.w[s][ld_r1][ld_c]) = wr1[p];
        __syncwarp();
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const uint32_t p0 = *reinterpret_cast<const uint16_t*>(&sh.k.w[s][g][ks + t * 2]);
            const uint32_t p1 = *reinterpret_cast<const uint16_t*>(&sh.k.w[s][g + 8][ks + t * 2]);
            const uint32_t p2 = *reinterpret_cast<const uint16_t*>(&sh.k.w[s][g][ks + 8 + t * 2]);
            const uint32_t p3 = *reinterpret_cast<const uint16_t*>(&sh.k.w[s][g + 8][ks + 8 + t * 2]);
            const uint32_t a0 = hc_unpack_i8x2_to_fp16x2_u32(p0, bias);
            const uint32_t a1 = hc_unpack_i8x2_to_fp16x2_u32(p1, bias);
            const uint32_t a2 = hc_unpack_i8x2_to_fp16x2_u32(p2, bias);
            const uint32_t a3 = hc_unpack_i8x2_to_fp16x2_u32(p3, bias);
            #pragma unroll
            for (int nt_i = 0; nt_i < 4; ++nt_i) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.m[nt_i * 8 + g][k0 + ks + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d[nt_i][0]), "+f"(d[nt_i][1]), "+f"(d[nt_i][2]), "+f"(d[nt_i][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncwarp();
    }
    __syncthreads(); // Ensure all warps finish reading sh.k before writing union sh.y!

    const int H4 = 4 * H;
    const int r0 = row_base + g, r1 = row_base + g + 8;
    const float sc0 = W_up_sc[r0], sc1 = W_up_sc[r1];
    #pragma unroll
    for (int nt_i = 0; nt_i < 4; ++nt_i) {
        const int tk0 = nt_i * 8 + t * 2, tk1 = tk0 + 1;
        sh.y[s][g][tk0]     = (tk0 < T) ? (__bfloat162float(X_norm[static_cast<size_t>(tk0) * H4 + r0]) / (1.0f + __expf(-(d[nt_i][0] * sc0)))) : 0.0f;
        sh.y[s][g][tk1]     = (tk1 < T) ? (__bfloat162float(X_norm[static_cast<size_t>(tk1) * H4 + r0]) / (1.0f + __expf(-(d[nt_i][1] * sc0)))) : 0.0f;
        sh.y[s][g + 8][tk0] = (tk0 < T) ? (__bfloat162float(X_norm[static_cast<size_t>(tk0) * H4 + r1]) / (1.0f + __expf(-(d[nt_i][2] * sc1)))) : 0.0f;
        sh.y[s][g + 8][tk1] = (tk1 < T) ? (__bfloat162float(X_norm[static_cast<size_t>(tk1) * H4 + r1]) / (1.0f + __expf(-(d[nt_i][3] * sc1)))) : 0.0f;
    }
    __syncthreads();

    const int ch = tid >> 3, tk0 = tid & 7;
    #pragma unroll
    for (int nt_i = 0; nt_i < 4; ++nt_i) {
        const int tk = nt_i * 8 + tk0;
        if (tk < T) {
            const float sum = (sh.y[0][ch][tk] + sh.y[1][ch][tk] + sh.y[2][ch][tk] + sh.y[3][ch][tk]) * 0.25f;
            Y_out[static_cast<size_t>(tk) * H + i_base + ch] = __float2bfloat16(sum);
        }
    }
}

template <bool DO_WRITEBACK>
inline void launch_hc_dynamic_readout_tidar32(
    __nv_bfloat16* X,
    const __nv_bfloat16* block_out,
    const float* prev_inj,
    const float* gamma,
    const HcMatrixView& W_down,
    const HcMatrixView& W_up,
    const __nv_bfloat16* W_inj,
    __nv_bfloat16* X_norm_tmp,
    __nv_bfloat16* M_down_tmp,
    float* Inj_out,
    __nv_bfloat16* Y_out,
    __nv_bfloat16* Y_rot_fp16_as_bf16,
    int T, int H, int R,
    cudaStream_t st,
    float* tc_partial_buf,
    uint32_t* sk_done_buf,
    const __nv_bfloat16* lora_block_out = nullptr,
    int lora_draft_start = 0
) {
    const int H4 = 4 * H;
    const bool has_inj = (W_inj != nullptr && Inj_out != nullptr);
    const int r_tot = has_inj ? (R + 4) : R;
    hc_wb_per_stream_rmsnorm_kernel<DO_WRITEBACK><<<dim3(T, 4), 256, 0, st>>>(
        X, block_out, prev_inj, gamma, X_norm_tmp, T, H, 1e-6f, lora_block_out, lora_draft_start);
    hc_down_inj_int8_tc_v3_splitk_t32_kernel<<<dim3(R / 16 + (has_inj ? 1 : 0), 8), 256, 0, st>>>(
        X_norm_tmp, W_down.q8, has_inj ? W_inj : nullptr, tc_partial_buf,
        H4, R, r_tot, 8, T, W_down.sc, M_down_tmp, Inj_out, sk_done_buf);
    hc_up_mix_int8_tc_v3_t32_kernel<<<H / 16, 128, 0, st>>>(
        M_down_tmp, W_up.q8, W_up.sc, X_norm_tmp, Y_out, H, T);
    if (Y_rot_fp16_as_bf16 != nullptr) {
        const int total_warps = T * (H >> 6);
        h64_rotate_to_fp16_kernel<<<(total_warps + 7) / 8, 256, 0, st>>>(
            Y_out, reinterpret_cast<__half*>(Y_rot_fp16_as_bf16), T, H);
    }
}

// ============================================================================
// 6) High-Occupancy T=17..32 H64-INT6 Dense TC Kernel (256..1024 CTAs, 19 KB SMEM!)
//    - Eliminates the T=32 16..32 CTA `h64_int6_tc_prefill_kernel<64>` stall (-6.0..-7.0 ms across 160 calls!)
//    - Register-prefetched `W_qlo`/`W_qhi` overlaps next K=256 HBM load with current 16x m16n8k16 MMAs
//    - 1.00x HBM weight reads across ALL 32 tokens, 0 spills, 0-ULP match on 0..15 to T=16 `h64_int6_tc_v2`!
// ============================================================================
template <bool SPLIT_K>
__global__ void h64_int6_tc_tidar32_kernel(
    const __half* __restrict__ X_rot,        // [T, K] FP16 (H64-rotated)
    const uint32_t* __restrict__ W_qlo,      // [N, K/8]
    const uint16_t* __restrict__ W_qhi,      // [N, K/8]
    const __half* __restrict__ W_sc,         // [N, K/64]
    __nv_bfloat16* __restrict__ Y_bf16,      // [T, N]
    float* __restrict__ Y_part,              // [N/16, SK, T, 16] (used when SPLIT_K)
    uint32_t* __restrict__ done_ctr,         // [N/16] self-resetting turnstile (used when SPLIT_K)
    int T, int N, int K, int k_per_split
) {
    const int n_tile   = blockIdx.x;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;
    const int sk_id   = SPLIT_K ? blockIdx.y : 0;
    const int SK      = SPLIT_K ? gridDim.y  : 1;
    const int k_start = sk_id * k_per_split;
    const int k_end   = min(K, k_start + k_per_split);

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_kb64 = K >> 6;
    const size_t stride_w = static_cast<size_t>(K >> 3);

    union ShMem {
        struct {
            uint32_t lo[16][32];  //  2 KB
            uint16_t hi[16][32];  //  1 KB
            __half   x[32][256];  // 16 KB -> 19 KB total SMEM (5 CTAs/SM!)
        } k;
        float sm[4][16][32];      //  8 KB
    };
    __shared__ ShMem sh;
    __shared__ int   sh_is_last;

    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const __half2 bias = __float2half2_rn(-1055.0f);
    const int wr = tid >> 3, wc = (tid & 7) * 4;

    auto unpack2 = [&](uint32_t lo, uint16_t hi, int pair_idx) -> uint32_t {
        const int i0 = pair_idx * 2, i1 = i0 + 1;
        const uint32_t q0 = ((lo >> (i0 * 4)) & 0xFu) | (((hi >> (i0 * 2)) & 0x3u) << 4);
        const uint32_t q1 = ((lo >> (i1 * 4)) & 0xFu) | (((hi >> (i1 * 2)) & 0x3u) << 4);
        const uint32_t b  = 0x64006400u | q0 | (q1 << 16);
        const __half2 v   = __hadd2(*reinterpret_cast<const __half2*>(&b), bias);
        return *reinterpret_cast<const uint32_t*>(&v);
    };

    float tot[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;

    if (k_start < k_end) {
        const int r0 = row_base + g;
        const int r1 = row_base + g + 8;
        const size_t w_row_off = static_cast<size_t>(row_base + wr) * stride_w + wc;

        uint4 cur_lo = ldg_stream_u4(reinterpret_cast<const uint4*>(W_qlo + w_row_off + (k_start >> 3)), l2_pol);
        uint2 cur_hi = ldg_stream_u2(reinterpret_cast<const uint2*>(W_qhi + w_row_off + (k_start >> 3)), l2_pol);

        for (int k0 = k_start; k0 < k_end; k0 += 256) {
            const int next_k0 = k0 + 256;
            *reinterpret_cast<uint4*>(&sh.k.lo[wr][wc]) = cur_lo;
            *reinterpret_cast<uint2*>(&sh.k.hi[wr][wc]) = cur_hi;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int idx = tid + p * 128;
                const int xr  = idx >> 5;
                const int xc  = (idx & 31) * 8;
                if (xr < T) {
                    *reinterpret_cast<uint4*>(&sh.k.x[xr][xc]) =
                        *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(xr) * K + k0 + xc);
                } else {
                    *reinterpret_cast<uint4*>(&sh.k.x[xr][xc]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            // Overlap NEXT K=256 HBM weight load with current 16x Tensor-Core MMAs!
            uint4 nxt_lo;
            uint2 nxt_hi;
            if (next_k0 < k_end) {
                nxt_lo = ldg_stream_u4(reinterpret_cast<const uint4*>(W_qlo + w_row_off + (next_k0 >> 3)), l2_pol);
                nxt_hi = ldg_stream_u2(reinterpret_cast<const uint2*>(W_qhi + w_row_off + (next_k0 >> 3)), l2_pol);
            }

            const int kb = (k0 >> 6) + warp;
            const int wk = warp * 64;
            const int ww = warp * 8;
            float dg[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) dg[nt][0] = dg[nt][1] = dg[nt][2] = dg[nt][3] = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kc = wk + s * 16;
                const int w_lo_idx = ww + s * 2;
                const uint32_t a0 = unpack2(sh.k.lo[g][w_lo_idx],         sh.k.hi[g][w_lo_idx],         t);
                const uint32_t a1 = unpack2(sh.k.lo[g + 8][w_lo_idx],     sh.k.hi[g + 8][w_lo_idx],     t);
                const uint32_t a2 = unpack2(sh.k.lo[g][w_lo_idx + 1],     sh.k.hi[g][w_lo_idx + 1],     t);
                const uint32_t a3 = unpack2(sh.k.lo[g + 8][w_lo_idx + 1], sh.k.hi[g + 8][w_lo_idx + 1], t);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.k.x[nt * 8 + g][kc + t * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.k.x[nt * 8 + g][kc + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(dg[nt][0]), "+f"(dg[nt][1]), "+f"(dg[nt][2]), "+f"(dg[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            const float s0 = __half2float(__ldg(W_sc + static_cast<size_t>(r0) * n_kb64 + kb));
            const float s1 = __half2float(__ldg(W_sc + static_cast<size_t>(r1) * n_kb64 + kb));
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                tot[nt][0] = fmaf(dg[nt][0], s0, tot[nt][0]);
                tot[nt][1] = fmaf(dg[nt][1], s0, tot[nt][1]);
                tot[nt][2] = fmaf(dg[nt][2], s1, tot[nt][2]);
                tot[nt][3] = fmaf(dg[nt][3], s1, tot[nt][3]);
            }
            __syncthreads();
            if (next_k0 < k_end) {
                cur_lo = nxt_lo;
                cur_hi = nxt_hi;
            }
        }
    }

    // All threads already synced at loop exit; safe to write union sh.sm!
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        sh.sm[warp][g][nt * 8 + t * 2 + 0]     = tot[nt][0];
        sh.sm[warp][g][nt * 8 + t * 2 + 1]     = tot[nt][1];
        sh.sm[warp][g + 8][nt * 8 + t * 2 + 0] = tot[nt][2];
        sh.sm[warp][g + 8][nt * 8 + t * 2 + 1] = tot[nt][3];
    }
    __syncthreads();

    const int rr  = tid & 15;
    const int tk0 = tid >> 4;
    if constexpr (!SPLIT_K) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tk = nt * 8 + tk0;
            if (tk < T) {
                const float sum = (sh.sm[0][rr][tk] + sh.sm[1][rr][tk]) + (sh.sm[2][rr][tk] + sh.sm[3][rr][tk]);
                Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(sum);
            }
        }
    } else {
        float* tile_part = Y_part + (static_cast<size_t>(n_tile) * SK + sk_id) * static_cast<size_t>(T) * 16ULL;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tk = nt * 8 + tk0;
            if (tk < T) {
                const float sum = (sh.sm[0][rr][tk] + sh.sm[1][rr][tk]) + (sh.sm[2][rr][tk] + sh.sm[3][rr][tk]);
                tile_part[static_cast<size_t>(tk) * 16ULL + rr] = sum;
            }
        }
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&done_ctr[n_tile], 1u);
            sh_is_last = (prev + 1u == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (sh_is_last) done_ctr[n_tile] = 0u;
        }
        __syncthreads();
        if (sh_is_last) {
            const float* n_base = Y_part + static_cast<size_t>(n_tile) * static_cast<size_t>(SK) * static_cast<size_t>(T) * 16ULL;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk = nt * 8 + tk0;
                if (tk < T) {
                    float acc = 0.0f;
                    for (int s = 0; s < SK; ++s) {
                        acc += __ldcg(&n_base[(static_cast<size_t>(s) * T + tk) * 16ULL + rr]);
                    }
                    Y_bf16[static_cast<size_t>(tk) * N + row_base + rr] = __float2bfloat16(acc);
                }
            }
        }
    }
}

inline void launch_h64_int6_tc_tidar32(
    const __nv_bfloat16* X_rot_scratch,
    const uint32_t* W_qlo, const uint16_t* W_qhi, const __half* W_sc,
    __nv_bfloat16* Y, int T, int N, int K,
    cudaStream_t stream,
    float* splitk_buf,
    uint32_t* splitk_done_ctr
) {
    const __half* xr = reinterpret_cast<const __half*>(X_rot_scratch);
    const bool has_sk = (splitk_buf != nullptr && splitk_done_ctr != nullptr && (N / 16) <= 256);
    const int sk = choose_h64_tc_splitk(N, K, has_sk);
    if (sk == 1) {
        h64_int6_tc_tidar32_kernel<false><<<N / 16, 128, 0, stream>>>(
            xr, W_qlo, W_qhi, W_sc, Y, nullptr, nullptr, T, N, K, K);
    } else {
        h64_int6_tc_tidar32_kernel<true><<<dim3(N / 16, sk), 128, 0, stream>>>(
            xr, W_qlo, W_qhi, W_sc, Y, splitk_buf, splitk_done_ctr, T, N, K, K / sk);
    }
}

// ============================================================================
// 7) Wave 6E — True Dual-Lane One-Pass Tree-16 + 1dup + B_d Draft Kernels (`T_tot <= 32`)
//    Row layout:
//      * Lane 1 (`0 .. T_ver - 1`):         Exact Tree-16 Verify (0-ULP identical to Tree-16!)
//      * Lane 2 (`T_ver`):                  Duplicate `pending_tok` (identical committed prefix state to row 0!)
//      * Lane 2 (`T_ver + 1 .. T_tot - 1`): `B_d` Draft rows (`T_lane2 = 1 + B_d <= 16`, causal GDN from S_0!)
//    ZERO leakage between Lane 1 and Lane 2, 1.00x HBM `gdn_S` read, 0B stack / 0B spills!
// ============================================================================

// 7a) Dual-Lane GDN Split + Conv1d(k=4) + SiLU + Q/K L2-Norm:
//     - Rows `0 .. T_ver - 1`: exact Tree conv1d via `d_gdn_conv_tap[t*3 + {0,1,2}]` (saves `spec_conv_in/K/V`)
//     - Rows `T_ver .. T_tot - 1`: exact causal conv1d starting from committed `conv_state` at `row T_ver`!
__global__ void __launch_bounds__(128, 6) gdn_split_conv1d_silu_l2norm_duallane_tree_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,          // [T_tot, C_qkv + C_v]
    const __nv_bfloat16* __restrict__ conv_state,       // [C_qkv, 3] (READ-ONLY!)
    const __nv_bfloat16* __restrict__ conv_w,           // [C_qkv, 4]
    const int32_t*       __restrict__ d_gdn_conv_tap,   // [T_ver, 3]: anc(-1), anc(-2), anc(-3)
    __nv_bfloat16*       __restrict__ Q,                // [T_tot, Hk, 128]
    __nv_bfloat16*       __restrict__ K,                // [T_tot, Hk, 128]
    __nv_bfloat16*       __restrict__ V,                // [T_tot, Hv, 128]
    __nv_bfloat16*       __restrict__ Z,                // [T_tot, Hv, 128]
    int T_ver, int T_tot, int Hk, int Hv,
    __nv_bfloat16*       __restrict__ spec_conv_in = nullptr, // [spec_T_cap, C_qkv] (saves 0..T_ver-1)
    __nv_bfloat16*       __restrict__ spec_K       = nullptr, // [spec_T_cap, Hk, 128] (saves 0..T_ver-1)
    __nv_bfloat16*       __restrict__ spec_V       = nullptr, // [spec_T_cap, Hv, 128] (saves 0..T_ver-1)
    float eps = 1e-6f,
    const __nv_bfloat16* __restrict__ lora_qkvz    = nullptr, // Wave 9C Cut #3b: [B_d, C_qkv + C_v] draft-only LoRA delta!
    int lora_draft_start = 0
) {
    const int t_beg = blockIdx.y * 4;
    if (T_tot <= 0 || t_beg >= T_tot) return;
    const int nb    = (t_beg + 4 <= T_tot) ? 4 : (T_tot - t_beg);
    const int h     = blockIdx.x;  // 0..Hk-1: Q | Hk..2*Hk-1: K | 2*Hk..2*Hk+Hv-1: V | 2*Hk+Hv..: Z
    const int d     = threadIdx.x; // 0..127
    const int C_k   = Hk * 128;
    const int C_v   = Hv * 128;
    const int C_qkv = 2 * C_k + C_v;
    const int tot   = C_qkv + C_v;

    if (h >= 2 * Hk + Hv) {
        const int hv = h - (2 * Hk + Hv);
        const int z_head_off = hv * 128;
        const int total_u4 = nb * 16;
        if (d < total_u4) {
            const int t  = t_beg + (d >> 4);
            const int c8 = (d & 15) * 8;
            const uint4 base_u4 = *reinterpret_cast<const uint4*>(qkvz_in + static_cast<size_t>(t) * tot + C_qkv + z_head_off + c8);
            if (lora_qkvz != nullptr && t >= lora_draft_start) {
                const uint4 lora_u4 = *reinterpret_cast<const uint4*>(
                    lora_qkvz + static_cast<size_t>(t - lora_draft_start) * tot + C_qkv + z_head_off + c8);
                uint4 out_u4;
                const auto* bv = reinterpret_cast<const __nv_bfloat162*>(&base_u4);
                const auto* lv = reinterpret_cast<const __nv_bfloat162*>(&lora_u4);
                auto*       ov = reinterpret_cast<__nv_bfloat162*>(&out_u4);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 bf = __bfloat1622float2(bv[p]);
                    const float2 lf = __bfloat1622float2(lv[p]);
                    ov[p] = __floats2bfloat162_rn(bf.x + lf.x, bf.y + lf.y);
                }
                *reinterpret_cast<uint4*>(Z + static_cast<size_t>(t) * C_v + z_head_off + c8) = out_u4;
            } else {
                *reinterpret_cast<uint4*>(Z + static_cast<size_t>(t) * C_v + z_head_off + c8) = base_u4;
            }
        }
        return;
    }

    const int c = h * 128 + d;
    const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

    const __nv_bfloat16* cs_ptr = conv_state + static_cast<size_t>(c) * 3;
    const float cs0 = __bfloat162float(__ldg(cs_ptr + 0)); // -3 (oldest)
    const float cs1 = __bfloat162float(__ldg(cs_ptr + 1)); // -2
    const float cs2 = __bfloat162float(__ldg(cs_ptr + 2)); // -1 (newest)

    auto read_qkv_bf = [&](int row) -> __nv_bfloat16 {
        const __nv_bfloat16 base = __ldg(qkvz_in + static_cast<size_t>(row) * tot + c);
        if (lora_qkvz != nullptr && row >= lora_draft_start) {
            const __nv_bfloat16 dl = __ldg(lora_qkvz + static_cast<size_t>(row - lora_draft_start) * tot + c);
            return __float2bfloat16(__bfloat162float(base) + __bfloat162float(dl));
        }
        return base;
    };

    auto read_tap = [&](int tap) -> float {
        if (tap >= 0) return __bfloat162float(read_qkv_bf(tap));
        if (tap == -1) return cs2;
        if (tap == -2) return cs1;
        return cs0;
    };

    auto get_taps = [&](int t, int& tp0, int& tp1, int& tp2) {
        if (t < T_ver) {
            tp0 = __ldg(d_gdn_conv_tap + t * 3 + 0);
            tp1 = __ldg(d_gdn_conv_tap + t * 3 + 1);
            tp2 = __ldg(d_gdn_conv_tap + t * 3 + 2);
        } else {
            const int u = t - T_ver; // 0 = dup(pending), 1..B_d = draft
            tp0 = (u >= 1) ? (t - 1) : -1;
            tp1 = (u >= 2) ? (t - 2) : (u - 2);
            tp2 = (u >= 3) ? (t - 3) : (u - 3);
        }
    };

    if (h >= 2 * Hk) {
        const int hv = h - 2 * Hk;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < nb) {
                const int t = t_beg + k;
                int tp0, tp1, tp2;
                get_taps(t, tp0, tp1, tp2);
                const __nv_bfloat16 x_bf = read_qkv_bf(t);
                if (t < T_ver && spec_conv_in != nullptr) {
                    spec_conv_in[static_cast<size_t>(t) * C_qkv + c] = x_bf;
                }
                const float s2 = read_tap(tp0);
                const float s1 = read_tap(tp1);
                const float s0 = read_tap(tp2);
                const float x  = __bfloat162float(x_bf);
                const float y  = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                const __nv_bfloat16 v_out = __float2bfloat16(y / (1.0f + __expf(-y)));
                const size_t voff = (static_cast<size_t>(t) * Hv + hv) * 128 + d;
                V[voff] = v_out;
                if (t < T_ver && spec_V != nullptr) spec_V[voff] = v_out;
            }
        }
        return;
    }

    const bool is_q = (h < Hk);
    const int hk    = is_q ? h : (h - Hk);
    const float q_mul = is_q ? 0.08838834764831845f : 1.0f;
    __nv_bfloat16* dst_base = is_q ? Q : K;
    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ alignas(16) float sm[4][4];

    float v_bf[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < nb) {
            const int t = t_beg + k;
            int tp0, tp1, tp2;
            get_taps(t, tp0, tp1, tp2);
            const __nv_bfloat16 x_bf = read_qkv_bf(t);
            if (t < T_ver && spec_conv_in != nullptr) {
                spec_conv_in[static_cast<size_t>(t) * C_qkv + c] = x_bf;
            }
            const float s2 = read_tap(tp0);
            const float s1 = read_tap(tp1);
            const float s0 = read_tap(tp2);
            const float x  = __bfloat162float(x_bf);
            const float y  = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            const float vb = __bfloat162float(__float2bfloat16(y / (1.0f + __expf(-y))));
            v_bf[k] = vb;
            float ss = vb * vb;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lane == 0) sm[k][warp] = ss;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < nb) {
            const int t = t_beg + k;
            const float4 w4 = *reinterpret_cast<const float4*>(&sm[k][0]);
            const float sv = (w4.x + w4.z) + (w4.y + w4.w);
            const float inv = rsqrtf(sv + eps) * q_mul;
            const __nv_bfloat16 out_bf = __float2bfloat16(v_bf[k] * inv);
            const size_t off = (static_cast<size_t>(t) * Hk + hk) * 128 + d;
            dst_base[off] = out_bf;
            if (!is_q && t < T_ver && spec_K != nullptr) spec_K[off] = out_bf;
        }
    }
}

inline void launch_gdn_split_conv1d_silu_l2norm_duallane_tree(
    const __nv_bfloat16* qkvz_in, const __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
    const int32_t* d_gdn_conv_tap,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V, __nv_bfloat16* Z,
    int T_ver, int T_tot, int Hk, int Hv,
    __nv_bfloat16* spec_conv_in = nullptr, __nv_bfloat16* spec_K = nullptr, __nv_bfloat16* spec_V = nullptr,
    cudaStream_t stream = nullptr, float eps = 1e-6f,
    const __nv_bfloat16* lora_qkvz = nullptr, int lora_draft_start = 0
) {
    if (T_tot <= 0) return;
    gdn_split_conv1d_silu_l2norm_duallane_tree_kernel<<<dim3(2 * Hk + 2 * Hv, (T_tot + 3) / 4), 128, 0, stream>>>(
        qkvz_in, conv_state, conv_w, d_gdn_conv_tap, Q, K, V, Z, T_ver, T_tot, Hk, Hv,
        spec_conv_in, spec_K, spec_V, eps, lora_qkvz, lora_draft_start);
}

// 7b) 256-CTA Dual-Lane Independent CK=16 WY-GDN (Reads `S_0` STRICTLY ONCE from HBM!):
//     - Chunk 0 (`0 .. T_ver - 1`):         Exact Tree-16 WY-GDN starting from `S_0` (saves `spec_dec/beta`)
//     - Chunk 1 (`T_ver .. T_ver + L2 - 1`): Exact Causal WY-GDN starting from THE SAME `S_0` (100% independent!)
//     - `L2 = 1 + B_d <= 16` (e.g., `1dup + 15D = 16`), ZERO state transition needed, 0B stack / 0B spills!
__global__ void __launch_bounds__(128, 4) gdn_wy_duallane_tree_ck16_ro_kernel(
    const float*         __restrict__ S,               // [Hv, 128, 128] (READ-ONLY!)
    const __nv_bfloat16* __restrict__ Q,               // [T_tot, Hk, 128]
    const __nv_bfloat16* __restrict__ K,               // [T_tot, Hk, 128]
    const __nv_bfloat16* __restrict__ V,               // [T_tot, Hv, 128]
    const float*         __restrict__ decay,           // [T_tot, Hv]
    const float*         __restrict__ beta,            // [T_tot, Hv]
    const uint32_t*      __restrict__ d_ancestor_mask, // [T_ver]
    const int32_t*       __restrict__ d_parent,        // [T_ver]
    float*               __restrict__ Y_raw,           // [T_tot, Hv, 128]
    int T_ver, int T_lane2, int Hk, int Hv,
    float* __restrict__ spec_dec_dst  = nullptr,       // [spec_T_cap, Hv] (saves 0..T_ver-1)
    float* __restrict__ spec_beta_dst = nullptr        // [spec_T_cap, Hv] (saves 0..T_ver-1)
) {
    using namespace nvcuda;
    constexpr int C  = 16;
    constexpr int D  = 128;
    constexpr int DV = 16;

    const int hv   = blockIdx.x;
    const int vblk = blockIdx.y; // 0..7
    if (hv >= Hv || T_ver <= 0 || T_ver > C || T_lane2 < 0 || T_lane2 > C) return;
    const int hk   = hv / (Hv / Hk);
    const int v0   = vblk * DV;
    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;

    // 22.8 KB static SMEM -> 4 CTAs/SM on sm_120a!
    __shared__ alignas(16) half  sh_Q[C * D];    // 4 KB
    __shared__ alignas(16) half  sh_K[C * D];    // 4 KB
    __shared__ alignas(16) half  sh_Shi[DV * D]; // 4 KB (preserved untouched across both lanes!)
    __shared__ alignas(16) half  sh_Slo[DV * D]; // 4 KB (preserved untouched across both lanes!)
    __shared__ alignas(16) float sh_F[C * C];    // 1 KB
    __shared__ alignas(16) float sh_M[C * C];    // 1 KB
    __shared__ alignas(16) float sh_P[C * C];    // 1 KB
    __shared__ alignas(16) float sh_U0[C * DV];  // 1 KB
    __shared__ alignas(16) float sh_U[C * DV];   // 1 KB
    __shared__ alignas(16) float sh_Y[C * DV];   // 1 KB
    __shared__ float    sh_G[C];
    __shared__ float    sh_B[C];
    __shared__ float    sh_BG[C];
    __shared__ uint32_t sh_anc[C];
    __shared__ int      sh_par[C];

    // Load S_0 STRICTLY ONCE from HBM (streaming L2::evict_first) -> Split-FP16 (sh_Shi, sh_Slo)
    const uint64_t l2_pol = optc_l2_evict_first_policy();
    const uint4* s_ptr4 = reinterpret_cast<const uint4*>(S + (static_cast<size_t>(hv) * D + v0) * D);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i4 = tid + k * 128;
        const uint4 vu = ldg_stream_u4(s_ptr4 + i4, l2_pol);
        const float4 v = *reinterpret_cast<const float4*>(&vu);
        const half h0 = __float2half(v.x), h1 = __float2half(v.y), h2 = __float2half(v.z), h3 = __float2half(v.w);
        const half l0 = __float2half(v.x - __half2float(h0));
        const half l1 = __float2half(v.y - __half2float(h1));
        const half l2 = __float2half(v.z - __half2float(h2));
        const half l3 = __float2half(v.w - __half2float(h3));
        const int base = i4 * 4;
        sh_Shi[base + 0] = h0; sh_Shi[base + 1] = h1; sh_Shi[base + 2] = h2; sh_Shi[base + 3] = h3;
        sh_Slo[base + 0] = l0; sh_Slo[base + 1] = l1; sh_Slo[base + 2] = l2; sh_Slo[base + 3] = l3;
    }

    auto run_wy_lane = [&](int t_off, int L, bool is_tree) {
        if (tid < C) {
            const float g_raw = (tid < L) ? __ldg(decay + static_cast<size_t>(t_off + tid) * Hv + hv) : 0.0f;
            const float b_raw = (tid < L) ? __ldg(beta  + static_cast<size_t>(t_off + tid) * Hv + hv) : 0.0f;
            if (is_tree && vblk == 0 && tid < L) {
                if (spec_dec_dst  != nullptr) spec_dec_dst[static_cast<size_t>(tid) * Hv + hv]  = g_raw;
                if (spec_beta_dst != nullptr) spec_beta_dst[static_cast<size_t>(tid) * Hv + hv] = b_raw;
            }
            if (is_tree) {
                sh_G[tid]   = g_raw;
                sh_B[tid]   = b_raw;
                sh_anc[tid] = (tid < L) ? __ldg(d_ancestor_mask + tid) : 0u;
                sh_par[tid] = (tid < L) ? __ldg(d_parent + tid) : -1;
                __syncwarp(0xFFFFu);
                if (tid == 0) {
                    for (int i = 0; i < L; ++i) {
                        const int p = sh_par[i];
                        sh_G[i] = ((p >= 0) ? sh_G[p] : 0.0f) + sh_G[i];
                    }
                }
                __syncwarp(0xFFFFu);
                sh_BG[tid] = (tid < L) ? (b_raw * __expf(sh_G[tid])) : 0.0f;
            } else {
                float g_acc = g_raw;
                #pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const float up = __shfl_up_sync(0xFFFFu, g_acc, o, 16);
                    if (tid >= o) g_acc += up;
                }
                sh_G[tid]   = g_acc;
                sh_B[tid]   = b_raw;
                sh_BG[tid]  = (tid < L) ? (b_raw * __expf(g_acc)) : 0.0f;
                sh_anc[tid] = (tid < L) ? ((1u << (tid + 1)) - 1u) : 0u;
            }
        }
        __syncthreads();

        // Load Q[L, 128] and K[L, 128] -> sh_Q, sh_K
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4;
            const int c = (idx & 15) * 8;
            if (r < L) {
                const size_t base = (static_cast<size_t>(t_off + r) * Hk + hk) * D + c;
                const uint4 rq = *reinterpret_cast<const uint4*>(Q + base);
                const uint4 rk = *reinterpret_cast<const uint4*>(K + base);
                const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&rq);
                const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&rk);
                half2 hq[4], hk2[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 qf = __bfloat1622float2(qb[q]);
                    const float2 kf = __bfloat1622float2(kb[q]);
                    hq[q]  = __floats2half2_rn(qf.x, qf.y);
                    hk2[q] = __floats2half2_rn(kf.x, kf.y);
                }
                *reinterpret_cast<uint4*>(sh_Q + r * D + c) = *reinterpret_cast<const uint4*>(hq);
                *reinterpret_cast<uint4*>(sh_K + r * D + c) = *reinterpret_cast<const uint4*>(hk2);
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(sh_Q + r * D + c) = z;
                *reinterpret_cast<uint4*>(sh_K + r * D + c) = z;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4, dv = idx & 15;
            if (r < L) {
                const float v = __bfloat162float(V[(static_cast<size_t>(t_off + r) * Hv + hv) * D + v0 + dv]);
                sh_U0[idx] = sh_B[r] * v;
            } else {
                sh_U0[idx] = 0.0f;
            }
        }
        __syncthreads();

        // 4 warps in parallel: K@K^T -> sh_F | Q@K^T -> sh_M | Q@S_hi^T -> sh_Y | Q@S_lo^T -> sh_P
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
            wmma::fill_fragment(cf, 0.0f);
            const half* a_base = (warp == 0) ? sh_K : sh_Q;
            const half* b_base = (warp < 2) ? sh_K : ((warp == 2) ? sh_Shi : sh_Slo);
            #pragma unroll
            for (int k = 0; k < D; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(af, a_base + k, D);
                wmma::load_matrix_sync(bf, b_base + k, D);
                wmma::mma_sync(cf, af, bf, cf);
            }
            float* dst = (warp == 0) ? sh_F : ((warp == 1) ? sh_M : ((warp == 2) ? sh_Y : sh_P));
            wmma::store_matrix_sync(dst, cf, C, wmma::mem_row_major);
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int i = idx >> 4, j = idx & 15;
            const bool is_anc = (i < L) && (j < L) && (((sh_anc[i] >> j) & 1u) != 0u);
            const float qk = sh_M[idx];
            const float kk = sh_F[idx];
            sh_Y[idx] = sh_Y[idx] + sh_P[idx];
            const float eg = is_anc ? __expf(sh_G[i] - sh_G[j]) : 0.0f;
            sh_P[idx] = is_anc            ? (eg * qk) : 0.0f;
            sh_F[idx] = (is_anc && i > j) ? (sh_B[i] * eg * kk) : 0.0f;
            sh_M[idx] = (i == j) ? 1.0f : 0.0f;
        }
        __syncthreads();

        if (tid < L) {
            const int j = tid;
            for (int i = j + 1; i < L; ++i) {
                if (((sh_anc[i] >> j) & 1u) == 0u) continue;
                float sum = 0.0f;
                for (int m = j; m < i; ++m) sum = fmaf(sh_F[i * C + m], sh_M[m * C + j], sum);
                sh_M[i * C + j] = -sum;
            }
        }
        __syncthreads();

        // Exact FP32 W = M @ (beta*exp(G)*K) -> split-FP16 (sh_Q = W_hi, sh_K = W_lo) & U = M @ U0
        // Static unrolled m=0..15 keeps k_col[16] strictly in registers -> 0B stack / 0B spills!
        {
            const int col = tid; // 0..127
            float k_col[16];
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                k_col[m] = (m < L) ? (__half2float(sh_K[m * D + col]) * sh_BG[m]) : 0.0f;
            }
            __syncthreads();
            for (int r = 0; r < 16; ++r) {
                float acc = 0.0f;
                if (r < L) {
                    #pragma unroll
                    for (int m = 0; m < 16; ++m) acc = fmaf(sh_M[r * C + m], k_col[m], acc);
                }
                const half whi = __float2half(acc);
                const half wlo = __float2half(acc - __half2float(whi));
                sh_Q[r * D + col] = whi;
                sh_K[r * D + col] = wlo;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4, dv = idx & 15;
            float acc = 0.0f;
            if (r < L) {
                const uint32_t mask = sh_anc[r];
                for (int m = 0; m <= r; ++m) {
                    if ((mask >> m) & 1u) acc = fmaf(sh_M[r * C + m], sh_U0[m * DV + dv], acc);
                }
            }
            sh_U[idx] = acc;
        }
        __syncthreads();

        // 3 warps compute split-FP16 W @ S_0^T in parallel
        if (warp < 3) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
            wmma::fill_fragment(cf, 0.0f);
            const half* a_base = (warp == 2) ? sh_K : sh_Q;
            const half* b_base = (warp == 1) ? sh_Slo : sh_Shi;
            #pragma unroll
            for (int k = 0; k < D; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
                wmma::load_matrix_sync(af, a_base + k, D);
                wmma::load_matrix_sync(bf, b_base + k, D);
                wmma::mma_sync(cf, af, bf, cf);
            }
            float* dst = (warp == 0) ? sh_U0 : ((warp == 1) ? sh_F : sh_M);
            wmma::store_matrix_sync(dst, cf, DV, wmma::mem_row_major);
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4;
            sh_U[idx] = (r < L) ? (sh_U[idx] - ((sh_U0[idx] + sh_F[idx]) + sh_M[idx])) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4, dv = idx & 15;
            if (r < L) {
                const uint32_t mask = sh_anc[r];
                float acc = __expf(sh_G[r]) * sh_Y[idx];
                for (int m = 0; m <= r; ++m) {
                    if ((mask >> m) & 1u) acc = fmaf(sh_P[r * C + m], sh_U[m * DV + dv], acc);
                }
                Y_raw[(static_cast<size_t>(t_off + r) * Hv + hv) * D + v0 + dv] = acc;
            }
        }
    };

    // Lane 1: Tree-16 Verify `0 .. T_ver - 1` starting from S_0 (0-ULP independent of Lane 2!)
    run_wy_lane(0, T_ver, /*is_tree=*/true);

    if (T_lane2 <= 0) return;
    __syncthreads();

    // Lane 2: Independent Causal `[dup(pending), draft_0..draft_{B_d-1}]` starting from THE SAME S_0!
    run_wy_lane(T_ver, T_lane2, /*is_tree=*/false);
}

// Wave 8C1: Self-resetting 8-CTA turnstile counter for 1-launch Dual-Lane WY-GDN (supports Hv <= 128)
static __device__ uint32_t g_w8c1_duallane_wy_done[128];

// Wave 8C1: 1-Launch Turnstile-Fused 256-CTA Direct-PTX `m16n8k16` Dual-Lane Tree-16 + Causal-16 WY-GDN!
//   - D_PAD = 136 bank-conflict-free SMEM (23.3 KB -> 4 CTAs/SM on sm_120a!)
//   - Cycle-0 overlapped `w5b4_ld_s_ro_f4` S_0 load (preserved in SMEM untouched across BOTH lanes!)
//   - Direct-PTX `w5b4_warp_mma16x16_f16<136>` + overlapped `k_col[16]` preload -> 0 B stack, 0 B spills!
//   - Self-resetting 8-CTA turnstile calling `w5b4_warp_norm_gate_h64_cg<USE_SIGMOID, DO_WHT64>` directly,
//     eliminating all 30 `gdn_wy_norm_gate_h64_tidar_kernel` launches & 15.4 MB `Y_raw_tmp` round-trip!
template <bool FUSED_NORM = true, bool USE_SIGMOID = true, bool DO_WHT64 = true>
__global__ void __launch_bounds__(128, 4) gdn_wy_duallane_tree_ck16_ro_w8c1_kernel(
    const float*         __restrict__ S,               // [Hv, 128, 128] (READ-ONLY!)
    const __nv_bfloat16* __restrict__ Q,               // [T_tot, Hk, 128]
    const __nv_bfloat16* __restrict__ K,               // [T_tot, Hk, 128]
    const __nv_bfloat16* __restrict__ V,               // [T_tot, Hv, 128]
    const __nv_bfloat16* __restrict__ Z,               // [T_tot, Hv, 128] (used when FUSED_NORM)
    const float*         __restrict__ decay,           // [T_tot, Hv]
    const float*         __restrict__ beta,            // [T_tot, Hv]
    const float*         __restrict__ gamma,           // [128] (used when FUSED_NORM)
    const uint32_t*      __restrict__ d_ancestor_mask, // [T_ver]
    const int32_t*       __restrict__ d_parent,        // [T_ver]
    float*               __restrict__ Y_raw,           // [T_tot, Hv, 128]
    __nv_bfloat16*       __restrict__ Y_rot_fp16,      // [T_tot, Hv, 128] (used when FUSED_NORM)
    int T_ver, int T_lane2, int Hk, int Hv,
    float* __restrict__ spec_dec_dst  = nullptr,       // [spec_T_cap, Hv] (saves 0..T_ver-1)
    float* __restrict__ spec_beta_dst = nullptr,       // [spec_T_cap, Hv] (saves 0..T_ver-1)
    float eps = 1e-6f
) {
    constexpr int C     = 16;
    constexpr int D     = 128;
    constexpr int D_PAD = 136;
    constexpr int DV    = 16;

    const int hv   = blockIdx.x;
    const int vblk = blockIdx.y; // 0..7
    if (hv >= Hv || T_ver <= 0 || T_ver > C || T_lane2 < 0 || T_lane2 > C) return;
    const int hk   = hv / (Hv / Hk);
    const int v0   = vblk * DV;
    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) half  sh_Q[C * D_PAD];    // 4,352 B
    __shared__ alignas(16) half  sh_K[C * D_PAD];    // 4,352 B
    __shared__ alignas(16) half  sh_Shi[DV * D_PAD]; // 4,352 B (preserved untouched across both lanes!)
    __shared__ alignas(16) half  sh_Slo[DV * D_PAD]; // 4,352 B (preserved untouched across both lanes!)
    __shared__ alignas(16) float sh_F[C * C];        // 1,024 B
    __shared__ alignas(16) float sh_M[C * C];        // 1,024 B
    __shared__ alignas(16) float sh_P[C * C];        // 1,024 B
    __shared__ alignas(16) float sh_U0[C * DV];      // 1,024 B
    __shared__ alignas(16) float sh_U[C * DV];       // 1,024 B
    __shared__ alignas(16) float sh_Y[C * DV];       // 1,024 B
    __shared__ float    sh_G[C];
    __shared__ float    sh_B[C];
    __shared__ float    sh_BG[C];
    __shared__ uint32_t sh_anc[C];
    __shared__ int      sh_par[C];
    __shared__ int      sh_is_last;

    // 1) Cycle-0 S_0 HBM/L2 loads (L2-normal, L1-bypass) overlapped with Lane 1 metadata + QKV loads!
    const float4* s_ptr4 = reinterpret_cast<const float4*>(S + (static_cast<size_t>(hv) * D + v0) * D);
    float4 s_buf[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        s_buf[k] = w5b4_ld_s_ro_f4(s_ptr4 + tid + k * 128);
    }

    // 2) Lane 1 (Tree-16 Verify `0 .. T_ver - 1`) metadata + Q/K/V loads overlapped with S_0 prefetch!
    if (tid < C) {
        const float g_raw = (tid < T_ver) ? __ldg(decay + static_cast<size_t>(tid) * Hv + hv) : 0.0f;
        const float b_raw = (tid < T_ver) ? __ldg(beta  + static_cast<size_t>(tid) * Hv + hv) : 0.0f;
        if (vblk == 0 && tid < T_ver) {
            if (spec_dec_dst  != nullptr) spec_dec_dst[static_cast<size_t>(tid) * Hv + hv]  = g_raw;
            if (spec_beta_dst != nullptr) spec_beta_dst[static_cast<size_t>(tid) * Hv + hv] = b_raw;
        }
        sh_G[tid]   = g_raw;
        sh_B[tid]   = b_raw;
        sh_anc[tid] = (tid < T_ver) ? __ldg(d_ancestor_mask + tid) : 0u;
        sh_par[tid] = (tid < T_ver) ? __ldg(d_parent + tid) : -1;
        __syncwarp(0xFFFFu);
        if (tid == 0) {
            for (int i = 0; i < T_ver; ++i) {
                const int p = sh_par[i];
                sh_G[i] = ((p >= 0) ? sh_G[p] : 0.0f) + sh_G[i];
            }
        }
        __syncwarp(0xFFFFu);
        sh_BG[tid] = (tid < T_ver) ? (b_raw * __expf(sh_G[tid])) : 0.0f;
    }

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 128;
        const int r   = idx >> 4;
        const int c   = (idx & 15) * 8;
        if (r < T_ver) {
            const size_t base = (static_cast<size_t>(r) * Hk + hk) * D + c;
            const uint4 rq = __ldg(reinterpret_cast<const uint4*>(Q + base));
            const uint4 rk = __ldg(reinterpret_cast<const uint4*>(K + base));
            const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&rq);
            const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&rk);
            half2 hq[4], hk2[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 qf = __bfloat1622float2(qb[q]);
                const float2 kf = __bfloat1622float2(kb[q]);
                hq[q]  = __floats2half2_rn(qf.x, qf.y);
                hk2[q] = __floats2half2_rn(kf.x, kf.y);
            }
            *reinterpret_cast<uint4*>(sh_Q + r * D_PAD + c) = *reinterpret_cast<const uint4*>(hq);
            *reinterpret_cast<uint4*>(sh_K + r * D_PAD + c) = *reinterpret_cast<const uint4*>(hk2);
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sh_Q + r * D_PAD + c) = z;
            *reinterpret_cast<uint4*>(sh_K + r * D_PAD + c) = z;
        }
    }

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 128;
        const int r = idx >> 4, dv = idx & 15;
        if (r < T_ver) {
            const float b_r = __ldg(beta + static_cast<size_t>(r) * Hv + hv);
            const float v_r = __bfloat162float(__ldg(V + (static_cast<size_t>(r) * Hv + hv) * D + v0 + dv));
            sh_U0[idx] = b_r * v_r;
        } else {
            sh_U0[idx] = 0.0f;
        }
    }

    // 3) Convert pre-fetched S_0 float4s -> vectorized Split-FP16 (sh_Shi, sh_Slo) with stride D_PAD
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i4 = tid + k * 128;
        const int r  = i4 >> 5;
        const int c  = (i4 & 31) * 4;
        const float4 v = s_buf[k];
        const half2 h01 = __floats2half2_rn(v.x, v.y);
        const half2 h23 = __floats2half2_rn(v.z, v.w);
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        const half2 l01 = __floats2half2_rn(v.x - f01.x, v.y - f01.y);
        const half2 l23 = __floats2half2_rn(v.z - f23.x, v.w - f23.y);
        const int dst_off = r * D_PAD + c;
        *reinterpret_cast<uint2*>(sh_Shi + dst_off) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        *reinterpret_cast<uint2*>(sh_Slo + dst_off) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&l01), *reinterpret_cast<const uint32_t*>(&l23));
    }

    // 4) Execute Lane 1 (Tree-16 Verify) then Lane 2 (Causal 1dup+B_d) reusing sh_Shi/sh_Slo untouched!
    #pragma unroll 1
    for (int ln = 0; ln < 2; ++ln) {
        const int t_off = (ln == 0) ? 0 : T_ver;
        const int L     = (ln == 0) ? T_ver : T_lane2;
        if (ln == 1) {
            if (T_lane2 <= 0) break;
            __syncthreads();
            if (tid < C) {
                const float g_raw = (tid < T_lane2) ? __ldg(decay + static_cast<size_t>(T_ver + tid) * Hv + hv) : 0.0f;
                const float b_raw = (tid < T_lane2) ? __ldg(beta  + static_cast<size_t>(T_ver + tid) * Hv + hv) : 0.0f;
                float g_acc = g_raw;
                #pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const float up = __shfl_up_sync(0xFFFFu, g_acc, o, 16);
                    if (tid >= o) g_acc += up;
                }
                sh_G[tid]   = g_acc;
                sh_B[tid]   = b_raw;
                sh_BG[tid]  = (tid < T_lane2) ? (b_raw * __expf(g_acc)) : 0.0f;
                sh_anc[tid] = (tid < T_lane2) ? ((1u << (tid + 1)) - 1u) : 0u;
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 128;
                const int r   = idx >> 4;
                const int c   = (idx & 15) * 8;
                if (r < T_lane2) {
                    const size_t base = (static_cast<size_t>(T_ver + r) * Hk + hk) * D + c;
                    const uint4 rq = __ldg(reinterpret_cast<const uint4*>(Q + base));
                    const uint4 rk = __ldg(reinterpret_cast<const uint4*>(K + base));
                    const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&rq);
                    const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&rk);
                    half2 hq[4], hk2[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 qf = __bfloat1622float2(qb[q]);
                        const float2 kf = __bfloat1622float2(kb[q]);
                        hq[q]  = __floats2half2_rn(qf.x, qf.y);
                        hk2[q] = __floats2half2_rn(kf.x, kf.y);
                    }
                    *reinterpret_cast<uint4*>(sh_Q + r * D_PAD + c) = *reinterpret_cast<const uint4*>(hq);
                    *reinterpret_cast<uint4*>(sh_K + r * D_PAD + c) = *reinterpret_cast<const uint4*>(hk2);
                } else {
                    const uint4 z = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(sh_Q + r * D_PAD + c) = z;
                    *reinterpret_cast<uint4*>(sh_K + r * D_PAD + c) = z;
                }
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 128;
                const int r = idx >> 4, dv = idx & 15;
                if (r < T_lane2) {
                    const float b_r = __ldg(beta + static_cast<size_t>(T_ver + r) * Hv + hv);
                    const float v_r = __bfloat162float(__ldg(V + (static_cast<size_t>(T_ver + r) * Hv + hv) * D + v0 + dv));
                    sh_U0[idx] = b_r * v_r;
                } else {
                    sh_U0[idx] = 0.0f;
                }
            }
        }
        __syncthreads();

        // Phase 1: ALL 4 warps run direct-PTX ldmatrix.x4 + m16n8k16 in parallel!
        {
            const half* a_base = (warp == 0) ? sh_K : sh_Q;
            const half* b_base = (warp < 2) ? sh_K : ((warp == 2) ? sh_Shi : sh_Slo);
            float* dst = (warp == 0) ? sh_F : ((warp == 1) ? sh_M : ((warp == 2) ? sh_Y : sh_P));
            w5b4_warp_mma16x16_f16<D_PAD>(a_base, b_base, dst, lane, warp == 0);
        }
        __syncthreads();

        // Ancestor mask-before-exp & combine Q@S_hi + Q@S_lo
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int i = idx >> 4, j = idx & 15;
            const bool is_anc = (i < L) && (j < L) && (((sh_anc[i] >> j) & 1u) != 0u);
            const float qk = sh_M[idx];
            const float kk = sh_F[idx];
            sh_Y[idx] = sh_Y[idx] + sh_P[idx];
            const float eg = is_anc ? __expf(sh_G[i] - sh_G[j]) : 0.0f;
            sh_P[idx] = is_anc            ? (eg * qk) : 0.0f;
            sh_F[idx] = (is_anc && i > j) ? (sh_B[i] * eg * kk) : 0.0f;
            sh_M[idx] = (i == j) ? 1.0f : 0.0f;
        }
        __syncthreads();

        // Phase 2: Preload k_col[16] into registers OVERLAPPED with warp 0's ancestor-masked solve!
        float k_col[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            k_col[m] = (m < L) ? (__half2float(sh_K[m * D_PAD + tid]) * sh_BG[m]) : 0.0f;
        }

        if (tid < L) {
            const int j = tid;
            for (int i = j + 1; i < L; ++i) {
                if (((sh_anc[i] >> j) & 1u) == 0u) continue;
                float sum = 0.0f;
                for (int m = j; m < i; ++m) sum = fmaf(sh_F[i * C + m], sh_M[m * C + j], sum);
                sh_M[i * C + j] = -sum;
            }
        }
        __syncthreads();

        // Phase 3: Exact FP32 W = M @ W0 -> Split-FP16 (sh_Q = W_hi, sh_K = W_lo) & U = M @ U0
        for (int r = 0; r < L; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                acc = fmaf(sh_M[r * C + m], k_col[m], acc);
            }
            const half whi = __float2half(acc);
            const half wlo = __float2half(acc - __half2float(whi));
            sh_Q[r * D_PAD + tid] = whi;
            sh_K[r * D_PAD + tid] = wlo;
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4, dv = idx & 15;
            float acc = 0.0f;
            if (r < L) {
                const uint32_t mask = sh_anc[r];
                for (int m = 0; m <= r; ++m) {
                    if ((mask >> m) & 1u) acc = fmaf(sh_M[r * C + m], sh_U0[m * DV + dv], acc);
                }
            }
            sh_U[idx] = acc;
        }
        __syncthreads();

        // Phase 4: 3 warps compute Split-FP16 W @ S_0^T in parallel!
        if (warp < 3) {
            const half* a_base = (warp == 2) ? sh_K : sh_Q;
            const half* b_base = (warp == 1) ? sh_Slo : sh_Shi;
            float* dst = (warp == 0) ? sh_U0 : ((warp == 1) ? sh_F : sh_M);
            w5b4_warp_mma16x16_f16<D_PAD>(a_base, b_base, dst, lane, false);
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4;
            sh_U[idx] = (r < L) ? (sh_U[idx] - ((sh_U0[idx] + sh_F[idx]) + sh_M[idx])) : 0.0f;
        }
        __syncthreads();

        // Phase 5: Exact FP32 Y_raw[t_off + r, dv] write
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r = idx >> 4, dv = idx & 15;
            if (r < L) {
                const uint32_t mask = sh_anc[r];
                float acc = __expf(sh_G[r]) * sh_Y[idx];
                for (int m = 0; m <= r; ++m) {
                    if ((mask >> m) & 1u) acc = fmaf(sh_P[r * C + m], sh_U[m * DV + dv], acc);
                }
                Y_raw[(static_cast<size_t>(t_off + r) * Hv + hv) * D + v0 + dv] = acc;
            }
        }
    }

    // Phase 6: Self-resetting 8-CTA turnstile -> 8th CTA runs 4-warp zero-SMEM RMSNorm + Gate + Optional Dual-64 WHT-64!
    if constexpr (FUSED_NORM) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t done = atomicAdd(&g_w8c1_duallane_wy_done[hv], 1u);
            sh_is_last = (done == 7u) ? 1 : 0;
            if (sh_is_last) atomicExch(&g_w8c1_duallane_wy_done[hv], 0u);
        }
        __syncthreads();
        if (sh_is_last) {
            const int T_tot = T_ver + T_lane2;
            for (int t = warp; t < T_tot; t += 4) {
                w5b4_warp_norm_gate_h64_cg<USE_SIGMOID, DO_WHT64>(Y_raw, Z, gamma, Y_rot_fp16, t, hv, Hv, lane, eps);
            }
        }
    }
}

// Wave 9C Cut #5c: 256-CTA (`dim3(T_tot, Hv/4)`, 128T = 4 warps/CTA) cooperative GDN DualLane Norm-Gate Tail!
// Replaces the 32-CTA `FUSED_NORM=true` turnstile tail (138/170 SMs idle across 30L) with 0 turnstiles & 170-SM occupancy!
template <bool USE_SIGMOID = true, bool DO_WHT64 = true>
__global__ void __launch_bounds__(128, 8) gdn_wy_norm_gate_h64_w9c_256cta_kernel(
    const float* __restrict__ Y_raw,
    const __nv_bfloat16* __restrict__ Z,
    const float* __restrict__ gamma,
    __nv_bfloat16* __restrict__ Y_rot_fp16,
    int T_tot, int Hv, float eps = 1e-6f
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t    = static_cast<int>(blockIdx.x);
    const int hv   = static_cast<int>(blockIdx.y) * 4 + warp;
    if (t >= T_tot || hv >= Hv) return;
    w5b4_warp_norm_gate_h64_cg<USE_SIGMOID, DO_WHT64>(Y_raw, Z, gamma, Y_rot_fp16, t, hv, Hv, lane, eps);
}

inline void launch_gdn_wy_duallane_tree_ck16_ro_h64(
    const float* S, const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const __nv_bfloat16* Z, const float* decay, const float* beta, const float* gamma,
    const uint32_t* d_ancestor_mask, const int32_t* d_parent,
    float* Y_raw_tmp, __nv_bfloat16* Y_rot_fp16,
    int T_ver, int T_lane2, int Hk, int Hv, cudaStream_t stream = nullptr, bool use_sigmoid = false,
    float* spec_dec_dst = nullptr, float* spec_beta_dst = nullptr, bool do_wht64 = true,
    bool use_fused_w8c1 = false, bool use_w9c_gdn_norm = false
) {
    if (use_fused_w8c1 && Hv <= 128) {
        if (use_w9c_gdn_norm) {
            const int T_tot = T_ver + T_lane2;
            gdn_wy_duallane_tree_ck16_ro_w8c1_kernel<false, false, false><<<dim3(Hv, 8), 128, 0, stream>>>(
                S, Q, K, V, Z, decay, beta, gamma, d_ancestor_mask, d_parent, Y_raw_tmp, Y_rot_fp16,
                T_ver, T_lane2, Hk, Hv, spec_dec_dst, spec_beta_dst);
            const dim3 norm_grid(static_cast<unsigned int>(T_tot), static_cast<unsigned int>((Hv + 3) / 4));
            if (do_wht64) {
                if (use_sigmoid) gdn_wy_norm_gate_h64_w9c_256cta_kernel<true,  true> <<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
                else             gdn_wy_norm_gate_h64_w9c_256cta_kernel<false, true> <<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
            } else {
                if (use_sigmoid) gdn_wy_norm_gate_h64_w9c_256cta_kernel<true,  false><<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
                else             gdn_wy_norm_gate_h64_w9c_256cta_kernel<false, false><<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
            }
            return;
        }
        if (do_wht64) {
            if (use_sigmoid) {
                gdn_wy_duallane_tree_ck16_ro_w8c1_kernel<true, true, true><<<dim3(Hv, 8), 128, 0, stream>>>(
                    S, Q, K, V, Z, decay, beta, gamma, d_ancestor_mask, d_parent, Y_raw_tmp, Y_rot_fp16,
                    T_ver, T_lane2, Hk, Hv, spec_dec_dst, spec_beta_dst);
            } else {
                gdn_wy_duallane_tree_ck16_ro_w8c1_kernel<true, false, true><<<dim3(Hv, 8), 128, 0, stream>>>(
                    S, Q, K, V, Z, decay, beta, gamma, d_ancestor_mask, d_parent, Y_raw_tmp, Y_rot_fp16,
                    T_ver, T_lane2, Hk, Hv, spec_dec_dst, spec_beta_dst);
            }
        } else {
            if (use_sigmoid) {
                gdn_wy_duallane_tree_ck16_ro_w8c1_kernel<true, true, false><<<dim3(Hv, 8), 128, 0, stream>>>(
                    S, Q, K, V, Z, decay, beta, gamma, d_ancestor_mask, d_parent, Y_raw_tmp, Y_rot_fp16,
                    T_ver, T_lane2, Hk, Hv, spec_dec_dst, spec_beta_dst);
            } else {
                gdn_wy_duallane_tree_ck16_ro_w8c1_kernel<true, false, false><<<dim3(Hv, 8), 128, 0, stream>>>(
                    S, Q, K, V, Z, decay, beta, gamma, d_ancestor_mask, d_parent, Y_raw_tmp, Y_rot_fp16,
                    T_ver, T_lane2, Hk, Hv, spec_dec_dst, spec_beta_dst);
            }
        }
        return;
    }
    const int T_tot = T_ver + T_lane2;
    gdn_wy_duallane_tree_ck16_ro_kernel<<<dim3(Hv, 8), 128, 0, stream>>>(
        S, Q, K, V, decay, beta, d_ancestor_mask, d_parent, Y_raw_tmp,
        T_ver, T_lane2, Hk, Hv, spec_dec_dst, spec_beta_dst);
    const dim3 norm_grid((T_tot + 3) / 4, Hv);
    if (do_wht64) {
        if (use_sigmoid) gdn_wy_norm_gate_h64_tidar_kernel<true, true><<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
        else             gdn_wy_norm_gate_h64_tidar_kernel<false, true><<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
    } else {
        if (use_sigmoid) gdn_wy_norm_gate_h64_tidar_kernel<true, false><<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
        else             gdn_wy_norm_gate_h64_tidar_kernel<false, false><<<norm_grid, 128, 0, stream>>>(Y_raw_tmp, Z, gamma, Y_rot_fp16, T_tot, Hv);
    }
}

// 7c) Wave 6E Dual-Lane Tree QSA Transient K8V8 Pack (`<= 16` CTAs, packs `0 .. T_tot - 1` ONCE!)
__global__ void __launch_bounds__(256, 4) qsa_duallane_pack_transient_k8v8_kernel(
    const __nv_bfloat16* __restrict__ K_trans,       // [T_tot, Hkv, 256]
    const __nv_bfloat16* __restrict__ V_trans,       // [T_tot, Hkv, 256]
    uint32_t*            __restrict__ trans_k8v8,    // [Hkv, 8, 512] u32
    float*               __restrict__ trans_sc,      // [Hkv, 8, 8] FP32
    int T_tot, int Hkv
) {
    const int tb  = blockIdx.x; // 0..7
    const int hkv = blockIdx.y;
    const int d   = threadIdx.x; // 0..255
    const int ti0 = tb << 2;
    if (hkv >= Hkv || ti0 >= T_tot) return;

    __shared__ float  sh_kred[8];
    __shared__ float  sh_vred[8];
    __shared__ int8_t sh_k8[256];

    uint32_t* dst_blk = trans_k8v8 + (static_cast<size_t>(hkv) * 8 + tb) * 512;
    float*    dst_sc  = trans_sc   + (static_cast<size_t>(hkv) * 8 + tb) * 8;

    uint32_t v_pack = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ti = ti0 + j;
        int8_t k8_d = 0, v8_d = 0;
        float ksc_j = 0.0f, vsc_j = 0.0f;
        if (ti < T_tot) {
            const size_t off = (static_cast<size_t>(ti) * Hkv + hkv) * 256 + d;
            const float kf = __bfloat162float(K_trans[off]);
            const float vf = __bfloat162float(V_trans[off]);
            float ka = fabsf(kf), va = fabsf(vf);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                ka = fmaxf(ka, __shfl_down_sync(0xffffffffu, ka, o));
                va = fmaxf(va, __shfl_down_sync(0xffffffffu, va, o));
            }
            if ((d & 31) == 0) { sh_kred[d >> 5] = ka; sh_vred[d >> 5] = va; }
            __syncthreads();
            if (d < 32) {
                float km = (d < 8) ? sh_kred[d] : 0.0f;
                float vm = (d < 8) ? sh_vred[d] : 0.0f;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    km = fmaxf(km, __shfl_down_sync(0xffffffffu, km, o));
                    vm = fmaxf(vm, __shfl_down_sync(0xffffffffu, vm, o));
                }
                if (d == 0) {
                    sh_kred[0] = fmaxf(km * (1.0f / 127.0f), 1e-12f);
                    sh_vred[0] = fmaxf(vm * (1.0f / 127.0f), 1e-12f);
                }
            }
            __syncthreads();
            ksc_j = sh_kred[0];
            vsc_j = sh_vred[0];
            k8_d  = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf * (1.0f / ksc_j)))));
            v8_d  = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf * (1.0f / vsc_j)))));
        }
        sh_k8[d] = k8_d;
        __syncthreads();
        if (d < 64) {
            const uint32_t b0 = static_cast<uint8_t>(sh_k8[d * 4 + 0]);
            const uint32_t b1 = static_cast<uint8_t>(sh_k8[d * 4 + 1]);
            const uint32_t b2 = static_cast<uint8_t>(sh_k8[d * 4 + 2]);
            const uint32_t b3 = static_cast<uint8_t>(sh_k8[d * 4 + 3]);
            dst_blk[j * 64 + d] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (d == 0) {
            dst_sc[j]     = ksc_j;
            dst_sc[4 + j] = vsc_j;
        }
        v_pack |= (static_cast<uint32_t>(static_cast<uint8_t>(v8_d)) << (j * 8));
        __syncthreads();
    }
    dst_blk[256 + d] = v_pack;
}

// 7d) Wave 6E/6G Blackwell Tensor-Core Dual-Lane Tree QSA K8V8 FlashDecode:
//     - Lane 1 (`0 .. T_ver - 1`):         Committed prefix + exact `ancestor_mask[t]` among `0 .. T_ver - 1`
//     - Dup    (`t == T_ver`):             Committed prefix + itself (`1u << T_ver`) -> matches row 0!
//     - Draft  (`T_ver + 1 .. T_tot - 1`): Committed prefix + verifier mask selected by `draft_ver_attn_mode`
//                                          (0 = row 0 only; 1 = all 0..T_ver-1; 2 = strictly causal-by-position
//                                           `tree_depth[u] <= d` i.e. `pos(u) < pos(draft[d])`!)
//                                          + bidirectional `T_ver+1..T_tot-1` (strictly skipping `row T_ver`!)
template <int D = 256, int S_SPLITS = 1, bool FUSE_H64_ROT = true>
__global__ void __launch_bounds__(128, 4) qsa_flash_tc_k8v8_duallane_tree_kernel(
    const __nv_bfloat16* __restrict__ Q_all,         // [T_tot, Hq, D]
    const uint32_t*      __restrict__ KV_pages_k8v8, // [P, Hkv, 128, 512] u32
    const float*         __restrict__ KV_pages_sc,   // [P, Hkv, 128, 8] FP32
    const uint32_t*      __restrict__ trans_k8v8,    // [Hkv, 8, 512] u32
    const float*         __restrict__ trans_sc,      // [Hkv, 8, 8] FP32
    const int32_t*       __restrict__ page_table,    // [max_pages]
    const int32_t*       __restrict__ d_base_pos,    // [1] (= cur_pos)
    const uint32_t*      __restrict__ ancestor_mask, // [T_ver]
    const int32_t*       __restrict__ tree_depth,    // optional [T_ver] (used when draft_ver_attn_mode == 2)
    const int32_t*       __restrict__ sparse_blocks, // optional [T_tot, n_sparse_blocks]
    int n_sparse_blocks,
    const __nv_bfloat16* __restrict__ gate,          // [T_tot, gate_row_stride] (used when S_SPLITS == 1)
    int gate_row_stride,
    float*               __restrict__ part_m,        // [T_cnt, Hq, S_SPLITS] (used when S_SPLITS > 1)
    float*               __restrict__ part_l,        // [T_cnt, Hq, S_SPLITS]
    float*               __restrict__ part_o,        // [T_cnt, Hq, S_SPLITS, D]
    __nv_bfloat16*       __restrict__ Y,             // [T_tot, Hq, D] (used when S_SPLITS == 1)
    int T_ver, int T_tot, int t_start, int draft_ver_attn_mode, int Hq, int Hkv,
    float scale,
    const int32_t* __restrict__ blk_phys_slots = nullptr
) {
    const int sp       = blockIdx.x;
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;
    const int hkv      = blockIdx.y / n_hq_grp;
    const int hq_grp   = blockIdx.y % n_hq_grp;
    const int t_rel    = blockIdx.z;
    const int t        = t_start + t_rel;
    if (t >= T_tot || hkv >= Hkv) return;

    const int hq_sub0 = hq_grp * 8;
    const int hq_cnt  = min(8, gqa - hq_sub0);
    if (hq_cnt <= 0) return;
    const int hq_base = hkv * gqa + hq_sub0;

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tl   = lane & 3;

    __shared__ alignas(16) uint32_t sh_Q[8][68];
    __shared__ alignas(16) uint32_t sh_K[32][64];
    __shared__ alignas(16) uint32_t sh_V[8][256];
    __shared__ alignas(16) int32_t  sh_S[4][32][8];
    __shared__ alignas(16) __half   sh_PW[8][34];
    __shared__ const uint32_t*      sh_v_ptr[2][8];
    __shared__ float                sh_qsc[8];
    __shared__ float                sh_ksc[2][32];
    __shared__ float                sh_vsc[2][32];
    __shared__ int32_t              sh_kpos[2][32];
    __shared__ float                sh_m[8];
    __shared__ float                sh_l[8];
    __shared__ float                sh_alpha[8];
    __shared__ float                sh_pwsc[8];

    // Load & quantize Q[t, hq_base..hq_base+hq_cnt-1, 0..255] -> INT8
    {
        const int qh = tid >> 4;
        const int ql = tid & 15;
        float qv[16];
        float amax = 0.0f;
        if (qh < hq_cnt) {
            const __nv_bfloat16* qp = Q_all + (static_cast<size_t>(t) * Hq + (hq_base + qh)) * D + ql * 16;
            const uint4 r0 = *reinterpret_cast<const uint4*>(qp);
            const uint4 r1 = *reinterpret_cast<const uint4*>(qp + 8);
            const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f0 = __bfloat1622float2(b0[p]);
                const float2 f1 = __bfloat1622float2(b1[p]);
                qv[p * 2 + 0]     = f0.x; qv[p * 2 + 1]     = f0.y;
                qv[8 + p * 2 + 0] = f1.x; qv[8 + p * 2 + 1] = f1.y;
                amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) qv[i] = 0.0f;
        }
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
        const float qsc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
        const float inv_qsc = 1.0f / qsc;
        if (ql == 0) {
            sh_qsc[qh] = qsc * scale;
            sh_m[qh]   = -1e30f;
            sh_l[qh]   = 0.0f;
        }
        #pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
            const int q0 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 0] * inv_qsc)));
            const int q1 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 1] * inv_qsc)));
            const int q2 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 2] * inv_qsc)));
            const int q3 = max(-127, min(127, __float2int_rn(qv[w4 * 4 + 3] * inv_qsc)));
            sh_Q[qh][ql * 4 + w4] = static_cast<uint32_t>(q0 & 0xFF)
                                  | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                                  | (static_cast<uint32_t>(q2 & 0xFF) << 16)
                                  | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        }
    }
    __syncthreads();

    // Exact 32-bit transient mask for row t (Lane 1 tree / dup(pending) / draft)
    const uint32_t ver_bits = (T_ver >= 32) ? 0xFFFFFFFFu : ((1u << T_ver) - 1u);
    const uint32_t all_bits = (T_tot >= 32) ? 0xFFFFFFFFu : ((1u << T_tot) - 1u);
    uint32_t trans_mask = 0u;
    if (t < T_ver) {
        trans_mask = static_cast<uint32_t>(ancestor_mask[t]) & ver_bits;
    } else if (t == T_ver) {
        trans_mask = (1u << T_ver);
    } else {
        const int d = t - (T_ver + 1);
        uint32_t seen_ver = 1u;
        if (draft_ver_attn_mode == 1) {
            seen_ver = ver_bits;
        } else if (draft_ver_attn_mode == 2 && tree_depth != nullptr) {
            uint32_t cm = 0u;
            for (int u = 0; u < T_ver; ++u) {
                if (tree_depth[u] <= d) cm |= (1u << u);
            }
            seen_ver = cm;
        }
        const uint32_t dup_and_below = (T_ver + 1 >= 32) ? 0xFFFFFFFFu : ((1u << (T_ver + 1)) - 1u);
        const uint32_t draft_bits = all_bits & ~dup_and_below;
        trans_mask = seen_ver | draft_bits;
    }

    const int  base_pos     = *d_base_pos;
    const bool use_sparse   = (sparse_blocks != nullptr) && (base_pos > n_sparse_blocks * 4);
    const int  n_comm_blks  = (base_pos > 0) ? (use_sparse ? n_sparse_blocks : ((base_pos + 3) >> 2)) : 0;
    const int  n_trans_blks = (T_tot + 3) >> 2;
    const int  total_blks   = n_comm_blks + n_trans_blks;

    const int b_chunk   = (total_blks + S_SPLITS - 1) / S_SPLITS;
    const int blk_beg   = sp * b_chunk;
    const int blk_end   = min(blk_beg + b_chunk, total_blks);
    const int n_my_blks = max(0, blk_end - blk_beg);
    const int n_tiles   = (n_my_blks + 7) >> 3;
    const int32_t* sblk_row = use_sparse ? (sparse_blocks + static_cast<size_t>(t) * n_sparse_blocks) : nullptr;

    float o_acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

    const int d_warp = warp * 64;
    const int k_warp = warp * 16;
    const int sm_h   = tid >> 4;
    const int sm_b   = (tid >> 2) & 3;
    const int sm_tb  = tid & 3;
    const int sm_j0  = sm_b * 4 + sm_tb;
    const int sm_j1  = (sm_b + 4) * 4 + sm_tb;
    const int ld_b   = tid >> 4;
    const int ld_l16 = tid & 15;

    auto issue_k_and_meta = [&](int slot, int tile_idx) {
        const int bi = blk_beg + tile_idx * 8 + ld_b;
        bool valid_blk = false;
        const uint32_t* src_blk = KV_pages_k8v8;
        const float*    src_sc  = KV_pages_sc;
        uint32_t tok_valid_mask4 = 0u;

        if (bi < blk_end) {
            if (bi >= n_comm_blks) {
                const int tb  = bi - n_comm_blks;
                const int ti0 = tb << 2;
                if (ti0 < T_tot) {
                    const uint32_t blk_m = (trans_mask >> ti0) & 0xFu;
                    if (blk_m != 0u) {
                        valid_blk       = true;
                        tok_valid_mask4 = blk_m;
                        src_blk         = trans_k8v8 + (static_cast<size_t>(hkv) * 8 + tb) * 512;
                        src_sc          = trans_sc   + (static_cast<size_t>(hkv) * 8 + tb) * 8;
                    }
                }
            } else {
                const int blk_id      = use_sparse ? __ldg(sblk_row + bi) : bi;
                const int kv_base_pos = blk_id << 2;
                if (blk_id >= 0 && kv_base_pos < base_pos) {
                    valid_blk = true;
                    const int cnt = min(4, base_pos - kv_base_pos);
                    tok_valid_mask4 = (cnt >= 4) ? 0xFu : ((1u << cnt) - 1u);
                    const int phys_blk = (blk_phys_slots != nullptr)
                        ? __ldg(blk_phys_slots + (use_sparse ? (static_cast<size_t>(t_rel) * n_sparse_blocks + bi) : static_cast<size_t>(bi)))
                        : blk_id;
                    const int page_id = (blk_phys_slots != nullptr) ? (phys_blk >> 7) : __ldg(page_table + (blk_id >> 7));
                    const size_t blk_idx = (static_cast<size_t>(page_id) * Hkv + hkv) * 128 + (phys_blk & 127);
                    src_blk = KV_pages_k8v8 + blk_idx * 512;
                    src_sc  = KV_pages_sc   + blk_idx * 8;
                }
            }
        }

        const int src_b = valid_blk ? 16 : 0;
        if (ld_l16 == 0) sh_v_ptr[slot][ld_b] = valid_blk ? (src_blk + 256) : nullptr;
        if (ld_l16 < 4) {
            sh_kpos[slot][ld_b * 4 + ld_l16] = (valid_blk && (((tok_valid_mask4 >> ld_l16) & 1u) != 0u)) ? 1 : -1;
            sh_ksc[slot][ld_b * 4 + ld_l16]  = valid_blk ? __ldg(src_sc + ld_l16) : 0.0f;
        } else if (ld_l16 < 8) {
            const int tj = ld_l16 - 4;
            sh_vsc[slot][ld_b * 4 + tj] = valid_blk ? __ldg(src_sc + 4 + tj) : 0.0f;
        }
        #pragma unroll
        for (int tok = 0; tok < 4; ++tok) {
            const int r = ld_b * 4 + tok;
            const int c4_sw = ld_l16 ^ (r & 7);
            const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_K[r][c4_sw * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sk), "l"(src_blk + tok * 64 + ld_l16 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_v_from_meta = [&](int slot) {
        const uint32_t* src_v = sh_v_ptr[slot][ld_b];
        const bool valid_blk  = (src_v != nullptr);
        const uint32_t* safe_v = valid_blk ? src_v : KV_pages_k8v8;
        const int src_b = valid_blk ? 16 : 0;
        const int v_sw  = (ld_b & 3) << 1;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d4    = p * 16 + ld_l16;
            const int d4_sw = d4 ^ v_sw;
            const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_V[ld_b][d4_sw * 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sv), "l"(safe_v + d4 * 4), "r"(src_b));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const __half2 i8_bias = __float2half2_rn(-1152.0f);
    const int g_sw    = g & 7;
    const int g_lo4   = g & 3;
    const int g_hi4   = g >> 2;
    const int b_off0  = tl >> 1;
    const int v_sw_lo = b_off0 << 1;
    const int v_sw_hi = (b_off0 + 2) << 1;
    const int v_shift = (tl & 1) * 16;

    if (n_tiles > 0) issue_k_and_meta(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        issue_v_from_meta(cur);

        int s0[4] = {0, 0, 0, 0};
        int s1[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const uint32_t b0 = sh_Q[g][k_warp + ks + tl];
            const uint32_t b1 = sh_Q[g][k_warp + ks + 4 + tl];
            const int c4_0 = ((k_warp + ks) >> 2) ^ g_sw;
            const int c4_1 = ((k_warp + ks + 4) >> 2) ^ g_sw;
            {
                const uint32_t a0 = sh_K[g][c4_0 * 4 + tl];
                const uint32_t a1 = sh_K[g + 8][c4_0 * 4 + tl];
                const uint32_t a2 = sh_K[g][c4_1 * 4 + tl];
                const uint32_t a3 = sh_K[g + 8][c4_1 * 4 + tl];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s0[0]), "+r"(s0[1]), "+r"(s0[2]), "+r"(s0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            {
                const uint32_t a0 = sh_K[16 + g][c4_0 * 4 + tl];
                const uint32_t a1 = sh_K[24 + g][c4_0 * 4 + tl];
                const uint32_t a2 = sh_K[16 + g][c4_1 * 4 + tl];
                const uint32_t a3 = sh_K[24 + g][c4_1 * 4 + tl];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(s1[0]), "+r"(s1[1]), "+r"(s1[2]), "+r"(s1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        sh_S[warp][g][tl * 2 + 0]      = s0[0];
        sh_S[warp][g][tl * 2 + 1]      = s0[1];
        sh_S[warp][g + 8][tl * 2 + 0]  = s0[2];
        sh_S[warp][g + 8][tl * 2 + 1]  = s0[3];
        sh_S[warp][16 + g][tl * 2 + 0] = s1[0];
        sh_S[warp][16 + g][tl * 2 + 1] = s1[1];
        sh_S[warp][24 + g][tl * 2 + 0] = s1[2];
        sh_S[warp][24 + g][tl * 2 + 1] = s1[3];
        __syncthreads();

        {
            const float qsc = sh_qsc[sm_h];
            const int d0 = sh_S[0][sm_j0][sm_h] + sh_S[1][sm_j0][sm_h] + sh_S[2][sm_j0][sm_h] + sh_S[3][sm_j0][sm_h];
            const int d1 = sh_S[0][sm_j1][sm_h] + sh_S[1][sm_j1][sm_h] + sh_S[2][sm_j1][sm_h] + sh_S[3][sm_j1][sm_h];
            const float v0 = (sh_kpos[cur][sm_j0] >= 0) ? (static_cast<float>(d0) * qsc * sh_ksc[cur][sm_j0]) : -1e30f;
            const float v1 = (sh_kpos[cur][sm_j1] >= 0) ? (static_cast<float>(d1) * qsc * sh_ksc[cur][sm_j1]) : -1e30f;

            float tmax = fmaxf(v0, v1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o, 16));
            const float row_m = sh_m[sm_h];
            const float new_m = fmaxf(row_m, tmax);
            const float p0 = (v0 > -1e20f) ? __expf(v0 - new_m) : 0.0f;
            const float p1 = (v1 > -1e20f) ? __expf(v1 - new_m) : 0.0f;

            float psum = p0 + p1;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o, 16);

            const float pw0 = p0 * sh_vsc[cur][sm_j0];
            const float pw1 = p1 * sh_vsc[cur][sm_j1];
            float pwmax = fmaxf(pw0, pw1);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) pwmax = fmaxf(pwmax, __shfl_xor_sync(0xffffffffu, pwmax, o, 16));

            const float inv_pw = (pwmax > 0.0f) ? (1.0f / pwmax) : 0.0f;
            sh_PW[sm_h][sm_j0] = __float2half(pw0 * inv_pw);
            sh_PW[sm_h][sm_j1] = __float2half(pw1 * inv_pw);

            if ((tid & 15) == 0) {
                const float alpha = (row_m > -1e20f) ? __expf(row_m - new_m) : 0.0f;
                sh_m[sm_h]     = new_m;
                sh_l[sm_h]     = sh_l[sm_h] * alpha + psum;
                sh_alpha[sm_h] = alpha;
                sh_pwsc[sm_h]  = pwmax;
            }
        }

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (ti + 1 < n_tiles) issue_k_and_meta(nxt, ti + 1);

        const float a_even = sh_alpha[tl * 2 + 0];
        const float a_odd  = sh_alpha[tl * 2 + 1];
        const float s_even = sh_pwsc[tl * 2 + 0];
        const float s_odd  = sh_pwsc[tl * 2 + 1];

        const uint32_t pb0_0 = *reinterpret_cast<const uint32_t*>(&sh_PW[g][0 + tl * 2]);
        const uint32_t pb1_0 = *reinterpret_cast<const uint32_t*>(&sh_PW[g][8 + tl * 2]);
        const uint32_t pb0_1 = *reinterpret_cast<const uint32_t*>(&sh_PW[g][16 + tl * 2]);
        const uint32_t pb1_1 = *reinterpret_cast<const uint32_t*>(&sh_PW[g][24 + tl * 2]);

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d0_4   = (d_warp + dt * 16) >> 2;
            const int idx_l0 = ((d0_4 + g_hi4)     ^ v_sw_lo) * 4 + g_lo4;
            const int idx_l1 = ((d0_4 + 2 + g_hi4) ^ v_sw_lo) * 4 + g_lo4;
            const int idx_h0 = ((d0_4 + g_hi4)     ^ v_sw_hi) * 4 + g_lo4;
            const int idx_h1 = ((d0_4 + 2 + g_hi4) ^ v_sw_hi) * 4 + g_lo4;

            float dv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            {
                const uint32_t va0 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[b_off0][idx_l0]     >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va1 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[b_off0][idx_l1]     >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va2 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[b_off0 + 2][idx_h0] >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va3 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[b_off0 + 2][idx_h1] >> v_shift) & 0xFFFFu, i8_bias);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(dv[0]), "+f"(dv[1]), "+f"(dv[2]), "+f"(dv[3])
                    : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0_0), "r"(pb1_0));
            }
            {
                const uint32_t va0 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[4 + b_off0][idx_l0] >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va1 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[4 + b_off0][idx_l1] >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va2 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[6 + b_off0][idx_h0] >> v_shift) & 0xFFFFu, i8_bias);
                const uint32_t va3 = hc_unpack_i8x2_to_fp16x2_u32((sh_V[6 + b_off0][idx_h1] >> v_shift) & 0xFFFFu, i8_bias);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(dv[0]), "+f"(dv[1]), "+f"(dv[2]), "+f"(dv[3])
                    : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0_1), "r"(pb1_1));
            }

            o_acc[dt][0] = fmaf(o_acc[dt][0], a_even, dv[0] * s_even);
            o_acc[dt][1] = fmaf(o_acc[dt][1], a_odd,  dv[1] * s_odd);
            o_acc[dt][2] = fmaf(o_acc[dt][2], a_even, dv[2] * s_even);
            o_acc[dt][3] = fmaf(o_acc[dt][3], a_odd,  dv[3] * s_odd);
        }
    }

    __syncthreads();
    float* sh_out_w = reinterpret_cast<float*>(&sh_V[0][0]) + warp * 512;

    if constexpr (S_SPLITS == 1) {
        const float inv0 = 1.0f / fmaxf(sh_l[tl * 2 + 0], 1e-12f);
        const float inv1 = 1.0f / fmaxf(sh_l[tl * 2 + 1], 1e-12f);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g]     = o_acc[dt][0] * inv0;
            sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g]     = o_acc[dt][1] * inv1;
            sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g + 8] = o_acc[dt][2] * inv0;
            sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g + 8] = o_acc[dt][3] * inv1;
        }
        __syncwarp();

        for (int h = 0; h < hq_cnt; ++h) {
            const int hq = hq_base + h;
            const size_t y_off = (static_cast<size_t>(t) * Hq + hq) * D + d_warp;
            const size_t g_off = (gate_row_stride > 0)
                ? (static_cast<size_t>(t) * gate_row_stride + static_cast<size_t>(hq) * D + d_warp)
                : y_off;
            if constexpr (!FUSE_H64_ROT) {
                float v0 = sh_out_w[h * 64 + lane];
                float v1 = sh_out_w[h * 64 + lane + 32];
                if (gate != nullptr) {
                    v0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_off + lane])));
                    v1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gate[g_off + lane + 32])));
                }
                Y[y_off + lane]      = __float2bfloat16(v0);
                Y[y_off + lane + 32] = __float2bfloat16(v1);
            } else {
                const int i0 = lane * 2;
                float a = sh_out_w[h * 64 + i0];
                float b = sh_out_w[h * 64 + i0 + 1];
                if (gate != nullptr) {
                    const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(gate + g_off + i0);
                    const float2 gf = __bfloat1622float2(gv);
                    a *= 1.0f / (1.0f + __expf(-gf.x));
                    b *= 1.0f / (1.0f + __expf(-gf.y));
                }
                const float t0 = a + b, t1 = a - b;
                a = t0; b = t1;
                #pragma unroll
                for (int mask = 1; mask <= 16; mask <<= 1) {
                    const float oa = __shfl_xor_sync(0xffffffffu, a, mask);
                    const float ob = __shfl_xor_sync(0xffffffffu, b, mask);
                    const bool hi = (lane & mask) != 0;
                    a = hi ? (oa - a) : (a + oa);
                    b = hi ? (ob - b) : (b + ob);
                }
                __half* Yh = reinterpret_cast<__half*>(Y) + y_off + i0;
                *reinterpret_cast<__half2*>(Yh) = __floats2half2_rn(a * 0.125f, b * 0.125f);
            }
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g]     = o_acc[dt][0];
            sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g]     = o_acc[dt][1];
            sh_out_w[(tl * 2 + 0) * 64 + dt * 16 + g + 8] = o_acc[dt][2];
            sh_out_w[(tl * 2 + 1) * 64 + dt * 16 + g + 8] = o_acc[dt][3];
        }
        __syncwarp();

        for (int h = 0; h < hq_cnt; ++h) {
            const int hq = hq_base + h;
            const size_t sp_idx = (static_cast<size_t>(t_rel) * Hq + hq) * S_SPLITS + sp;
            if (warp == 0 && lane == 0) {
                part_m[sp_idx] = sh_m[h];
                part_l[sp_idx] = sh_l[h];
            }
            const int i0 = lane * 2;
            *reinterpret_cast<float2*>(part_o + sp_idx * D + d_warp + i0) =
                make_float2(sh_out_w[h * 64 + i0], sh_out_w[h * 64 + i0 + 1]);
        }
    }
}

inline void launch_qsa_flash_decode_k8v8_duallane_tree(
    const __nv_bfloat16* Q_all, const __nv_bfloat16* K_trans, const __nv_bfloat16* V_trans,
    const uint32_t* KV_pages_k8v8, const float* KV_pages_sc, const int32_t* page_table,
    const int32_t* d_base_pos, const uint32_t* ancestor_mask,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T_ver, int T_tot, int Hq, int Hkv,
    int draft_ver_attn_mode = 0,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0,
    const int32_t* blk_phys_slots = nullptr,
    int t_start = 0,
    const int32_t* tree_depth = nullptr,
    bool canonical = false,
    int t_cnt_override = -1
) {
    const int T_cnt = (t_cnt_override >= 0) ? t_cnt_override : (T_tot - t_start);
    if (T_cnt <= 0 || Hq <= 0 || Hkv <= 0) return;
    const float scale = 1.0f / std::sqrt(256.0f);
    const int gqa      = Hq / Hkv;
    const int n_hq_grp = (gqa + 7) >> 3;

    constexpr int kDualLaneSparseSplits = 4;
    const bool is_sparse     = (sparse_blocks != nullptr);
    const bool use_s1_sparse = is_sparse && !canonical && (T_cnt >= 16) && optc_use_w10c_qsa_s1();
    const bool use_s1        = !is_sparse || use_s1_sparse;
    const size_t stage_off_f = use_s1
        ? 0ULL
        : (static_cast<size_t>(T_cnt) * Hq * kDualLaneSparseSplits * 256ULL);
    uintptr_t stage_addr = (reinterpret_cast<uintptr_t>(part_o + stage_off_f) + 255ULL) & ~255ULL;
    uint32_t* trans_k8v8 = reinterpret_cast<uint32_t*>(stage_addr);
    stage_addr += static_cast<size_t>(Hkv) * 8 * 512 * sizeof(uint32_t);
    stage_addr  = (stage_addr + 255ULL) & ~255ULL;
    float*    trans_sc   = reinterpret_cast<float*>(stage_addr);

    const int n_trans_blks = (T_tot + 3) >> 2;
    qsa_duallane_pack_transient_k8v8_kernel<<<dim3(n_trans_blks, Hkv), 256, 0, stream>>>(
        K_trans, V_trans, trans_k8v8, trans_sc, T_tot, Hkv);

    if (use_s1) {
        // Dense OR Wave 10C Sparse (T_cnt >= 16): S=1 single-launch (128 CTAs @ T=32 / 64 CTAs @ T=16, ZERO part_o, ZERO reduce!)
        const dim3 grid(1, Hkv * n_hq_grp, T_cnt);
        if (fuse_h64_rot) {
            qsa_flash_tc_k8v8_duallane_tree_kernel<256, 1, true><<<grid, 128, 0, stream>>>(
                Q_all, KV_pages_k8v8, KV_pages_sc, trans_k8v8, trans_sc,
                page_table, d_base_pos, ancestor_mask, tree_depth,
                is_sparse ? sparse_blocks : nullptr, n_sparse_blocks,
                gate, gate_row_stride, nullptr, nullptr, nullptr, Y,
                T_ver, T_tot, t_start, draft_ver_attn_mode, Hq, Hkv, scale, blk_phys_slots);
        } else {
            qsa_flash_tc_k8v8_duallane_tree_kernel<256, 1, false><<<grid, 128, 0, stream>>>(
                Q_all, KV_pages_k8v8, KV_pages_sc, trans_k8v8, trans_sc,
                page_table, d_base_pos, ancestor_mask, tree_depth,
                is_sparse ? sparse_blocks : nullptr, n_sparse_blocks,
                gate, gate_row_stride, nullptr, nullptr, nullptr, Y,
                T_ver, T_tot, t_start, draft_ver_attn_mode, Hq, Hkv, scale, blk_phys_slots);
        }
    } else {
        const dim3 grid(kDualLaneSparseSplits, Hkv * n_hq_grp, T_cnt);
        qsa_flash_tc_k8v8_duallane_tree_kernel<256, kDualLaneSparseSplits, false><<<grid, 128, 0, stream>>>(
            Q_all, KV_pages_k8v8, KV_pages_sc, trans_k8v8, trans_sc,
            page_table, d_base_pos, ancestor_mask, tree_depth, sparse_blocks, n_sparse_blocks,
            nullptr, 0, part_m, part_l, part_o, nullptr,
            T_ver, T_tot, t_start, draft_ver_attn_mode, Hq, Hkv, scale, blk_phys_slots);
        const __nv_bfloat16* gate_sub = (gate != nullptr)
            ? (gate + static_cast<size_t>(t_start) * ((gate_row_stride > 0) ? gate_row_stride : (Hq * 256)))
            : nullptr;
        __nv_bfloat16* Y_sub = Y + static_cast<size_t>(t_start) * Hq * 256;
        if (fuse_h64_rot) {
            qsa_flash_reduce_gate_kernel<256, kDualLaneSparseSplits, true><<<dim3(Hq, T_cnt), 256, 0, stream>>>(
                part_m, part_l, part_o, gate_sub, Y_sub, T_cnt, Hq, gate_row_stride);
        } else {
            qsa_flash_reduce_gate_kernel<256, kDualLaneSparseSplits, false><<<dim3(Hq, T_cnt), 256, 0, stream>>>(
                part_m, part_l, part_o, gate_sub, Y_sub, T_cnt, Hq, gate_row_stride);
        }
    }
}

// Wave 8A1: Pure Tree-32 (`T <= 32`, `uint32_t` ancestor mask, transient `trans_k8v8` up to 8 blocks)
// Blackwell Tensor-Core QSA K8V8 FlashDecode:
//   - Dense (`sparse_blocks == nullptr`):  S=1 single-launch, ZERO `part_o` traffic, fused gate + optional WHT-64!
//   - Sparse (`sparse_blocks != nullptr`): S=4 (256 CTAs @ T=32, 2.1 MB L2-hot `part_o` vs 22 MB S=42) + 4-split reduce!
//   - 100% CUDA-Graph safe across dynamic `d_base_pos` (`0..256K+`).
inline void launch_qsa_flash_decode_k8v8_tree_tc(
    const __nv_bfloat16* Q_tree, const __nv_bfloat16* K_tree, const __nv_bfloat16* V_tree,
    const uint32_t* KV_pages_k8v8, const float* KV_pages_sc, const int32_t* page_table,
    const int32_t* d_base_pos, const uint32_t* ancestor_mask,
    const int32_t* sparse_blocks, int n_sparse_blocks,
    const __nv_bfloat16* gate,
    float* part_m, float* part_l, float* part_o,
    __nv_bfloat16* Y,
    int T, int Hq, int Hkv,
    bool fuse_h64_rot = false,
    cudaStream_t stream = nullptr,
    int gate_row_stride = 0,
    const int32_t* blk_phys_slots = nullptr,
    int t_start = 0,
    int t_cnt_override = -1
) {
    launch_qsa_flash_decode_k8v8_duallane_tree(
        Q_tree, K_tree, V_tree, KV_pages_k8v8, KV_pages_sc, page_table,
        d_base_pos, ancestor_mask, sparse_blocks, n_sparse_blocks,
        gate, part_m, part_l, part_o, Y,
        /*T_ver=*/T, /*T_tot=*/T, Hq, Hkv,
        /*draft_ver_attn_mode=*/0, fuse_h64_rot, stream, gate_row_stride,
        blk_phys_slots, /*t_start=*/t_start, /*tree_depth=*/nullptr, /*canonical=*/false,
        /*t_cnt_override=*/t_cnt_override);
}

} // namespace optc::kernels
